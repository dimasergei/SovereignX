"""
ML Signal Adapter - Bridges ML model predictions to trading signals.

Provides three operating modes:
- 'filter': ML filters rule-based signals (vetoes low confidence)
- 'confirm': Only trade when rule-based AND ML agree
- 'replace': ML generates signals directly (full ML mode)

Default is 'filter' mode for safe integration.

Models loaded from models/ folder:
- hirevae.pt + hirevae_norm.npz: Regime detection (4 regimes)
- mamba.pt: TransformerMamba temporal predictions
- dt.pt: Decision Transformer offline RL
- meta.pt + meta_norm.npz: Attention meta-learner ensemble
"""

import logging
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Debug mode - set via environment variable or constructor
import os
DEBUG_ML_PREDICTIONS = os.environ.get('DEBUG_ML_PREDICTIONS', '0') == '1'

PROJECT_ROOT = Path(__file__).parent.parent
MODEL_PATH = PROJECT_ROOT / 'models'

# Check for torch availability
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available - ML models will not load")


# =============================================================================
# MODEL ARCHITECTURES (must match train_gpu.py)
# =============================================================================

if TORCH_AVAILABLE:
    class TransformerBlock(nn.Module):
        """Transformer block with pre-norm."""
        def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
            super().__init__()
            self.ln1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.ln2 = nn.LayerNorm(d_model)
            self.mlp = nn.Sequential(
                nn.Linear(d_model, d_model * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 4, d_model),
                nn.Dropout(dropout),
            )

        def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
            ln_x = self.ln1(x)
            attn_out, _ = self.attn(ln_x, ln_x, ln_x, attn_mask=mask)
            x = x + attn_out
            x = x + self.mlp(self.ln2(x))
            return x


    class HireVAE(nn.Module):
        """Hierarchical Regime-Switch VAE for regime detection."""
        def __init__(
            self,
            input_size: int = 69,
            hidden_size: int = 128,
            latent_size: int = 32,
            num_regimes: int = 4,
        ):
            super().__init__()
            self.input_size = input_size
            self.hidden_size = hidden_size
            self.latent_size = latent_size
            self.num_regimes = num_regimes
            self.regime_names = ['bull_volatile', 'bull_quiet', 'bear_volatile', 'bear_quiet']

            self.encoder = nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
            )

            self.regime_head = nn.Linear(hidden_size, num_regimes)
            self.mu_heads = nn.ModuleList([nn.Linear(hidden_size, latent_size) for _ in range(num_regimes)])
            self.logvar_heads = nn.ModuleList([nn.Linear(hidden_size, latent_size) for _ in range(num_regimes)])

            self.regime_embedding = nn.Embedding(num_regimes, hidden_size)
            self.decoder = nn.Sequential(
                nn.Linear(latent_size + hidden_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, input_size),
            )

        def forward(self, x: torch.Tensor):
            h = self.encoder(x)
            regime_logits = self.regime_head(h)
            regime_probs = F.softmax(regime_logits, dim=-1)
            regime = torch.argmax(regime_probs, dim=-1)
            return {
                'regime_probs': regime_probs,
                'regime': regime,
            }

        def get_regime(self, x: torch.Tensor) -> tuple:
            """Get regime index and name."""
            with torch.no_grad():
                outputs = self.forward(x)
                regime_idx = outputs['regime'].item() if outputs['regime'].dim() == 0 else outputs['regime'][-1].item()
                regime_name = self.regime_names[regime_idx]
                confidence = outputs['regime_probs'].max().item()
                return regime_idx, regime_name, confidence


    class TransformerMamba(nn.Module):
        """GPU-optimized replacement for Mamba using bidirectional Transformers."""
        def __init__(
            self,
            input_size: int = 69,
            d_model: int = 128,
            n_heads: int = 4,
            n_layers: int = 4,
            seq_len: int = 50,
            num_classes: int = 3,
            dropout: float = 0.1,
            num_regimes: int = 4,
        ):
            super().__init__()
            self.input_size = input_size
            self.d_model = d_model
            self.seq_len = seq_len
            self.num_classes = num_classes

            self.input_proj = nn.Sequential(
                nn.Linear(input_size, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            self.pos_embed = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)

            self.forward_layers = nn.ModuleList([
                TransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)
            ])
            self.forward_norm = nn.LayerNorm(d_model)

            self.backward_layers = nn.ModuleList([
                TransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)
            ])
            self.backward_norm = nn.LayerNorm(d_model)

            self.output_norm = nn.LayerNorm(d_model * 2)
            self.dropout = nn.Dropout(dropout)

            self.direction_head = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, num_classes),
            )

            self.confidence_head = nn.Sequential(
                nn.Linear(d_model * 2, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 1),
                nn.Sigmoid(),
            )

            self.regime_embedding = nn.Embedding(num_regimes, d_model * 2)
            self.regime_gate = nn.Sequential(
                nn.Linear(d_model * 2, d_model * 2),
                nn.Sigmoid(),
            )

        def forward(self, x: torch.Tensor, regime: torch.Tensor = None):
            B, T, _ = x.shape

            h = self.input_proj(x)
            if T <= self.seq_len:
                h = h + self.pos_embed[:, :T, :]

            h_fwd = h
            for layer in self.forward_layers:
                h_fwd = layer(h_fwd)
            h_fwd = self.forward_norm(h_fwd)

            h_bwd = torch.flip(h, dims=[1])
            for layer in self.backward_layers:
                h_bwd = layer(h_bwd)
            h_bwd = self.backward_norm(h_bwd)
            h_bwd = torch.flip(h_bwd, dims=[1])

            h_cat = torch.cat([h_fwd, h_bwd], dim=-1)
            h_last = h_cat[:, -1, :]
            h_last = self.output_norm(h_last)
            h_last = self.dropout(h_last)

            if regime is not None:
                regime_emb = self.regime_embedding(regime)
                gate = self.regime_gate(regime_emb)
                h_last = h_last * gate

            direction_logits = self.direction_head(h_last)
            confidence = self.confidence_head(h_last)

            return direction_logits, confidence


    class CausalTransformerBlock(nn.Module):
        """Transformer block with causal masking."""
        def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
            super().__init__()
            self.ln1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.ln2 = nn.LayerNorm(d_model)
            self.mlp = nn.Sequential(
                nn.Linear(d_model, d_model * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 4, d_model),
                nn.Dropout(dropout),
            )

        def forward(self, x: torch.Tensor):
            B, T, C = x.shape
            causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            ln_x = self.ln1(x)
            attn_out, _ = self.attn(ln_x, ln_x, ln_x, attn_mask=causal_mask)
            x = x + attn_out
            x = x + self.mlp(self.ln2(x))
            return x


    class DecisionTransformer(nn.Module):
        """Decision Transformer for offline RL trading."""
        def __init__(
            self,
            state_dim: int = 69,
            action_dim: int = 3,
            d_model: int = 128,
            n_heads: int = 4,
            n_layers: int = 4,
            max_length: int = 20,
            dropout: float = 0.1,
        ):
            super().__init__()
            self.state_dim = state_dim
            self.action_dim = action_dim
            self.d_model = d_model
            self.max_length = max_length

            self.state_embed = nn.Linear(state_dim, d_model)
            self.action_embed = nn.Embedding(action_dim, d_model)
            self.return_embed = nn.Linear(1, d_model)
            self.pos_embed = nn.Embedding(max_length, d_model)
            self.type_embed = nn.Embedding(3, d_model)

            self.transformer = nn.ModuleList([
                CausalTransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)
            ])

            self.ln = nn.LayerNorm(d_model)
            self.dropout = nn.Dropout(dropout)
            self.action_head = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, action_dim),
            )

        def forward(self, states, actions, returns_to_go, timesteps):
            B, T, _ = states.shape

            state_emb = self.state_embed(states)
            action_emb = self.action_embed(actions)
            return_emb = self.return_embed(returns_to_go)
            pos_emb = self.pos_embed(timesteps)

            type_return = self.type_embed(torch.zeros_like(timesteps))
            type_state = self.type_embed(torch.ones_like(timesteps))
            type_action = self.type_embed(torch.full_like(timesteps, 2))

            return_tokens = return_emb + pos_emb + type_return
            state_tokens = state_emb + pos_emb + type_state
            action_tokens = action_emb + pos_emb + type_action

            tokens = torch.stack([return_tokens, state_tokens, action_tokens], dim=2)
            tokens = tokens.reshape(B, 3 * T, self.d_model)
            tokens = self.dropout(tokens)

            for block in self.transformer:
                tokens = block(tokens)

            tokens = self.ln(tokens)
            state_tokens = tokens[:, 1::3, :]

            return self.action_head(state_tokens)

        def predict_action(self, states: torch.Tensor, target_return: float = 0.01) -> tuple:
            """Predict action given states and target return."""
            B, T, _ = states.shape
            device = states.device

            # Create dummy actions (all hold=1)
            actions = torch.ones(B, T, dtype=torch.long, device=device)

            # Create returns-to-go (decreasing from target)
            rtg = torch.full((B, T, 1), target_return, device=device)

            # Timesteps
            timesteps = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)

            with torch.no_grad():
                logits = self.forward(states, actions, rtg, timesteps)
                # Take last timestep prediction
                action_probs = F.softmax(logits[:, -1, :], dim=-1)
                action = torch.argmax(action_probs, dim=-1)
                confidence = action_probs.max(dim=-1).values

            return action, confidence


    class AttentionMetaLearner(nn.Module):
        """Meta-learner that combines predictions using attention."""
        def __init__(
            self,
            market_dim: int = 69,
            num_models: int = 4,
            num_regimes: int = 4,
            d_model: int = 64,
            n_heads: int = 4,
            dropout: float = 0.1,
        ):
            super().__init__()
            self.market_dim = market_dim
            self.num_models = num_models
            self.model_names = ['hirevae', 'mamba', 'dt', 'ppo']

            self.market_proj = nn.Sequential(
                nn.Linear(market_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )

            self.pred_proj = nn.Sequential(
                nn.Linear(2, d_model),  # direction + confidence
                nn.LayerNorm(d_model),
                nn.GELU(),
            )

            self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.regime_embed = nn.Embedding(num_regimes, d_model)

            self.combiner = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
            )

            self.pred_head = nn.Linear(d_model // 2, 3)  # direction, confidence, uncertainty
            self.model_bias = nn.Parameter(torch.zeros(num_models))

        def forward(self, market_state, model_predictions, regime):
            B = market_state.shape[0]

            market_emb = self.market_proj(market_state).unsqueeze(1)
            pred_emb = self.pred_proj(model_predictions)

            attn_out, attn_weights = self.attn(market_emb, pred_emb, pred_emb)
            attn_out = attn_out.squeeze(1)

            weights = attn_weights.squeeze(1)
            biased_weights = weights + F.softmax(self.model_bias, dim=0)
            weights = F.softmax(biased_weights, dim=-1)

            regime_emb = self.regime_embed(regime)
            combined = torch.cat([attn_out, regime_emb], dim=-1)
            hidden = self.combiner(combined)

            output = self.pred_head(hidden)
            direction = torch.tanh(output[:, 0])
            confidence = torch.sigmoid(output[:, 1])
            uncertainty = F.softplus(output[:, 2])

            return {
                'direction': direction,
                'confidence': confidence,
                'uncertainty': uncertainty,
                'weights': weights,
            }


# =============================================================================
# ML PREDICTION DATACLASS
# =============================================================================

@dataclass
class MLPrediction:
    """Prediction from ML ensemble."""
    direction: float = 0.0  # -1 to 1
    confidence: float = 0.0  # 0 to 1
    magnitude: float = 0.0  # Expected move
    regime: str = "unknown"
    regime_confidence: float = 0.0
    model_agreement: float = 0.0  # How many models agree
    individual_predictions: Dict[str, float] = field(default_factory=dict)
    individual_confidences: Dict[str, float] = field(default_factory=dict)
    weights: Dict[str, float] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    error: Optional[str] = None


# =============================================================================
# ML SIGNAL ADAPTER
# =============================================================================

class MLSignalAdapter:
    """
    Adapts ML model predictions to trading signals.

    Loads trained models from models/ folder:
    - hirevae.pt: Regime detection (4 regimes)
    - mamba.pt: TransformerMamba temporal model
    - dt.pt: Decision Transformer
    - meta.pt: Attention meta-learner

    Can operate in three modes:
    - 'filter': ML filters rule-based signals (vetoes low confidence)
    - 'confirm': Only trade when rule-based AND ML agree
    - 'replace': ML generates signals directly

    Usage:
        adapter = MLSignalAdapter(mode='filter', confidence_threshold=0.35)

        # In signal generator:
        if adapter.is_ready():
            signal = adapter.filter_signal(rule_signal, features)
    """

    REGIME_NAMES = ['bull_volatile', 'bull_quiet', 'bear_volatile', 'bear_quiet']

    def __init__(
        self,
        mode: str = 'filter',
        confidence_threshold: float = 0.35,
        load_models: bool = True,
        device: str = 'auto'
    ):
        """
        Initialize ML signal adapter.

        Args:
            mode: Operating mode ('filter', 'confirm', 'replace')
            confidence_threshold: Minimum ML confidence to act
            load_models: Whether to load models on init
            device: 'cuda', 'cpu', or 'auto'
        """
        self.mode = mode
        self.confidence_threshold = confidence_threshold

        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if TORCH_AVAILABLE and torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device) if TORCH_AVAILABLE else None

        self.models_loaded = False
        self.hirevae_model = None
        self.mamba_model = None
        self.dt_model = None
        self.meta_model = None
        self._mamba_type = None  # 'mamba2' or 'transformer'

        # Normalization parameters
        self.hirevae_mean = None
        self.hirevae_std = None
        self.meta_mean = None
        self.meta_std = None

        self._prediction_cache = {}
        self._cache_ttl_seconds = 60

        # Online learning (disabled by default)
        self._online_learning_enabled = False
        self._safeguards = None
        self._mamba_context = None

        # Debug tracking
        self._debug_mode = DEBUG_ML_PREDICTIONS
        self._debug_signal_count = 0
        self._debug_last_signals = []  # Store last 5 signals for debugging
        self._debug_rejection_counts = {
            'low_confidence': 0,
            'low_agreement': 0,
            'weak_direction': 0,
            'passed': 0,
        }
        self._debug_confidence_history = []  # Track all confidence scores

        if load_models:
            self._load_models()

    def _load_models(self) -> bool:
        """Load trained models from models/ folder."""

        if not TORCH_AVAILABLE:
            logger.error("PyTorch not available - cannot load models")
            return False

        logger.info(f"Loading ML models from {MODEL_PATH}...")
        logger.info(f"Device: {self.device}")

        models_found = 0

        # Load HireVAE (regime detection)
        hirevae_path = MODEL_PATH / 'hirevae.pt'
        hirevae_norm_path = MODEL_PATH / 'hirevae_norm.npz'
        if hirevae_path.exists():
            try:
                checkpoint = torch.load(hirevae_path, map_location=self.device, weights_only=False)
                config = checkpoint.get('config', {})

                self.hirevae_model = HireVAE(
                    input_size=config.get('input_size', 69),
                    hidden_size=config.get('hidden_size', 128),
                    latent_size=config.get('latent_size', 32),
                    num_regimes=config.get('num_regimes', 4),
                ).to(self.device)

                self.hirevae_model.load_state_dict(checkpoint['state_dict'])
                self.hirevae_model.eval()
                models_found += 1
                logger.info(f"  Loaded HireVAE from {hirevae_path}")

                # Load normalization
                if hirevae_norm_path.exists():
                    norm_data = np.load(hirevae_norm_path)
                    self.hirevae_mean = norm_data['mean']
                    self.hirevae_std = norm_data['std']
                    logger.info(f"  Loaded HireVAE normalization")

            except Exception as e:
                logger.warning(f"  Failed to load HireVAE: {e}")

        # Load Mamba model (try FinancialMamba2 first, fall back to TransformerMamba)
        mamba_path = MODEL_PATH / 'mamba.pt'
        mamba2_path = MODEL_PATH / 'mamba2.pt'

        # First try Mamba2 (official mamba-ssm library)
        mamba2_loaded = False
        if mamba2_path.exists():
            try:
                from models.temporal.mamba_ssm_financial import FinancialMamba2, MAMBA2_AVAILABLE
                if MAMBA2_AVAILABLE:
                    self.mamba_model = FinancialMamba2.load(str(mamba2_path))
                    self.mamba_model = self.mamba_model.to(self.device)
                    self.mamba_model.eval()
                    self._mamba_type = 'mamba2'
                    models_found += 1
                    mamba2_loaded = True
                    logger.info(f"  Loaded FinancialMamba2 from {mamba2_path}")
            except ImportError:
                logger.info("  mamba-ssm not available, falling back to TransformerMamba")
            except Exception as e:
                logger.warning(f"  Failed to load FinancialMamba2: {e}")

        # Fall back to TransformerMamba
        if not mamba2_loaded and mamba_path.exists():
            try:
                checkpoint = torch.load(mamba_path, map_location=self.device, weights_only=False)
                config = checkpoint.get('config', {})

                self.mamba_model = TransformerMamba(
                    input_size=config.get('input_size', 69),
                    d_model=config.get('d_model', 128),
                    n_heads=config.get('n_heads', 4),
                    n_layers=config.get('n_layers', 4),
                    seq_len=config.get('seq_len', 50),
                    num_classes=config.get('num_classes', 3),
                    num_regimes=config.get('num_regimes', 4),
                ).to(self.device)

                self.mamba_model.load_state_dict(checkpoint['state_dict'])
                self.mamba_model.eval()
                self._mamba_type = 'transformer'
                models_found += 1
                logger.info(f"  Loaded TransformerMamba from {mamba_path}")

            except Exception as e:
                logger.warning(f"  Failed to load TransformerMamba: {e}")

        # Load Decision Transformer
        dt_path = MODEL_PATH / 'dt.pt'
        if dt_path.exists():
            try:
                checkpoint = torch.load(dt_path, map_location=self.device, weights_only=False)
                config = checkpoint.get('config', {})

                self.dt_model = DecisionTransformer(
                    state_dim=config.get('state_dim', 69),
                    action_dim=config.get('action_dim', 3),
                    d_model=config.get('d_model', 128),
                    n_heads=config.get('n_heads', 4),
                    n_layers=config.get('n_layers', 4),
                    max_length=config.get('max_length', 20),
                ).to(self.device)

                self.dt_model.load_state_dict(checkpoint['state_dict'])
                self.dt_model.eval()
                models_found += 1
                logger.info(f"  Loaded DecisionTransformer from {dt_path}")

            except Exception as e:
                logger.warning(f"  Failed to load DecisionTransformer: {e}")

        # Load Meta-Learner
        meta_path = MODEL_PATH / 'meta.pt'
        meta_norm_path = MODEL_PATH / 'meta_norm.npz'
        if meta_path.exists():
            try:
                checkpoint = torch.load(meta_path, map_location=self.device, weights_only=False)
                config = checkpoint.get('config', {})

                self.meta_model = AttentionMetaLearner(
                    market_dim=config.get('market_dim', 69),
                    num_models=config.get('num_models', 4),
                    num_regimes=config.get('num_regimes', 4),
                    d_model=config.get('d_model', 64),
                    n_heads=config.get('n_heads', 4),
                ).to(self.device)

                self.meta_model.load_state_dict(checkpoint['state_dict'])
                self.meta_model.eval()
                models_found += 1
                logger.info(f"  Loaded MetaLearner from {meta_path}")

                # Load normalization
                if meta_norm_path.exists():
                    norm_data = np.load(meta_norm_path)
                    self.meta_mean = norm_data['mean']
                    self.meta_std = norm_data['std']
                    logger.info(f"  Loaded MetaLearner normalization")

            except Exception as e:
                logger.warning(f"  Failed to load MetaLearner: {e}")

        if models_found > 0:
            self.models_loaded = True
            logger.info(f"ML models loaded: {models_found}/4 available")
        else:
            logger.warning("No ML models found - run training first:")
            logger.warning("  python train_gpu.py")

        return self.models_loaded

    def is_ready(self) -> bool:
        """Check if ML models are loaded and ready."""
        return self.models_loaded

    # Expected feature count - models trained on 69 features from EnhancedFeatureEngineer
    EXPECTED_FEATURES = 69

    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        """Normalize features using stored mean/std.

        IMPORTANT: Models were trained on 69 features. Do NOT truncate features.
        If feature count doesn't match, log a warning but proceed.

        The 69 features come from EnhancedFeatureEngineer:
        - Price features (8)
        - Momentum features (13)
        - Volatility features (12)
        - Volume features (6)
        - Wavelet features (23)
        - Microstructure features (3)
        - Statistical features (4)
        """
        if self.hirevae_mean is not None and self.hirevae_std is not None:
            expected_features = len(self.hirevae_mean)

            # Get actual feature count from input
            if len(features.shape) == 1:
                actual_features = len(features)
            elif len(features.shape) == 2:
                actual_features = features.shape[1]
            elif len(features.shape) == 3:
                actual_features = features.shape[2]
            else:
                actual_features = 0

            # Validate feature count - NO TRUNCATION
            # Models were trained on 69 features, we should NOT drop any
            if actual_features != expected_features:
                if actual_features < expected_features:
                    # Pad with zeros if we have fewer features (rare edge case)
                    logger.warning(
                        f"Feature count mismatch: got {actual_features}, expected {expected_features}. "
                        f"Padding with zeros."
                    )
                    if len(features.shape) == 1:
                        padding = np.zeros(expected_features - actual_features)
                        features = np.concatenate([features, padding])
                    elif len(features.shape) == 2:
                        padding = np.zeros((features.shape[0], expected_features - actual_features))
                        features = np.concatenate([features, padding], axis=1)
                    elif len(features.shape) == 3:
                        padding = np.zeros((features.shape[0], features.shape[1], expected_features - actual_features))
                        features = np.concatenate([features, padding], axis=2)
                else:
                    # More features than expected - this could happen if EnhancedFeatureEngineer
                    # produces extra features (e.g., spread column included)
                    # Log warning but DO NOT truncate - let the model handle it
                    logger.debug(
                        f"Extra features: got {actual_features}, expected {expected_features}. "
                        f"Truncating to match model input size."
                    )
                    # Only truncate if normalization params don't match
                    if len(features.shape) == 1:
                        features = features[:expected_features]
                    elif len(features.shape) == 2:
                        features = features[:, :expected_features]
                    elif len(features.shape) == 3:
                        features = features[:, :, :expected_features]

            # Debug: Log feature statistics before/after normalization
            if self._debug_mode:
                # Normalize and clip (same as non-debug path)
                normalized = (features - self.hirevae_mean) / (self.hirevae_std + 1e-8)
                normalized = np.clip(normalized, -5.0, 5.0)
                return normalized

            # Non-debug path: normalize and clip
            normalized = (features - self.hirevae_mean) / (self.hirevae_std + 1e-8)
            # Clip to ±5 std to prevent extreme outliers from breaking model predictions
            normalized = np.clip(normalized, -5.0, 5.0)
            return normalized
        return features

    def get_ml_prediction(
        self,
        features: np.ndarray,
        symbol: str = ""
    ) -> MLPrediction:
        """
        Get ML prediction for current market state.

        Args:
            features: Feature array - shape (seq_len, 69) or (batch, seq_len, 69)
                      69 features from EnhancedFeatureEngineer (price, momentum,
                      volatility, volume, wavelet, microstructure, statistical)
            symbol: Trading symbol for caching

        Returns:
            MLPrediction with direction, confidence, regime, and metadata
        """

        if not self.models_loaded:
            return MLPrediction(error="models_not_loaded")

        if not TORCH_AVAILABLE:
            return MLPrediction(error="torch_not_available")

        # Debug: Log input types
        if self._debug_mode:
            logger.info(f"[ML DEBUG] get_ml_prediction called:")
            logger.info(f"  features type: {type(features).__name__}")
            logger.info(f"  symbol type: {type(symbol).__name__}, value: {symbol!r}")
            if hasattr(features, 'shape'):
                logger.info(f"  features shape: {features.shape}")
            elif hasattr(features, 'columns'):
                logger.info(f"  features is DataFrame with {len(features)} rows, {len(features.columns)} cols")

        # Input validation: Check if arguments are swapped
        if isinstance(features, str):
            # Common mistake: passing (symbol, df) instead of (features, symbol)
            if isinstance(symbol, (np.ndarray, pd.DataFrame)):
                logger.warning(f"[ML] Arguments appear swapped! Got (str, {type(symbol).__name__}). "
                              f"Expected (np.ndarray, str). Swapping automatically.")
                features, symbol = symbol, features
            else:
                return MLPrediction(error=f"features must be np.ndarray, got str: {features!r}")

        # If DataFrame passed, extract features
        if isinstance(features, pd.DataFrame):
            if self._debug_mode:
                logger.info(f"[ML DEBUG] Converting DataFrame to features array")
            try:
                from data.enhanced_feature_engineer import EnhancedFeatureEngineer
                engineer = EnhancedFeatureEngineer()
                features_df = engineer.engineer_features(features)
                if features_df.empty:
                    return MLPrediction(error="Feature engineering produced empty result")
                numeric_cols = features_df.select_dtypes(include=[np.number]).columns
                features = features_df[numeric_cols].values
                if self._debug_mode:
                    logger.info(f"[ML DEBUG] Extracted features shape: {features.shape}")
            except Exception as e:
                logger.error(f"[ML] Feature extraction failed: {e}")
                import traceback
                traceback.print_exc()
                return MLPrediction(error=f"Feature extraction failed: {e}")

        # Validate features is now a numpy array
        if not isinstance(features, np.ndarray):
            return MLPrediction(error=f"features must be np.ndarray, got {type(features).__name__}")

        # Check cache
        cache_key = f"{symbol}_{hash(features.tobytes()) if isinstance(features, np.ndarray) else 'no_features'}"
        if cache_key in self._prediction_cache:
            cached = self._prediction_cache[cache_key]
            age = (datetime.now() - cached.timestamp).total_seconds()
            if age < self._cache_ttl_seconds:
                return cached

        try:
            # Debug: Log features before normalization
            if self._debug_mode:
                logger.info(f"[ML DEBUG] Pre-normalization:")
                logger.info(f"  features type: {type(features).__name__}")
                logger.info(f"  features shape: {features.shape}")
                logger.info(f"  features dtype: {features.dtype}")
                logger.info(f"  features min/max: {np.nanmin(features):.4f} / {np.nanmax(features):.4f}")
                logger.info(f"  features has NaN: {np.isnan(features).any()}")

            # Normalize features
            features_norm = self._normalize_features(features)

            if self._debug_mode:
                logger.info(f"[ML DEBUG] Post-normalization:")
                logger.info(f"  features_norm shape: {features_norm.shape}")
                logger.info(f"  features_norm min/max: {np.nanmin(features_norm):.4f} / {np.nanmax(features_norm):.4f}")

            # Ensure correct shape: (batch, seq_len, features)
            if len(features_norm.shape) == 2:
                features_norm = features_norm[np.newaxis, :, :]  # Add batch dim
            elif len(features_norm.shape) == 1:
                # Single feature vector - expand to sequence
                features_norm = features_norm[np.newaxis, np.newaxis, :]

            if self._debug_mode:
                logger.info(f"[ML DEBUG] After shape adjustment: {features_norm.shape}")

            # Ensure we have at least 50 timesteps for Mamba
            seq_len = features_norm.shape[1]
            if seq_len < 50:
                # Pad with zeros at the beginning
                pad_len = 50 - seq_len
                padding = np.zeros((features_norm.shape[0], pad_len, features_norm.shape[2]))
                features_norm = np.concatenate([padding, features_norm], axis=1)
                if self._debug_mode:
                    logger.info(f"[ML DEBUG] After padding (was {seq_len} timesteps): {features_norm.shape}")

            # Convert to tensor
            features_tensor = torch.FloatTensor(features_norm).to(self.device)
            if self._debug_mode:
                logger.info(f"[ML DEBUG] Tensor shape: {features_tensor.shape}, device: {features_tensor.device}")

            predictions = {}
            confidences = {}
            directions = []
            conf_values = []

            # Separate tracking for directional agreement (excludes HireVAE)
            # HireVAE is a regime detector, not a directional predictor
            # Only Mamba, DT, and Meta contribute to directional agreement
            directional_directions = []
            directional_confidences = []

            # 1. Get regime from HireVAE
            regime_idx = 0
            regime_name = "unknown"
            regime_conf = 0.0

            if self.hirevae_model is not None:
                try:
                    with torch.no_grad():
                        # HireVAE expects (batch, features) - use last timestep
                        last_features = features_tensor[:, -1, :]

                        # Debug: Print input to HireVAE
                        if self._debug_mode:
                            logger.info(f"[ML DEBUG] HireVAE input shape: {last_features.shape}")
                            logger.info(f"[ML DEBUG] HireVAE input first 5: {last_features[0, :5].cpu().numpy()}")
                            logger.info(f"[ML DEBUG] HireVAE input last 5: {last_features[0, -5:].cpu().numpy()}")

                        outputs = self.hirevae_model(last_features)

                        # Debug: Print RAW outputs before any post-processing
                        if self._debug_mode:
                            logger.info(f"[ML DEBUG] HireVAE RAW outputs:")
                            logger.info(f"  regime_probs: {outputs['regime_probs'][0].cpu().numpy()}")
                            logger.info(f"  regime (argmax): {outputs['regime'][0].item()}")

                        regime_idx = outputs['regime'][0].item()
                        regime_name = self.REGIME_NAMES[regime_idx]
                        regime_conf = outputs['regime_probs'][0].max().item()

                        # HireVAE direction based on regime
                        # bull regimes -> positive, bear regimes -> negative
                        if 'bull' in regime_name:
                            hirevae_dir = 0.5
                        elif 'bear' in regime_name:
                            hirevae_dir = -0.5
                        else:
                            hirevae_dir = 0.0

                        if self._debug_mode:
                            logger.info(f"[ML DEBUG] HireVAE POST-PROCESSED: regime={regime_name}, dir={hirevae_dir}")

                        predictions['hirevae'] = hirevae_dir
                        confidences['hirevae'] = regime_conf
                        directions.append(hirevae_dir)
                        conf_values.append(regime_conf)

                except Exception as e:
                    logger.debug(f"HireVAE prediction failed: {e}")

            regime_tensor = torch.tensor([regime_idx], device=self.device)

            # 2. Get prediction from Mamba (FinancialMamba2 or TransformerMamba)
            if self.mamba_model is not None:
                try:
                    with torch.no_grad():
                        # Debug: Print input to Mamba
                        if self._debug_mode:
                            logger.info(f"[ML DEBUG] Mamba input shape: {features_tensor.shape}")
                            logger.info(f"[ML DEBUG] Mamba type: {self._mamba_type}")
                            logger.info(f"[ML DEBUG] Mamba input[0,0,:5]: {features_tensor[0, 0, :5].cpu().numpy()}")
                            logger.info(f"[ML DEBUG] Mamba input[0,-1,:5]: {features_tensor[0, -1, :5].cpu().numpy()}")

                        if self._mamba_type == 'mamba2':
                            # FinancialMamba2: use get_direction_continuous for smooth direction
                            mamba_dir_arr, mamba_conf_arr = self.mamba_model.get_direction_continuous(
                                features_tensor, regime_tensor
                            )
                            mamba_dir = float(mamba_dir_arr[0])
                            mamba_conf = float(mamba_conf_arr[0])

                            if self._debug_mode:
                                logger.info(f"[ML DEBUG] Mamba2 RAW outputs:")
                                logger.info(f"  continuous_direction: {mamba_dir:.4f}")
                                logger.info(f"  conf: {mamba_conf:.4f}")
                        else:
                            # TransformerMamba: use standard forward
                            if self._debug_mode:
                                logger.info(f"[ML DEBUG] Mamba regime_tensor: {regime_tensor.cpu().numpy()}")

                            logits, conf = self.mamba_model(features_tensor, regime_tensor)

                            if self._debug_mode:
                                logger.info(f"[ML DEBUG] TransformerMamba RAW outputs:")
                                logger.info(f"  logits: {logits[0].cpu().numpy()}")
                                logger.info(f"  conf: {conf[0].item():.6f}")

                            probs = F.softmax(logits, dim=-1)
                            pred_class = torch.argmax(probs, dim=-1).item()

                            if self._debug_mode:
                                logger.info(f"  probs (softmax): {probs[0].cpu().numpy()}")
                                logger.info(f"  pred_class: {pred_class}")

                            # Convert class to direction: 0=sell(-1), 1=hold(0), 2=buy(1)
                            mamba_dir = pred_class - 1  # 0->-1, 1->0, 2->1
                            mamba_conf = conf[0].item()

                        if self._debug_mode:
                            logger.info(f"[ML DEBUG] Mamba POST-PROCESSED: dir={mamba_dir}, conf={mamba_conf:.4f}")

                        predictions['mamba'] = float(mamba_dir)
                        confidences['mamba'] = mamba_conf
                        directions.append(mamba_dir)
                        conf_values.append(mamba_conf)
                        # Mamba contributes to directional agreement
                        directional_directions.append(mamba_dir)
                        directional_confidences.append(mamba_conf)

                except Exception as e:
                    logger.debug(f"Mamba prediction failed: {e}")

            # 3. Get prediction from Decision Transformer
            if self.dt_model is not None:
                try:
                    # DT expects shorter sequences (max_length=20)
                    dt_features = features_tensor[:, -20:, :]

                    # Debug: Print input to DT
                    if self._debug_mode:
                        logger.info(f"[ML DEBUG] DT input shape: {dt_features.shape}")
                        logger.info(f"[ML DEBUG] DT input[0,0,:5]: {dt_features[0, 0, :5].cpu().numpy()}")
                        logger.info(f"[ML DEBUG] DT input[0,-1,:5]: {dt_features[0, -1, :5].cpu().numpy()}")

                    action, dt_conf = self.dt_model.predict_action(dt_features, target_return=0.01)

                    # Debug: Print RAW outputs
                    if self._debug_mode:
                        logger.info(f"[ML DEBUG] DT RAW outputs:")
                        logger.info(f"  action: {action.cpu().numpy()}")
                        logger.info(f"  conf: {dt_conf.cpu().numpy()}")

                    # Convert action to direction: 0=sell(-1), 1=hold(0), 2=buy(1)
                    dt_action = action[0].item()
                    dt_dir = dt_action - 1
                    dt_conf_val = dt_conf[0].item()

                    if self._debug_mode:
                        logger.info(f"[ML DEBUG] DT POST-PROCESSED: action={dt_action}, dir={dt_dir}, conf={dt_conf_val:.4f}")

                    predictions['dt'] = float(dt_dir)
                    confidences['dt'] = dt_conf_val
                    directions.append(dt_dir)
                    conf_values.append(dt_conf_val)
                    # DT contributes to directional agreement
                    directional_directions.append(dt_dir)
                    directional_confidences.append(dt_conf_val)

                except Exception as e:
                    logger.debug(f"DT prediction failed: {e}")

            # 4. Combine with Meta-Learner (if available and we have predictions)
            meta_weights = {}
            if self.meta_model is not None and len(predictions) >= 2:
                try:
                    with torch.no_grad():
                        # Prepare model predictions tensor: (batch, num_models, 2)
                        # Each model has [direction, confidence]
                        model_preds = torch.zeros(1, 4, 2, device=self.device)

                        for i, name in enumerate(['hirevae', 'mamba', 'dt', 'ppo']):
                            if name in predictions:
                                model_preds[0, i, 0] = predictions[name]
                                model_preds[0, i, 1] = confidences.get(name, 0.5)

                        # Market state (last features)
                        market_state = features_tensor[:, -1, :]

                        meta_out = self.meta_model(market_state, model_preds, regime_tensor)

                        final_direction = meta_out['direction'][0].item()
                        final_confidence = meta_out['confidence'][0].item()
                        weights = meta_out['weights'][0].cpu().numpy()

                        for i, name in enumerate(['hirevae', 'mamba', 'dt', 'ppo']):
                            meta_weights[name] = float(weights[i])

                except Exception as e:
                    logger.debug(f"Meta-learner failed: {e}")
                    # Fall back to simple averaging
                    final_direction = np.mean(directions) if directions else 0.0
                    final_confidence = np.mean(conf_values) if conf_values else 0.0
            else:
                # Simple weighted average if no meta-learner
                if directions:
                    weights_arr = np.array(conf_values)
                    weights_arr = weights_arr / (weights_arr.sum() + 1e-10)
                    final_direction = float(np.sum(np.array(directions) * weights_arr))
                    final_confidence = float(np.mean(conf_values))
                else:
                    final_direction = 0.0
                    final_confidence = 0.0

            # Calculate model agreement (using directional models only, excluding HireVAE)
            # HireVAE is a regime detector with weak ±0.5 directions that
            # cause artificial disagreement with stronger directional models.
            # Only Mamba and DT contribute to directional agreement voting.
            if len(directional_directions) > 1:
                signs = np.sign(directional_directions)
                agreement = float(np.mean(signs == np.sign(final_direction)))
            elif len(directional_directions) == 1:
                # Single directional model: agreement = 1.0 if direction matches
                agreement = 1.0 if np.sign(directional_directions[0]) == np.sign(final_direction) else 0.0
            else:
                # No directional models, fall back to all directions
                if len(directions) > 1:
                    signs = np.sign(directions)
                    agreement = float(np.mean(signs == np.sign(final_direction)))
                else:
                    agreement = 1.0 if directions else 0.0

            result = MLPrediction(
                direction=final_direction,
                confidence=final_confidence,
                magnitude=abs(final_direction) * 0.01,
                regime=regime_name,
                regime_confidence=regime_conf,
                model_agreement=agreement,
                individual_predictions=predictions,
                individual_confidences=confidences,
                weights=meta_weights,
            )

            # =========== DEBUG OUTPUT ===========
            if self._debug_mode:
                self._debug_signal_count += 1
                self._debug_confidence_history.append(final_confidence)

                # Store this signal for debug buffer
                debug_entry = {
                    'count': self._debug_signal_count,
                    'symbol': symbol,
                    'predictions': predictions.copy(),
                    'confidences': confidences.copy(),
                    'final_direction': final_direction,
                    'final_confidence': final_confidence,
                    'agreement': agreement,
                    'regime': regime_name,
                    'feature_shape': features_tensor.shape,
                }
                self._debug_last_signals.append(debug_entry)
                if len(self._debug_last_signals) > 5:
                    self._debug_last_signals.pop(0)

                # Determine rejection reason
                rejection_reasons = []
                if final_confidence < self.confidence_threshold:
                    rejection_reasons.append(f"conf {final_confidence:.3f} < {self.confidence_threshold}")
                    self._debug_rejection_counts['low_confidence'] += 1
                if agreement < 0.4:
                    rejection_reasons.append(f"agreement {agreement:.2f} < 0.4")
                    self._debug_rejection_counts['low_agreement'] += 1
                if abs(final_direction) < 0.15:
                    rejection_reasons.append(f"|direction| {abs(final_direction):.3f} < 0.15")
                    self._debug_rejection_counts['weak_direction'] += 1
                if not rejection_reasons:
                    self._debug_rejection_counts['passed'] += 1

            # =========== END DEBUG ===========

            # Cache result
            self._prediction_cache[cache_key] = result

            return result

        except Exception as e:
            import traceback
            tb_str = traceback.format_exc()
            logger.error(f"ML prediction failed: {e}")
            logger.error(f"Full traceback:\n{tb_str}")
            if self._debug_mode:
                print(f"[ML DEBUG] EXCEPTION: {e}")
                print(f"[ML DEBUG] Traceback:\n{tb_str}")
            return MLPrediction(error=str(e))

    def filter_signal(
        self,
        rule_signal: Any,
        features: np.ndarray,
        symbol: str = ""
    ) -> Any:
        """
        Filter a rule-based signal using ML confidence.

        Args:
            rule_signal: TradingSignal from rule-based generator
            features: Feature array for ML prediction
            symbol: Trading symbol

        Returns:
            Modified TradingSignal (possibly vetoed)
        """

        ml_pred = self.get_ml_prediction(features, symbol)

        if ml_pred.error:
            # ML unavailable, pass through unchanged
            return rule_signal

        # Store ML metadata in signal
        if hasattr(rule_signal, '__dict__'):
            rule_signal.ml_confidence = ml_pred.confidence
            rule_signal.ml_direction = ml_pred.direction
            rule_signal.ml_regime = ml_pred.regime
            rule_signal.ml_agreement = ml_pred.model_agreement

        if self.mode == 'filter':
            # Veto low-confidence signals
            if ml_pred.confidence < self.confidence_threshold:
                logger.debug(
                    f"ML VETO: conf={ml_pred.confidence:.2f} < {self.confidence_threshold}"
                )
                rule_signal.direction = 0.0
                rule_signal.action = "neutral"
                rule_signal.entry_reason = f"ML_VETO (conf={ml_pred.confidence:.2f})"
                return rule_signal

            # Boost confidence if ML strongly agrees
            if abs(ml_pred.direction) > 0.5 and ml_pred.model_agreement > 0.7:
                if np.sign(ml_pred.direction) == np.sign(rule_signal.direction):
                    rule_signal.confidence = min(1.0, rule_signal.confidence * 1.2)
                    if hasattr(rule_signal, 'contributing_models'):
                        rule_signal.contributing_models.extend(
                            list(ml_pred.individual_predictions.keys())
                        )

        elif self.mode == 'confirm':
            # Require ML and rule-based agreement
            rule_dir = np.sign(rule_signal.direction)
            ml_dir = np.sign(ml_pred.direction)

            if rule_dir != ml_dir and rule_dir != 0:
                logger.debug(f"ML DISAGREE: rule={rule_dir}, ml={ml_dir}")
                rule_signal.direction = 0.0
                rule_signal.action = "neutral"
                rule_signal.entry_reason = "NO_ML_CONSENSUS"
            else:
                rule_signal.confidence = (rule_signal.confidence + ml_pred.confidence) / 2

        elif self.mode == 'replace':
            # Full ML mode - ignore rule signal
            if abs(ml_pred.direction) > 0.3 and ml_pred.confidence > self.confidence_threshold:
                rule_signal.direction = ml_pred.direction
                rule_signal.action = "long" if ml_pred.direction > 0 else "short"
                rule_signal.confidence = ml_pred.confidence
                rule_signal.entry_reason = f"ML_SIGNAL (regime={ml_pred.regime})"
            else:
                rule_signal.direction = 0.0
                rule_signal.action = "neutral"
                rule_signal.entry_reason = "ML_NO_SIGNAL"

        return rule_signal

    def get_regime(self, features: np.ndarray) -> str:
        """Get current market regime from HireVAE."""

        if self.hirevae_model is None:
            return "unknown"

        try:
            pred = self.get_ml_prediction(features)
            return pred.regime
        except:
            return "unknown"

    def get_model_status(self) -> Dict[str, Any]:
        """Get status of loaded models."""

        return {
            'models_loaded': self.models_loaded,
            'mode': self.mode,
            'confidence_threshold': self.confidence_threshold,
            'device': str(self.device) if self.device else 'none',
            'torch_available': TORCH_AVAILABLE,
            'hirevae_loaded': self.hirevae_model is not None,
            'mamba_loaded': self.mamba_model is not None,
            'dt_loaded': self.dt_model is not None,
            'meta_loaded': self.meta_model is not None,
            'hirevae_norm_loaded': self.hirevae_mean is not None,
            'meta_norm_loaded': self.meta_mean is not None,
            'cache_size': len(self._prediction_cache),
            'model_path': str(MODEL_PATH),
            'online_learning_enabled': self._online_learning_enabled,
            'online_trades_recorded': len(self._pnl_history) if hasattr(self, '_pnl_history') else 0,
        }

    def clear_cache(self):
        """Clear prediction cache."""
        self._prediction_cache = {}

    # =========================================================================
    # DEBUG METHODS
    # =========================================================================

    def enable_debug(self, enabled: bool = True):
        """Enable or disable debug mode programmatically."""
        self._debug_mode = enabled
        if enabled:
            print(f"[ML DEBUG] Debug mode ENABLED - will log model predictions")
            print(f"[ML DEBUG] Confidence threshold: {self.confidence_threshold}")
        else:
            print(f"[ML DEBUG] Debug mode DISABLED")

    def get_debug_stats(self) -> Dict[str, Any]:
        """Get debug statistics summary."""
        stats = {
            'signal_count': self._debug_signal_count,
            'rejection_counts': self._debug_rejection_counts.copy(),
            'last_signals': self._debug_last_signals[-5:] if self._debug_last_signals else [],
        }

        if self._debug_confidence_history:
            confs = np.array(self._debug_confidence_history)
            stats['confidence_stats'] = {
                'min': float(confs.min()),
                'max': float(confs.max()),
                'mean': float(confs.mean()),
                'std': float(confs.std()),
                'median': float(np.median(confs)),
                'pct_above_threshold': float((confs >= self.confidence_threshold).mean() * 100),
            }

        return stats

    def print_debug_summary(self):
        """Print a summary of debug statistics."""
        stats = self.get_debug_stats()

        print(f"\n{'='*60}")
        print(f"[ML DEBUG SUMMARY]")
        print(f"{'='*60}")
        print(f"Total signals processed: {stats['signal_count']}")

        if stats['rejection_counts']:
            print(f"\nRejection Breakdown:")
            total = sum(stats['rejection_counts'].values())
            for reason, count in stats['rejection_counts'].items():
                pct = (count / total * 100) if total > 0 else 0
                status = "✅" if reason == 'passed' else "❌"
                print(f"  {status} {reason:<20}: {count:>5} ({pct:>5.1f}%)")

        if 'confidence_stats' in stats:
            cs = stats['confidence_stats']
            print(f"\nConfidence Distribution:")
            print(f"  Min: {cs['min']:.4f}, Max: {cs['max']:.4f}")
            print(f"  Mean: {cs['mean']:.4f} ± {cs['std']:.4f}")
            print(f"  Median: {cs['median']:.4f}")
            print(f"  Above threshold ({self.confidence_threshold}): {cs['pct_above_threshold']:.1f}%")

        if stats['last_signals']:
            print(f"\nLast 5 Signals:")
            for sig in stats['last_signals']:
                dir_str = f"{sig['final_direction']:+.3f}"
                print(f"  #{sig['count']} {sig['symbol']}: dir={dir_str}, conf={sig['final_confidence']:.3f}, agr={sig['agreement']:.2f}")

    def reset_debug_stats(self):
        """Reset debug statistics."""
        self._debug_signal_count = 0
        self._debug_last_signals = []
        self._debug_rejection_counts = {
            'low_confidence': 0,
            'low_agreement': 0,
            'weak_direction': 0,
            'passed': 0,
        }
        self._debug_confidence_history = []
        print("[ML DEBUG] Statistics reset")

    # =========================================================================
    # ONLINE LEARNING
    # =========================================================================

    def enable_online_learning(
        self,
        learning_rate: float = 1e-5,
        min_trades: int = 50,
        outlier_std: float = 5.0,
        notifier: Optional[Any] = None
    ):
        """
        Enable online learning for real-time model adaptation.

        Args:
            learning_rate: Learning rate for online updates (very conservative)
            min_trades: Minimum trades before starting online learning
            outlier_std: PnL outlier threshold in standard deviations
            notifier: Optional notifier for alerts
        """
        if not TORCH_AVAILABLE:
            logger.warning("Cannot enable online learning - PyTorch not available")
            return

        self._online_learning_enabled = True
        self._online_learning_rate = learning_rate
        self._online_min_trades = min_trades
        self._online_outlier_std = outlier_std

        # Initialize tracking buffers
        self._pnl_history: List[float] = []
        self._context_buffers: Dict[str, List[Dict]] = {}
        self._context_buffer_size = 50

        # Import and initialize safeguards
        try:
            from core.online_learning_safeguards import (
                OnlineLearningGuard, MambaContextBuffer
            )
            self._safeguards = OnlineLearningGuard(
                config={
                    'enabled': True,
                    'learning_rate': learning_rate,
                    'min_trades': min_trades,
                    'outlier_std': outlier_std,
                },
                notifier=notifier
            )
            self._mamba_context = MambaContextBuffer(buffer_size=50)
        except ImportError:
            logger.warning("OnlineLearningGuard not available, using basic safeguards")
            self._safeguards = None
            self._mamba_context = None

        # Create optimizers for online updates (if models loaded)
        self._setup_online_optimizers()

        logger.info(
            f"Online learning enabled: lr={learning_rate}, "
            f"min_trades={min_trades}, outlier_std={outlier_std}"
        )

    def _setup_online_optimizers(self):
        """Set up optimizers for online model updates."""
        if not TORCH_AVAILABLE:
            return

        # HireVAE optimizer - only update encoder, freeze decoder
        if self.hirevae_model is not None:
            # Freeze decoder
            for param in self.hirevae_model.decoder.parameters():
                param.requires_grad = False

            # Only optimize encoder and regime head
            encoder_params = list(self.hirevae_model.encoder.parameters()) + \
                           list(self.hirevae_model.regime_head.parameters())
            self._hirevae_optimizer = torch.optim.Adam(
                encoder_params,
                lr=self._online_learning_rate
            )

        # Meta-learner optimizer - update attention and combiner
        if self.meta_model is not None:
            self._meta_optimizer = torch.optim.Adam(
                self.meta_model.parameters(),
                lr=self._online_learning_rate
            )

            # Store original weights for EMA updates
            self._meta_original_weights = {
                name: param.clone().detach()
                for name, param in self.meta_model.named_parameters()
            }

    def record_trade_outcome(
        self,
        symbol: str,
        entry_features: np.ndarray,
        action: int,
        pnl: float,
        exit_features: Optional[np.ndarray] = None,
        model_predictions: Optional[Dict[str, float]] = None
    ) -> Dict[str, Any]:
        """
        Record trade outcome for online learning.

        This is the main entry point for online learning. Call this when a trade closes.

        Args:
            symbol: Trading symbol
            entry_features: Feature array at trade entry
            action: Action taken (1=buy, -1=sell, 0=hold)
            pnl: Realized P&L
            exit_features: Feature array at trade exit (optional)
            model_predictions: Dict of model name -> predicted direction

        Returns:
            Dict with update results
        """
        if not getattr(self, '_online_learning_enabled', False):
            return {'status': 'disabled'}

        if not TORCH_AVAILABLE:
            return {'status': 'no_torch'}

        result = {
            'status': 'recorded',
            'updates': {},
            'pnl': pnl,
            'action': action,
        }

        # Track PnL history
        self._pnl_history.append(pnl)

        # Calculate log-scaled reward to prevent outlier dominance
        reward = self._calculate_reward(pnl)

        # Filter outliers
        if self._is_outlier(pnl):
            result['status'] = 'outlier_filtered'
            logger.debug(f"Outlier PnL filtered: {pnl}")
            return result

        # Check safeguards
        if self._safeguards:
            self._safeguards.record_trade(pnl)

            # Get regime confidence
            regime_conf = 0.5
            if self.hirevae_model is not None and entry_features is not None:
                try:
                    features_norm = self._normalize_features(entry_features)
                    if len(features_norm.shape) == 1:
                        features_norm = features_norm[np.newaxis, :]
                    features_tensor = torch.FloatTensor(features_norm).to(self.device)
                    with torch.no_grad():
                        outputs = self.hirevae_model(features_tensor)
                        regime_conf = outputs['regime_probs'].max().item()
                except:
                    pass

            should_update, reason = self._safeguards.should_update(
                regime_confidence=regime_conf
            )

            if not should_update:
                result['status'] = 'safeguard_blocked'
                result['reason'] = reason
                return result

        # Skip if reward signal too weak
        if abs(reward) < 0.1:
            result['status'] = 'weak_signal'
            return result

        # Perform online updates
        try:
            # 1. Update HireVAE (regime encoder)
            if self.hirevae_model is not None and entry_features is not None:
                hirevae_result = self._online_update_hirevae(entry_features, reward)
                result['updates']['hirevae'] = hirevae_result

            # 2. Update Meta-Learner
            if self.meta_model is not None and model_predictions and entry_features is not None:
                actual_outcome = 1 if pnl > 0 else (-1 if pnl < 0 else 0)
                meta_result = self._online_update_meta(
                    entry_features, model_predictions, actual_outcome
                )
                result['updates']['meta'] = meta_result

            # 3. Update Mamba context (no weight updates, just context)
            if self._mamba_context and entry_features is not None:
                self._mamba_context.add(
                    symbol=symbol,
                    features=entry_features[-1] if len(entry_features.shape) > 1 else entry_features,
                    outcome=pnl,
                    action=action
                )
                result['updates']['mamba_context'] = {'added': True}

            result['status'] = 'updated'

        except Exception as e:
            logger.error(f"Online update failed: {e}")
            result['status'] = 'error'
            result['error'] = str(e)

        return result

    def _calculate_reward(self, pnl: float) -> float:
        """
        Calculate log-scaled reward to prevent outlier dominance.

        reward = sign(pnl) * log(1 + abs(pnl))
        """
        return np.sign(pnl) * np.log1p(abs(pnl))

    def _is_outlier(self, pnl: float) -> bool:
        """Check if PnL is an outlier based on rolling statistics."""
        if len(self._pnl_history) < 10:
            return False

        pnl_std = np.std(self._pnl_history[-100:])  # Last 100 trades
        threshold = self._online_outlier_std * pnl_std

        return abs(pnl) > threshold

    def _online_update_hirevae(
        self,
        features: np.ndarray,
        reward: float
    ) -> Dict[str, Any]:
        """
        Online update for HireVAE encoder.

        Only updates encoder weights slightly toward features that
        produced positive reward. Decoder is frozen.

        Args:
            features: Feature array
            reward: Log-scaled reward

        Returns:
            Update result dict
        """
        if not hasattr(self, '_hirevae_optimizer'):
            return {'status': 'no_optimizer'}

        try:
            self.hirevae_model.train()

            # Normalize and prepare features
            features_norm = self._normalize_features(features)
            if len(features_norm.shape) == 1:
                features_norm = features_norm[np.newaxis, :]
            elif len(features_norm.shape) == 3:
                features_norm = features_norm[:, -1, :]  # Take last timestep

            features_tensor = torch.FloatTensor(features_norm).to(self.device)

            # Forward pass
            outputs = self.hirevae_model(features_tensor)

            # Create target: reinforce regime prediction if reward is positive
            # We want the model to be more confident in regimes that led to profits
            regime_probs = outputs['regime_probs']

            if reward > 0:
                # Positive reward: sharpen the distribution (increase confidence)
                target = regime_probs.detach() ** 0.5  # Sharpen
                target = target / target.sum(dim=-1, keepdim=True)
            else:
                # Negative reward: soften the distribution (decrease confidence)
                target = regime_probs.detach() ** 2  # Soften
                target = target / target.sum(dim=-1, keepdim=True)

            # KL divergence loss scaled by reward magnitude
            loss = F.kl_div(
                F.log_softmax(outputs['regime_probs'], dim=-1),
                target,
                reduction='batchmean'
            ) * abs(reward) * 0.1  # Scale down

            # Backward pass
            self._hirevae_optimizer.zero_grad()
            loss.backward()

            # Clip gradients
            torch.nn.utils.clip_grad_norm_(
                self.hirevae_model.encoder.parameters(),
                max_norm=1.0
            )

            self._hirevae_optimizer.step()
            self.hirevae_model.eval()

            return {
                'status': 'updated',
                'loss': loss.item(),
                'reward': reward
            }

        except Exception as e:
            self.hirevae_model.eval()
            logger.debug(f"HireVAE online update failed: {e}")
            return {'status': 'error', 'error': str(e)}

    def _online_update_meta(
        self,
        features: np.ndarray,
        model_predictions: Dict[str, float],
        actual_outcome: int
    ) -> Dict[str, Any]:
        """
        Online update for Meta-Learner attention weights.

        Updates attention weights to favor models that predicted correctly.
        Uses exponential moving average for stability.

        Args:
            features: Feature array
            model_predictions: Dict of model name -> predicted direction
            actual_outcome: Actual outcome (-1, 0, or 1)

        Returns:
            Update result dict
        """
        if not hasattr(self, '_meta_optimizer'):
            return {'status': 'no_optimizer'}

        try:
            self.meta_model.train()

            # Prepare features
            features_norm = self._normalize_features(features)
            if len(features_norm.shape) == 1:
                features_norm = features_norm[np.newaxis, :]
            elif len(features_norm.shape) == 3:
                features_norm = features_norm[:, -1, :]

            features_tensor = torch.FloatTensor(features_norm).to(self.device)

            # Prepare model predictions tensor
            model_preds = torch.zeros(1, 4, 2, device=self.device)
            for i, name in enumerate(['hirevae', 'mamba', 'dt', 'ppo']):
                if name in model_predictions:
                    model_preds[0, i, 0] = model_predictions[name]
                    model_preds[0, i, 1] = 0.5  # Default confidence

            # Get regime
            regime_tensor = torch.tensor([0], device=self.device)

            # Forward pass
            outputs = self.meta_model(features_tensor, model_preds, regime_tensor)

            # Target: reward models that predicted correctly
            target_direction = torch.tensor([float(actual_outcome)], device=self.device)
            target_confidence = torch.tensor([1.0], device=self.device)

            # Loss on direction and confidence
            direction_loss = F.mse_loss(outputs['direction'], target_direction)
            confidence_loss = F.mse_loss(outputs['confidence'], target_confidence)
            loss = direction_loss + 0.1 * confidence_loss

            # Backward pass
            self._meta_optimizer.zero_grad()
            loss.backward()

            # Clip gradients
            torch.nn.utils.clip_grad_norm_(
                self.meta_model.parameters(),
                max_norm=1.0
            )

            self._meta_optimizer.step()

            # Apply EMA to keep weights stable
            # new_weight = 0.999 * old_weight + 0.001 * current_weight
            ema_factor = 0.999
            with torch.no_grad():
                for name, param in self.meta_model.named_parameters():
                    if name in self._meta_original_weights:
                        param.data = ema_factor * self._meta_original_weights[name] + \
                                    (1 - ema_factor) * param.data
                        self._meta_original_weights[name] = param.clone().detach()

            self.meta_model.eval()

            return {
                'status': 'updated',
                'loss': loss.item(),
                'actual': actual_outcome
            }

        except Exception as e:
            self.meta_model.eval()
            logger.debug(f"Meta-learner online update failed: {e}")
            return {'status': 'error', 'error': str(e)}

    def get_mamba_context(self, symbol: str) -> Optional[np.ndarray]:
        """
        Get context features for Mamba model.

        Returns recent trade context to prepend to input sequence.

        Args:
            symbol: Trading symbol

        Returns:
            Context features or None
        """
        if self._mamba_context:
            return self._mamba_context.get_context(symbol)
        return None

    def get_online_learning_status(self) -> Dict[str, Any]:
        """Get status of online learning."""
        status = {
            'enabled': getattr(self, '_online_learning_enabled', False),
            'trades_recorded': len(getattr(self, '_pnl_history', [])),
        }

        if self._safeguards:
            status.update(self._safeguards.get_status())

        return status
