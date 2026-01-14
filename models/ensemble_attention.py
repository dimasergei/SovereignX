"""
Attention-Based Meta-Learner Ensemble
Dynamically weights predictions from multiple models based on market context.

Key advantages:
- Learns which models to trust in which market conditions
- Cross-attention between market state and model predictions
- Regime-aware weighting with performance tracking
- Online adaptation for changing market dynamics

Reference: Combines ideas from attention mechanisms and meta-learning for trading.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from collections import deque
import logging

logger = logging.getLogger(__name__)

# Check for PyTorch availability
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not installed - Attention Meta-Learner disabled")


if TORCH_AVAILABLE:

    class ModelAttention(nn.Module):
        """Cross-attention between market state and model predictions."""

        def __init__(
            self,
            market_dim: int = 69,
            num_models: int = 4,
            d_model: int = 64,
            n_heads: int = 4,
            dropout: float = 0.1,
        ):
            super().__init__()
            self.num_models = num_models
            self.d_model = d_model
            self.n_heads = n_heads
            self.d_head = d_model // n_heads

            assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

            # Project market state to query
            self.market_proj = nn.Sequential(
                nn.Linear(market_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )

            # Project model predictions (direction + confidence) to keys/values
            # Each model provides: direction (-1 to 1) and confidence (0 to 1)
            self.pred_proj = nn.Sequential(
                nn.Linear(2, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )

            # Query, Key, Value projections for attention
            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, d_model)
            self.v_proj = nn.Linear(d_model, d_model)
            self.out_proj = nn.Linear(d_model, d_model)

            self.dropout = nn.Dropout(dropout)

        def forward(
            self,
            market_state: torch.Tensor,
            model_predictions: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Compute attention-weighted combination of model predictions.

            Args:
                market_state: Market features (batch, market_dim)
                model_predictions: Model outputs (batch, num_models, 2)
                    where 2 = (direction, confidence)

            Returns:
                weighted_output: Attention-weighted features (batch, d_model)
                attention_weights: Per-model attention weights (batch, num_models)
            """
            B = market_state.shape[0]

            # Project market state to query
            market_emb = self.market_proj(market_state)  # (B, d_model)
            q = self.q_proj(market_emb).unsqueeze(1)  # (B, 1, d_model)

            # Project model predictions to keys and values
            pred_emb = self.pred_proj(model_predictions)  # (B, num_models, d_model)
            k = self.k_proj(pred_emb)  # (B, num_models, d_model)
            v = self.v_proj(pred_emb)  # (B, num_models, d_model)

            # Reshape for multi-head attention
            q = q.view(B, 1, self.n_heads, self.d_head).transpose(1, 2)
            k = k.view(B, self.num_models, self.n_heads, self.d_head).transpose(1, 2)
            v = v.view(B, self.num_models, self.n_heads, self.d_head).transpose(1, 2)

            # Compute attention scores
            attn = (q @ k.transpose(-2, -1)) * (self.d_head ** -0.5)
            attn = F.softmax(attn, dim=-1)
            attn = self.dropout(attn)

            # Apply attention to values
            out = (attn @ v).transpose(1, 2).reshape(B, 1, self.d_model)
            out = self.out_proj(out).squeeze(1)

            # Extract attention weights (average across heads)
            attention_weights = attn.mean(dim=1).squeeze(1)  # (B, num_models)

            return out, attention_weights


    class AttentionMetaLearner(nn.Module):
        """
        Meta-learner that combines predictions from multiple models using
        learned attention weights based on market context.

        Architecture:
        1. Cross-attention between market state and model predictions
        2. Regime-aware bias for weighting
        3. Final prediction head with uncertainty estimation

        The model learns which base models to trust in which market conditions,
        effectively learning a dynamic ensemble strategy.
        """

        def __init__(
            self,
            market_dim: int = 69,
            num_models: int = 4,
            num_regimes: int = 4,
            d_model: int = 64,
            n_heads: int = 4,
            dropout: float = 0.1,
            model_names: List[str] = None,
        ):
            super().__init__()
            self.market_dim = market_dim
            self.num_models = num_models
            self.num_regimes = num_regimes
            self.d_model = d_model
            self.n_heads = n_heads
            self.dropout_rate = dropout
            self.model_names = model_names or ['hirevae', 'mamba', 'dt', 'ppo']

            # Cross-attention module
            self.attention = ModelAttention(
                market_dim=market_dim,
                num_models=num_models,
                d_model=d_model,
                n_heads=n_heads,
                dropout=dropout,
            )

            # Regime embedding for regime-aware weighting
            self.regime_embed = nn.Embedding(num_regimes, d_model)

            # Combine attention output with regime info
            self.combiner = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
            )

            # Final prediction head
            # Output: direction (-1 to 1), confidence (0 to 1), uncertainty
            self.pred_head = nn.Linear(d_model // 2, 3)

            # Per-model weight bias (learned preference for each model)
            self.model_bias = nn.Parameter(torch.zeros(num_models))

            self._init_weights()

            params = sum(p.numel() for p in self.parameters())
            logger.info(f"Built AttentionMetaLearner: {num_models} models, "
                       f"{num_regimes} regimes, {params:,} parameters")

        def _init_weights(self):
            """Initialize weights with truncated normal."""
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.trunc_normal_(module.weight, std=0.02)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.LayerNorm):
                    nn.init.ones_(module.weight)
                    nn.init.zeros_(module.bias)
                elif isinstance(module, nn.Embedding):
                    nn.init.normal_(module.weight, std=0.02)

        def forward(
            self,
            market_state: torch.Tensor,
            model_predictions: torch.Tensor,
            regime: torch.Tensor,
        ) -> Dict[str, torch.Tensor]:
            """
            Forward pass through the meta-learner.

            Args:
                market_state: Market features (batch, market_dim)
                model_predictions: Model outputs (batch, num_models, 2)
                regime: Current regime index (batch,)

            Returns:
                Dictionary with direction, confidence, uncertainty, weights
            """
            # Cross-attention between market state and predictions
            attn_out, raw_weights = self.attention(market_state, model_predictions)

            # Add learned model bias to weights
            biased_weights = raw_weights + F.softmax(self.model_bias, dim=0)
            weights = F.softmax(biased_weights, dim=-1)

            # Get regime embedding
            regime_emb = self.regime_embed(regime)  # (B, d_model)

            # Combine attention output with regime info
            combined = torch.cat([attn_out, regime_emb], dim=-1)
            hidden = self.combiner(combined)

            # Final prediction
            output = self.pred_head(hidden)
            direction = torch.tanh(output[:, 0])  # -1 to 1
            confidence = torch.sigmoid(output[:, 1])  # 0 to 1
            uncertainty = F.softplus(output[:, 2])  # > 0

            return {
                'direction': direction,
                'confidence': confidence,
                'uncertainty': uncertainty,
                'weights': weights,
                'raw_weights': raw_weights,
            }

        def compute_ensemble_prediction(
            self,
            market_state: torch.Tensor,
            model_predictions: torch.Tensor,
            regime: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Compute final ensemble prediction using attention weights.

            Args:
                market_state: Market features (batch, market_dim)
                model_predictions: Model outputs (batch, num_models, 2)
                regime: Current regime index (batch,)

            Returns:
                final_direction: Weighted ensemble direction (batch,)
                final_confidence: Weighted ensemble confidence (batch,)
            """
            outputs = self.forward(market_state, model_predictions, regime)
            weights = outputs['weights']  # (B, num_models)

            # Weighted combination of model predictions
            directions = model_predictions[:, :, 0]  # (B, num_models)
            confidences = model_predictions[:, :, 1]  # (B, num_models)

            weighted_direction = (weights * directions).sum(dim=-1)
            weighted_confidence = (weights * confidences).sum(dim=-1)

            # Blend with learned prediction
            alpha = 0.5  # Blend factor
            final_direction = alpha * outputs['direction'] + (1 - alpha) * weighted_direction
            final_confidence = alpha * outputs['confidence'] + (1 - alpha) * weighted_confidence

            return final_direction, final_confidence

        def loss(
            self,
            outputs: Dict[str, torch.Tensor],
            target_direction: torch.Tensor,
            target_confidence: Optional[torch.Tensor] = None,
        ) -> Dict[str, torch.Tensor]:
            """
            Compute training loss.

            Args:
                outputs: Forward pass outputs
                target_direction: True direction (-1, 0, or 1)
                target_confidence: Optional target confidence

            Returns:
                Dictionary with total, direction, confidence, entropy losses
            """
            # Direction loss (MSE or classification)
            direction_loss = F.mse_loss(outputs['direction'], target_direction.float())

            # Confidence calibration loss (if targets provided)
            if target_confidence is not None:
                confidence_loss = F.mse_loss(outputs['confidence'], target_confidence)
            else:
                # Encourage high confidence when direction is correct
                correct = (torch.sign(outputs['direction']) == torch.sign(target_direction)).float()
                confidence_loss = F.binary_cross_entropy(outputs['confidence'], correct)

            # Weight entropy regularization (encourage diverse weighting)
            weights = outputs['weights']
            entropy = -(weights * torch.log(weights + 1e-10)).sum(dim=-1).mean()
            entropy_reg = -0.1 * entropy  # Maximize entropy

            # Uncertainty calibration (uncertainty should correlate with errors)
            error = (outputs['direction'] - target_direction.float()).abs()
            uncertainty_loss = F.mse_loss(outputs['uncertainty'], error)

            total = direction_loss + 0.5 * confidence_loss + entropy_reg + 0.1 * uncertainty_loss

            return {
                'total': total,
                'direction': direction_loss,
                'confidence': confidence_loss,
                'entropy': entropy,
                'uncertainty': uncertainty_loss,
            }

        def get_model_weights(self) -> Dict[str, float]:
            """Get current model bias weights as a dictionary."""
            weights = F.softmax(self.model_bias, dim=0).detach().cpu().numpy()
            return {name: float(w) for name, w in zip(self.model_names, weights)}

        def save(self, path: str):
            """Save model to file."""
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)

            torch.save({
                'state_dict': self.state_dict(),
                'config': {
                    'market_dim': self.market_dim,
                    'num_models': self.num_models,
                    'num_regimes': self.num_regimes,
                    'd_model': self.d_model,
                    'n_heads': self.n_heads,
                    'dropout': self.dropout_rate,
                    'model_names': self.model_names,
                }
            }, path)
            logger.info(f"Saved AttentionMetaLearner to {path}")

        @classmethod
        def load(cls, path: str) -> 'AttentionMetaLearner':
            """Load model from file."""
            state = torch.load(path, map_location='cpu')
            model = cls(**state['config'])
            model.load_state_dict(state['state_dict'])
            logger.info(f"Loaded AttentionMetaLearner from {path}")
            return model


    class MetaLearnerAdapter:
        """
        Adapter for using AttentionMetaLearner in the signal pipeline.
        Maintains performance history for each model and provides online updates.
        """

        def __init__(
            self,
            model_path: str = None,
            model_names: List[str] = None,
            history_length: int = 100,
        ):
            self.model = None
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.model_names = model_names or ['hirevae', 'mamba', 'dt', 'ppo']

            # Performance tracking per model
            self.performance_history: Dict[str, deque] = {
                name: deque(maxlen=history_length)
                for name in self.model_names
            }

            # Normalization parameters
            self.market_mean = None
            self.market_std = None

            if model_path and Path(model_path).exists():
                self.load(model_path)

        def load(self, path: str):
            """Load model and normalization parameters."""
            self.model = AttentionMetaLearner.load(path)
            self.model.to(self.device)
            self.model.eval()

            # Try to load normalization params
            norm_path = Path(path).parent / 'meta_norm.npz'
            if norm_path.exists():
                norm_data = np.load(norm_path)
                self.market_mean = norm_data['mean']
                self.market_std = norm_data['std']
                logger.info(f"Loaded normalization params from {norm_path}")

            logger.info(f"MetaLearnerAdapter loaded from {path}")

        def _normalize_market(self, features: np.ndarray) -> np.ndarray:
            """Apply normalization to market features."""
            if self.market_mean is not None and self.market_std is not None:
                if features.shape[-1] == len(self.market_mean):
                    return (features - self.market_mean) / (self.market_std + 1e-8)
            return features

        def predict(
            self,
            market_features: np.ndarray,
            model_predictions: Dict[str, Dict],
            regime: int = 0,
        ) -> Dict:
            """
            Combine model predictions using learned attention.

            Args:
                market_features: Market features (market_dim,)
                model_predictions: Dict mapping model name to prediction dict
                    Each prediction should have 'direction' and 'confidence'
                regime: Current regime index

            Returns:
                Dictionary with direction, confidence, weights, action
            """
            if self.model is None:
                # Fallback to simple averaging
                return self._fallback_predict(model_predictions)

            # Normalize market features
            market_features = self._normalize_market(market_features)

            # Build prediction tensor
            pred_list = []
            for name in self.model_names:
                if name in model_predictions:
                    pred = model_predictions[name]
                    direction = pred.get('direction', 0.0)
                    confidence = pred.get('confidence', 0.5)
                else:
                    direction = 0.0
                    confidence = 0.5
                pred_list.append([direction, confidence])

            # Convert to tensors
            market_t = torch.FloatTensor(market_features).unsqueeze(0).to(self.device)
            pred_t = torch.FloatTensor([pred_list]).to(self.device)
            regime_t = torch.LongTensor([regime]).to(self.device)

            self.model.eval()
            with torch.no_grad():
                outputs = self.model(market_t, pred_t, regime_t)
                final_dir, final_conf = self.model.compute_ensemble_prediction(
                    market_t, pred_t, regime_t
                )

            direction = final_dir.item()
            confidence = final_conf.item()
            weights = outputs['weights'].squeeze().cpu().numpy()

            # Convert to action
            if direction > 0.2:
                action = 2  # buy
                action_name = 'buy'
            elif direction < -0.2:
                action = 0  # sell
                action_name = 'sell'
            else:
                action = 1  # hold
                action_name = 'hold'

            return {
                'direction': direction,
                'confidence': confidence,
                'uncertainty': outputs['uncertainty'].item(),
                'action': action,
                'action_name': action_name,
                'weights': {name: float(w) for name, w in zip(self.model_names, weights)},
                'model_bias': self.model.get_model_weights(),
            }

        def _fallback_predict(self, model_predictions: Dict[str, Dict]) -> Dict:
            """Simple averaging fallback when model not loaded."""
            directions = []
            confidences = []

            for name in self.model_names:
                if name in model_predictions:
                    pred = model_predictions[name]
                    directions.append(pred.get('direction', 0.0))
                    confidences.append(pred.get('confidence', 0.5))

            if not directions:
                return {
                    'direction': 0.0,
                    'confidence': 0.5,
                    'action': 1,
                    'action_name': 'hold',
                    'weights': {},
                }

            avg_direction = np.mean(directions)
            avg_confidence = np.mean(confidences)

            if avg_direction > 0.2:
                action, action_name = 2, 'buy'
            elif avg_direction < -0.2:
                action, action_name = 0, 'sell'
            else:
                action, action_name = 1, 'hold'

            return {
                'direction': avg_direction,
                'confidence': avg_confidence,
                'action': action,
                'action_name': action_name,
                'weights': {name: 1.0 / len(self.model_names) for name in self.model_names},
            }

        def update_performance(
            self,
            model_name: str,
            prediction: float,
            actual_outcome: float,
        ):
            """
            Update performance history for a model.

            Args:
                model_name: Name of the model
                prediction: Predicted direction (-1 to 1)
                actual_outcome: Actual return or direction
            """
            if model_name in self.performance_history:
                # Score: 1 if prediction direction matched outcome, 0 otherwise
                correct = (np.sign(prediction) == np.sign(actual_outcome))
                self.performance_history[model_name].append(float(correct))

        def get_performance_stats(self) -> Dict[str, Dict]:
            """Get performance statistics for each model."""
            stats = {}
            for name, history in self.performance_history.items():
                if len(history) > 0:
                    accuracy = np.mean(list(history))
                    stats[name] = {
                        'accuracy': accuracy,
                        'sample_count': len(history),
                    }
                else:
                    stats[name] = {'accuracy': 0.5, 'sample_count': 0}
            return stats

        def online_update(
            self,
            market_features: np.ndarray,
            model_predictions: Dict[str, Dict],
            regime: int,
            actual_direction: float,
            learning_rate: float = 1e-5,
        ) -> float:
            """
            Online update with single observation.

            Args:
                market_features: Market features
                model_predictions: Model predictions
                regime: Current regime
                actual_direction: Actual outcome direction
                learning_rate: Learning rate

            Returns:
                Loss value after update
            """
            if self.model is None:
                return 0.0

            self.model.train()
            optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

            # Prepare inputs
            market_features = self._normalize_market(market_features)
            pred_list = []
            for name in self.model_names:
                if name in model_predictions:
                    pred = model_predictions[name]
                    pred_list.append([pred.get('direction', 0.0), pred.get('confidence', 0.5)])
                else:
                    pred_list.append([0.0, 0.5])

            market_t = torch.FloatTensor(market_features).unsqueeze(0).to(self.device)
            pred_t = torch.FloatTensor([pred_list]).to(self.device)
            regime_t = torch.LongTensor([regime]).to(self.device)
            target_t = torch.FloatTensor([actual_direction]).to(self.device)

            outputs = self.model(market_t, pred_t, regime_t)
            losses = self.model.loss(outputs, target_t)

            optimizer.zero_grad()
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()

            self.model.eval()
            return losses['total'].item()

        def reset_performance_history(self):
            """Reset performance tracking."""
            for name in self.model_names:
                self.performance_history[name].clear()
            logger.debug("MetaLearnerAdapter performance history reset")

        def is_ready(self) -> bool:
            """Check if model is loaded and ready."""
            return self.model is not None

        def get_status(self) -> Dict:
            """Get adapter status."""
            return {
                'model_loaded': self.model is not None,
                'model_names': self.model_names,
                'performance': self.get_performance_stats(),
                'model_bias': self.model.get_model_weights() if self.model else {},
            }


else:
    # Stub classes when PyTorch not available
    class ModelAttention:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch required for ModelAttention. Install with: pip install torch")

    class AttentionMetaLearner:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch required for AttentionMetaLearner. Install with: pip install torch")

    class MetaLearnerAdapter:
        def __init__(self, *args, **kwargs):
            self.model = None
            self.model_names = kwargs.get('model_names', ['hirevae', 'mamba', 'dt', 'ppo'])

        def predict(self, market_features, model_predictions, regime=0):
            return {
                'direction': 0.0,
                'confidence': 0.5,
                'action': 1,
                'action_name': 'hold',
                'weights': {},
            }

        def is_ready(self):
            return False

        def get_status(self):
            return {'model_loaded': False, 'model_names': self.model_names}
