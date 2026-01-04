"""
HireVAE: Hierarchical Regime-Switch VAE for Market Regime Detection
State-of-the-art regime detection that adapts online to changing market conditions.

Key advantages over HMM:
- Learns hierarchical relationship between regimes and factors
- Online adaptive (updates with new data)
- Neural network flexibility
- Better regime transitions in volatile markets

Reference: IJCAI 2023 - "HireVAE: An Online and Adaptive Factor Model"
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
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
    logger.warning("PyTorch not installed - HireVAE model disabled")


if TORCH_AVAILABLE:

    class RegimeEncoder(nn.Module):
        """Encodes market features into regime posterior distribution."""

        def __init__(self, input_size: int, hidden_size: int, latent_size: int, num_regimes: int):
            super().__init__()
            self.num_regimes = num_regimes

            self.encoder = nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
            )

            # Regime classification head
            self.regime_head = nn.Linear(hidden_size, num_regimes)

            # Regime-specific VAE heads (mu and logvar per regime)
            self.mu_heads = nn.ModuleList([
                nn.Linear(hidden_size, latent_size) for _ in range(num_regimes)
            ])
            self.logvar_heads = nn.ModuleList([
                nn.Linear(hidden_size, latent_size) for _ in range(num_regimes)
            ])

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            """
            Encode input to regime probabilities and latent distribution.

            Args:
                x: Input features (batch, input_size)

            Returns:
                regime_probs: Regime probabilities (batch, num_regimes)
                z: Sampled latent (batch, latent_size)
                mu: Latent mean (batch, latent_size)
                logvar: Latent log variance (batch, latent_size)
            """
            h = self.encoder(x)

            # Regime probabilities
            regime_logits = self.regime_head(h)
            regime_probs = F.softmax(regime_logits, dim=-1)

            # Regime-specific mu and logvar
            mus = torch.stack([head(h) for head in self.mu_heads], dim=1)  # (batch, num_regimes, latent)
            logvars = torch.stack([head(h) for head in self.logvar_heads], dim=1)

            # Weighted combination based on regime probabilities
            mu = (regime_probs.unsqueeze(-1) * mus).sum(dim=1)
            logvar = (regime_probs.unsqueeze(-1) * logvars).sum(dim=1)

            # Reparameterization trick
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std

            return regime_probs, z, mu, logvar


    class FactorDecoder(nn.Module):
        """Decodes latent + regime into factor predictions (reconstruction)."""

        def __init__(self, latent_size: int, hidden_size: int, output_size: int, num_regimes: int):
            super().__init__()
            self.regime_embedding = nn.Embedding(num_regimes, hidden_size)

            self.decoder = nn.Sequential(
                nn.Linear(latent_size + hidden_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, output_size),
            )

        def forward(self, z: torch.Tensor, regime: torch.Tensor) -> torch.Tensor:
            """
            Decode latent to reconstructed input.

            Args:
                z: Latent vector (batch, latent_size)
                regime: Regime indices (batch,)

            Returns:
                Reconstructed input (batch, output_size)
            """
            regime_emb = self.regime_embedding(regime)
            h = torch.cat([z, regime_emb], dim=-1)
            return self.decoder(h)


    class HireVAE(nn.Module):
        """
        Hierarchical Regime-Switch VAE for financial regime detection.

        Architecture:
        1. Encoder: Market features → Regime probabilities + Latent z
        2. Decoder: z + Regime → Reconstructed features

        Training objective: ELBO = Reconstruction + KL divergence + Regime entropy

        This replaces HMM with a neural network that:
        - Learns non-linear regime boundaries
        - Adapts online to new market conditions
        - Provides uncertainty estimates via latent distribution
        """

        def __init__(
            self,
            input_size: int = 80,
            hidden_size: int = 128,
            latent_size: int = 32,
            num_regimes: int = 4,
            regime_names: List[str] = None,
        ):
            super().__init__()
            self.input_size = input_size
            self.hidden_size = hidden_size
            self.latent_size = latent_size
            self.num_regimes = num_regimes
            self.regime_names = regime_names or ['bull_volatile', 'bull_quiet', 'bear_volatile', 'bear_quiet']

            # Encoder and decoder
            self.encoder = RegimeEncoder(input_size, hidden_size, latent_size, num_regimes)
            self.decoder = FactorDecoder(latent_size, hidden_size, input_size, num_regimes)

            # Prior parameters (standard normal)
            self.register_buffer('prior_mu', torch.zeros(latent_size))
            self.register_buffer('prior_logvar', torch.zeros(latent_size))

            self._init_weights()

            params = sum(p.numel() for p in self.parameters())
            logger.info(f"Built HireVAE: {num_regimes} regimes, {latent_size} latent dims, "
                       f"{input_size} input size, {params:,} parameters")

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

        def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
            """
            Forward pass through the VAE.

            Args:
                x: Input features (batch, input_size)

            Returns:
                Dictionary with regime_probs, regime, z, mu, logvar, x_recon
            """
            regime_probs, z, mu, logvar = self.encoder(x)

            # Most likely regime for decoding
            regime = torch.argmax(regime_probs, dim=-1)

            # Reconstruction
            x_recon = self.decoder(z, regime)

            return {
                'regime_probs': regime_probs,
                'regime': regime,
                'z': z,
                'mu': mu,
                'logvar': logvar,
                'x_recon': x_recon,
            }

        def loss(self, x: torch.Tensor, outputs: Dict, beta: float = 1.0) -> Dict[str, torch.Tensor]:
            """
            Compute ELBO loss.

            Args:
                x: Original input (batch, input_size)
                outputs: Forward pass outputs
                beta: KL weight (for beta-VAE warmup)

            Returns:
                Dictionary with total, recon, kl, entropy losses
            """
            # Reconstruction loss (MSE)
            recon_loss = F.mse_loss(outputs['x_recon'], x, reduction='mean')

            # KL divergence from standard normal prior
            kl_loss = -0.5 * torch.mean(
                1 + outputs['logvar'] - outputs['mu'].pow(2) - outputs['logvar'].exp()
            )

            # Regime entropy (encourage diverse regime usage)
            entropy = -(outputs['regime_probs'] * torch.log(outputs['regime_probs'] + 1e-10)).sum(dim=-1).mean()

            # Total loss (subtract entropy to encourage it)
            total = recon_loss + beta * kl_loss - 0.1 * entropy

            return {
                'total': total,
                'recon': recon_loss,
                'kl': kl_loss,
                'entropy': entropy,
            }

        def detect_regime(self, x: torch.Tensor) -> Dict:
            """
            Online regime detection for live trading.

            Args:
                x: Input features (input_size,) or (1, input_size)

            Returns:
                Dictionary with regime index, name, probabilities, confidence, latent
            """
            self.eval()
            if x.dim() == 1:
                x = x.unsqueeze(0)

            with torch.no_grad():
                outputs = self.forward(x)
                regime_probs = outputs['regime_probs']
                regime_idx = outputs['regime'][0].item()
                confidence = regime_probs[0, regime_idx].item()

            return {
                'regime': regime_idx,
                'regime_name': self.regime_names[regime_idx],
                'probabilities': regime_probs.squeeze().cpu().numpy(),
                'confidence': confidence,
                'latent': outputs['z'].squeeze().cpu().numpy(),
            }

        def update_online(self, x: torch.Tensor, learning_rate: float = 1e-5) -> float:
            """
            Online update with single observation (for adapting to new market conditions).

            Args:
                x: New observation (input_size,) or (1, input_size)
                learning_rate: Learning rate for online update

            Returns:
                Loss value after update
            """
            self.train()
            optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

            if x.dim() == 1:
                x = x.unsqueeze(0)

            outputs = self.forward(x)
            losses = self.loss(x, outputs, beta=0.5)  # Lower beta for online updates

            optimizer.zero_grad()
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            optimizer.step()

            self.eval()
            return losses['total'].item()

        def get_regime_statistics(self, x: torch.Tensor) -> Dict:
            """
            Get detailed regime statistics for a batch.

            Args:
                x: Input features (batch, input_size)

            Returns:
                Statistics dictionary
            """
            self.eval()
            with torch.no_grad():
                outputs = self.forward(x)
                regimes = outputs['regime'].cpu().numpy()
                probs = outputs['regime_probs'].cpu().numpy()

            stats = {
                'regime_counts': {},
                'regime_percentages': {},
                'mean_confidence': probs.max(axis=1).mean(),
            }

            for i, name in enumerate(self.regime_names):
                count = (regimes == i).sum()
                stats['regime_counts'][name] = int(count)
                stats['regime_percentages'][name] = float(count / len(regimes) * 100)

            return stats

        def save(self, path: str):
            """Save model to file."""
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)

            torch.save({
                'state_dict': self.state_dict(),
                'config': {
                    'input_size': self.input_size,
                    'hidden_size': self.hidden_size,
                    'latent_size': self.latent_size,
                    'num_regimes': self.num_regimes,
                    'regime_names': self.regime_names,
                }
            }, path)
            logger.info(f"Saved HireVAE to {path}")

        @classmethod
        def load(cls, path: str) -> 'HireVAE':
            """Load model from file."""
            state = torch.load(path, map_location='cpu')
            model = cls(**state['config'])
            model.load_state_dict(state['state_dict'])
            logger.info(f"Loaded HireVAE from {path}")
            return model


    class HireVAEAdapter:
        """
        Adapter for using HireVAE in the ML pipeline.
        Matches the interface expected by signal generation (similar to HMM).
        """

        def __init__(self, model_path: str = None):
            self.model = None
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.norm_mean = None
            self.norm_std = None

            if model_path and Path(model_path).exists():
                self.load(model_path)

        def load(self, path: str):
            """Load model and normalization parameters."""
            self.model = HireVAE.load(path)
            self.model.to(self.device)
            self.model.eval()

            # Try to load normalization params
            norm_path = Path(path).parent / 'hirevae_norm.npz'
            if norm_path.exists():
                norm_data = np.load(norm_path)
                self.norm_mean = norm_data['mean']
                self.norm_std = norm_data['std']
                logger.info(f"Loaded normalization params from {norm_path}")

            logger.info(f"HireVAEAdapter loaded from {path}")

        def _normalize(self, features: np.ndarray) -> np.ndarray:
            """Apply normalization if available."""
            if self.norm_mean is not None and self.norm_std is not None:
                # Handle dimension mismatch gracefully
                if features.shape[-1] == len(self.norm_mean):
                    return (features - self.norm_mean) / (self.norm_std + 1e-8)
            return features

        def predict(self, features: np.ndarray) -> Dict:
            """
            Predict regime from features.

            Args:
                features: Input features (n_features,) or (batch, n_features)

            Returns:
                Dictionary with regime, regime_name, probabilities, confidence
            """
            if self.model is None:
                return {'regime': 0, 'regime_name': 'unknown', 'confidence': 0.5, 'probabilities': np.array([0.25] * 4)}

            # Normalize
            features = self._normalize(features)

            # Convert to tensor
            x = torch.FloatTensor(features).to(self.device)

            return self.model.detect_regime(x)

        def get_regime_name(self, features: np.ndarray) -> str:
            """Get regime name string."""
            result = self.predict(features)
            return result['regime_name']

        def get_regime_index(self, features: np.ndarray) -> int:
            """Get regime index."""
            result = self.predict(features)
            return result['regime']

        def update(self, features: np.ndarray) -> float:
            """
            Online update with new observation.

            Args:
                features: New observation features

            Returns:
                Loss value after update
            """
            if self.model is None:
                return 0.0

            features = self._normalize(features)
            x = torch.FloatTensor(features).to(self.device)
            return self.model.update_online(x)

        def is_ready(self) -> bool:
            """Check if model is loaded and ready."""
            return self.model is not None


else:
    # Stub classes when PyTorch not available
    class RegimeEncoder:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch required for RegimeEncoder. Install with: pip install torch")

    class FactorDecoder:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch required for FactorDecoder. Install with: pip install torch")

    class HireVAE:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch required for HireVAE. Install with: pip install torch")

    class HireVAEAdapter:
        def __init__(self, *args, **kwargs):
            self.model = None

        def predict(self, features):
            return {'regime': 0, 'regime_name': 'unknown', 'confidence': 0.5}

        def get_regime_name(self, features):
            return 'unknown'

        def is_ready(self):
            return False
