"""
HireVAE: Hierarchical VAE for Market Regime Classification
==========================================================

- Input: (batch, seq_len, 133) features
- Output: 8 regime probabilities

Regimes:
0: bull_trending     - Strong uptrend, momentum
1: bull_pullback     - Uptrend, retracing
2: bear_trending     - Strong downtrend, momentum
3: bear_pullback     - Downtrend, retracing
4: range_high_vol    - Ranging, high volatility (mean reversion)
5: range_low_vol     - Ranging, low volatility (accumulation)
6: breakout_up       - Breaking out upward
7: breakout_down     - Breaking out downward
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

REGIME_NAMES = [
    'bull_trending',      # 0: Strong uptrend, momentum
    'bull_pullback',      # 1: Uptrend, retracing
    'bear_trending',      # 2: Strong downtrend, momentum
    'bear_pullback',      # 3: Downtrend, retracing
    'range_high_vol',     # 4: Ranging, high volatility (mean reversion)
    'range_low_vol',      # 5: Ranging, low volatility (accumulation)
    'breakout_up',        # 6: Breaking out upward
    'breakout_down',      # 7: Breaking out downward
]


class HireVAE(nn.Module):
    """
    Hierarchical VAE for market regime classification.

    - Input: (batch, seq_len, 133) features
    - Output: 8 regime probabilities
    """

    def __init__(self, input_size: int = 133, hidden_size: int = 128,
                 latent_size: int = 32, num_regimes: int = 8):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.num_regimes = num_regimes

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

        # VAE latent space
        self.fc_mu = nn.Linear(hidden_size, latent_size)
        self.fc_logvar = nn.Linear(hidden_size, latent_size)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, input_size),
        )

        # Regime classifier (from latent space)
        self.regime_head = nn.Sequential(
            nn.Linear(latent_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, num_regimes),
        )

    def encode(self, x):
        # x: (batch, seq_len, features) -> use last timestep or mean
        if len(x.shape) == 3:
            x = x[:, -1, :]  # Use last timestep

        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        regime_logits = self.regime_head(z)
        regime_probs = F.softmax(regime_logits, dim=-1)
        return recon, mu, logvar, regime_probs

    def loss_function(self, recon, x, mu, logvar, regime_probs):
        """VAE loss: reconstruction + KL divergence + regime entropy."""
        # Use last timestep of x for reconstruction
        if len(x.shape) == 3:
            x_target = x[:, -1, :]
        else:
            x_target = x

        # Reconstruction loss
        recon_loss = F.mse_loss(recon, x_target, reduction='mean')

        # KL divergence
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

        # Entropy regularization (encourage diverse regime predictions)
        entropy = -torch.mean(regime_probs * torch.log(regime_probs + 1e-10))

        return recon_loss + 0.1 * kl_loss - 0.01 * entropy

    def predict(self, x):
        """Get regime prediction."""
        self.eval()
        with torch.no_grad():
            _, _, _, regime_probs = self.forward(x)
            return torch.argmax(regime_probs, dim=-1)

    def get_regime_probs(self, x):
        """Get full regime probability distribution."""
        self.eval()
        with torch.no_grad():
            _, _, _, regime_probs = self.forward(x)
            return regime_probs
