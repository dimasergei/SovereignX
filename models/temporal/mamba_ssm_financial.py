"""
FinancialMamba2 - Production Mamba2 for Multi-Timeframe Trading
================================================================

- 133 input features (MTF)
- 5 output heads (one per tradeable timeframe)
- Each head predicts: direction (3-class) + magnitude + confidence

Requirements:
    pip install mamba-ssm>=2.0.0 causal-conv1d>=1.2.0
"""

import torch
import torch.nn as nn
from typing import Dict, Optional

# Check if Mamba2 is available
try:
    from mamba_ssm import Mamba2
    MAMBA2_AVAILABLE = True
except ImportError:
    MAMBA2_AVAILABLE = False
    Mamba2 = None


class FinancialMamba2(nn.Module):
    """
    Production Mamba2 for multi-timeframe trading.

    - 133 input features (MTF)
    - 5 output heads (one per tradeable timeframe)
    - Each head predicts: direction (3-class) + magnitude + confidence
    """

    def __init__(
        self,
        input_size: int = 133,
        d_model: int = 256,
        n_layers: int = 8,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
        num_timeframes: int = 5,  # M5, M15, H1, H4, D1
    ):
        super().__init__()

        self.input_size = input_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.num_timeframes = num_timeframes

        # Input projection
        self.input_proj = nn.Linear(input_size, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.input_dropout = nn.Dropout(dropout)

        # Mamba2 backbone
        if MAMBA2_AVAILABLE:
            self.layers = nn.ModuleList([
                Mamba2(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
                for _ in range(n_layers)
            ])
        else:
            # Fallback to simple LSTM if Mamba2 not available
            self.layers = nn.ModuleList([
                nn.LSTM(d_model, d_model, batch_first=True)
                for _ in range(n_layers)
            ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])

        # Shared representation
        self.shared_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Per-timeframe heads
        self.tf_names = ['M5', 'M15', 'H1', 'H4', 'D1']

        self.direction_heads = nn.ModuleDict({
            tf: nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, 3),  # sell/hold/buy
            )
            for tf in self.tf_names
        })

        self.magnitude_heads = nn.ModuleDict({
            tf: nn.Sequential(
                nn.Linear(d_model, d_model // 4),
                nn.GELU(),
                nn.Linear(d_model // 4, 1),
                nn.Tanh(),
            )
            for tf in self.tf_names
        })

        self.confidence_heads = nn.ModuleDict({
            tf: nn.Sequential(
                nn.Linear(d_model, 1),
                nn.Sigmoid(),
            )
            for tf in self.tf_names
        })

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, timeframe: str = None):
        """
        Args:
            x: (batch, seq_len, 133)
            timeframe: If specified, only return prediction for that TF.
                       If None, return predictions for all TFs.
        """
        # Encode
        x = self.input_proj(x)
        x = self.input_norm(x)
        x = self.input_dropout(x)

        for layer, norm in zip(self.layers, self.norms):
            if MAMBA2_AVAILABLE:
                x = norm(layer(x) + x)
            else:
                # LSTM fallback
                out, _ = layer(x)
                x = norm(out + x)

        # Use last timestep
        x = x[:, -1, :]
        x = self.shared_proj(x)

        # Predictions
        if timeframe:
            return {
                'direction': self.direction_heads[timeframe](x),
                'magnitude': self.magnitude_heads[timeframe](x) * 5,  # Scale to ±5%
                'confidence': self.confidence_heads[timeframe](x),
            }
        else:
            return {
                tf: {
                    'direction': self.direction_heads[tf](x),
                    'magnitude': self.magnitude_heads[tf](x) * 5,
                    'confidence': self.confidence_heads[tf](x),
                }
                for tf in self.tf_names
            }

    def predict(self, x, timeframe: str = 'H1'):
        """Get prediction for specific timeframe."""
        self.eval()
        with torch.no_grad():
            out = self.forward(x, timeframe=timeframe)
            probs = torch.softmax(out['direction'], dim=-1)
            direction = torch.argmax(probs, dim=-1) - 1  # 0,1,2 -> -1,0,1
            return {
                'direction': direction,
                'probs': probs,
                'magnitude': out['magnitude'].squeeze(-1),
                'confidence': out['confidence'].squeeze(-1),
            }

    def save(self, path):
        torch.save({
            'state_dict': self.state_dict(),
            'config': {
                'input_size': self.input_size,
                'd_model': self.d_model,
                'n_layers': self.n_layers,
                'num_timeframes': self.num_timeframes,
                # Store all hyperparameters for complete reconstruction
                'd_state': 64,   # Default, should match __init__
                'd_conv': 4,     # Default, should match __init__
                'expand': 2,     # Default, should match __init__
                'dropout': 0.1,  # Default, should match __init__
            }
        }, path)

    @classmethod
    def load(cls, path, device='cpu'):
        ckpt = torch.load(path, map_location=device)
        # Handle both old (minimal) and new (complete) config formats
        config = ckpt['config']
        model = cls(
            input_size=config.get('input_size', 133),
            d_model=config.get('d_model', 256),
            n_layers=config.get('n_layers', 8),
            d_state=config.get('d_state', 64),
            d_conv=config.get('d_conv', 4),
            expand=config.get('expand', 2),
            dropout=config.get('dropout', 0.1),
            num_timeframes=config.get('num_timeframes', 5),
        )
        model.load_state_dict(ckpt['state_dict'])
        return model.to(device)
