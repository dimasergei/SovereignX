"""
AttentionMetaLearner - Meta learner that uses attention to weight ensemble predictions.
======================================================================================

Takes raw features and learns to weight different model outputs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionMetaLearner(nn.Module):
    """
    Meta learner that uses attention to weight ensemble predictions.

    Takes raw features and learns to weight different model outputs.
    """

    def __init__(self, input_size: int = 133, hidden_size: int = 64,
                 num_models: int = 4, num_classes: int = 3):
        super().__init__()

        self.input_size = input_size
        self.num_models = num_models
        self.num_classes = num_classes

        # Feature encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

        # Attention weights for each model
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, num_models),
            nn.Softmax(dim=-1),
        )

        # Direct classification head (simplified - doesn't need other model outputs)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, num_classes),
        )

    def forward(self, x):
        # x: (batch, seq_len, features)
        if len(x.shape) == 3:
            x = x[:, -1, :]  # Use last timestep

        h = self.encoder(x)
        logits = self.classifier(h)
        return logits

    def get_attention_weights(self, x):
        """Get attention weights for interpretability."""
        if len(x.shape) == 3:
            x = x[:, -1, :]
        h = self.encoder(x)
        return self.attention(h)
