"""
Self-Supervised Pre-training Models.

Provides masked autoencoder for learning robust market representations
without labeled data, enabling transfer learning to downstream tasks.
"""

import logging

logger = logging.getLogger(__name__)

# Check for PyTorch availability
try:
    from .masked_autoencoder import (
        MaskedAutoencoder,
        PretrainedEncoderAdapter,
        pretrain_mae,
        TORCH_AVAILABLE,
    )
    _MAE_AVAILABLE = TORCH_AVAILABLE
except (ImportError, NameError) as e:
    logger.debug(f"Masked Autoencoder not available: {e}")
    MaskedAutoencoder = None
    PretrainedEncoderAdapter = None
    pretrain_mae = None
    _MAE_AVAILABLE = False


def is_mae_available() -> bool:
    """Check if Masked Autoencoder is available."""
    return _MAE_AVAILABLE


__all__ = [
    'MaskedAutoencoder',
    'PretrainedEncoderAdapter',
    'pretrain_mae',
    'is_mae_available',
]
