"""
Regime Models - Market state detection models.
"""

import logging

logger = logging.getLogger(__name__)

from .hmm import HMMRegimeModel, MarketRegime, RegimeAwareStrategy
from .volatility_regime import GARCHModel, VolatilityRegimeFilter

# HireVAE requires PyTorch (cutting-edge replacement for HMM)
try:
    from .hirevae import HireVAE, HireVAEAdapter, TORCH_AVAILABLE
    _HIREVAE_AVAILABLE = TORCH_AVAILABLE
except (ImportError, NameError) as e:
    logger.debug(f"HireVAE not available: {e}")
    HireVAE = None
    HireVAEAdapter = None
    _HIREVAE_AVAILABLE = False


def is_hirevae_available() -> bool:
    """Check if HireVAE is available."""
    return _HIREVAE_AVAILABLE


__all__ = [
    'HMMRegimeModel',
    'MarketRegime',
    'RegimeAwareStrategy',
    'GARCHModel',
    'VolatilityRegimeFilter',
    'HireVAE',
    'HireVAEAdapter',
    'is_hirevae_available',
]
