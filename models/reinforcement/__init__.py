"""
Reinforcement Learning Models - RL agents for trading.
"""

import logging

logger = logging.getLogger(__name__)

from .ppo_trader import PPOAgent
from .actor_critic import A2CAgent
from .trading_env import TradingEnvironment, TradingConfig, MultiAssetEnvironment

# Decision Transformer requires PyTorch (offline RL)
try:
    from .decision_transformer import DecisionTransformer, DTAdapter, TORCH_AVAILABLE
    _DT_AVAILABLE = TORCH_AVAILABLE
except (ImportError, NameError) as e:
    logger.debug(f"DecisionTransformer not available: {e}")
    DecisionTransformer = None
    DTAdapter = None
    _DT_AVAILABLE = False


def is_dt_available() -> bool:
    """Check if Decision Transformer is available."""
    return _DT_AVAILABLE


__all__ = [
    'PPOAgent',
    'A2CAgent',
    'TradingEnvironment',
    'TradingConfig',
    'MultiAssetEnvironment',
    'DecisionTransformer',
    'DTAdapter',
    'is_dt_available',
]
