"""
Models Module - Prediction models for the trading system.

Some models require optional dependencies (tensorflow, arch, etc.)
"""

import logging

logger = logging.getLogger(__name__)

# Core models (always available)
from .base import BaseModel, ModelPrediction
from .ensemble import EnsembleMetaLearner, EnsemblePrediction

# Attention-based Meta-Learner (requires PyTorch)
try:
    from .ensemble_attention import (
        AttentionMetaLearner,
        MetaLearnerAdapter,
        ModelAttention,
        TORCH_AVAILABLE as ATTENTION_TORCH_AVAILABLE,
    )
    _ATTENTION_META_AVAILABLE = ATTENTION_TORCH_AVAILABLE
except (ImportError, NameError) as e:
    logger.debug(f"Attention Meta-Learner not available: {e}")
    AttentionMetaLearner = None
    MetaLearnerAdapter = None
    ModelAttention = None
    _ATTENTION_META_AVAILABLE = False


def is_attention_meta_available() -> bool:
    """Check if Attention Meta-Learner is available."""
    return _ATTENTION_META_AVAILABLE


from .statistical_models import MeanReversionModel, RegimeDetector, LeadLagDetector

# Temporal models (require tensorflow - may be None)
from .temporal import (
    LSTMAttentionModel,
    TemporalTransformer,
    TCNModel,
    NBEATSModel,
    create_sequences,
)

# Reinforcement learning models (require optional deps)
try:
    from .reinforcement import (
        PPOAgent,
        A2CAgent,
        TradingEnvironment,
        TradingConfig,
        MultiAssetEnvironment,
    )
except (ImportError, NameError) as e:
    logger.debug(f"Reinforcement learning models not available: {e}")
    PPOAgent = None
    A2CAgent = None
    TradingEnvironment = None
    TradingConfig = None
    MultiAssetEnvironment = None

# Regime models (may require arch package)
try:
    from .regime import (
        HMMRegimeModel,
        MarketRegime,
        RegimeAwareStrategy,
        GARCHModel,
        VolatilityRegimeFilter,
    )
except (ImportError, NameError) as e:
    logger.debug(f"Regime models not fully available: {e}")
    HMMRegimeModel = None
    MarketRegime = None
    RegimeAwareStrategy = None
    GARCHModel = None
    VolatilityRegimeFilter = None

# Alternative data models
try:
    from .alternative import (
        FundingRateModel,
        FundingArbitrageStrategy,
        SentimentModel,
        SentimentAnalyzer,
    )
except (ImportError, NameError) as e:
    logger.debug(f"Alternative data models not available: {e}")
    FundingRateModel = None
    FundingArbitrageStrategy = None
    SentimentModel = None
    SentimentAnalyzer = None

# Self-supervised pre-training (requires PyTorch)
try:
    from .pretraining import (
        MaskedAutoencoder,
        PretrainedEncoderAdapter,
        pretrain_mae,
        is_mae_available,
    )
    _MAE_AVAILABLE = is_mae_available()
except (ImportError, NameError) as e:
    logger.debug(f"Pre-training models not available: {e}")
    MaskedAutoencoder = None
    PretrainedEncoderAdapter = None
    pretrain_mae = None
    _MAE_AVAILABLE = False


def is_pretrain_available() -> bool:
    """Check if self-supervised pre-training is available."""
    return _MAE_AVAILABLE


__all__ = [
    'BaseModel',
    'ModelPrediction',
    'EnsembleMetaLearner',
    'EnsemblePrediction',
    # Attention-based Meta-Learner
    'AttentionMetaLearner',
    'MetaLearnerAdapter',
    'ModelAttention',
    'is_attention_meta_available',
    # Statistical models
    'MeanReversionModel',
    'RegimeDetector',
    'LeadLagDetector',
    # Temporal models
    'LSTMAttentionModel',
    'TemporalTransformer',
    'TCNModel',
    'NBEATSModel',
    'create_sequences',
    # Reinforcement learning
    'PPOAgent',
    'A2CAgent',
    'TradingEnvironment',
    'TradingConfig',
    'MultiAssetEnvironment',
    # Regime models
    'HMMRegimeModel',
    'MarketRegime',
    'RegimeAwareStrategy',
    'GARCHModel',
    'VolatilityRegimeFilter',
    # Alternative data models
    'FundingRateModel',
    'FundingArbitrageStrategy',
    'SentimentModel',
    'SentimentAnalyzer',
    # Self-supervised pre-training
    'MaskedAutoencoder',
    'PretrainedEncoderAdapter',
    'pretrain_mae',
    'is_mae_available',
    'is_pretrain_available',
]
