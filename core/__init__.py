"""
Core Module - Foundation components for the prop trading system.
"""

from .exceptions import (
    PropBotException,
    ConnectionError,
    ReconnectionFailed,
    RiskViolation,
    InsufficientDataError,
    NotCalibratedError,
    OrderRejected,
    InvalidSymbol,
    AccountLocked,
    ConfigurationError,
    ModelNotTrainedError,
    DataQualityError,
)

from .mt5_connector import (
    MT5Connector,
    MT5Credentials,
    ConnectionState,
)

from .risk_engine import (
    RiskManager,
    FirmRules,
    AccountRiskState,
    FirmType,
    ViolationType,
    create_gft_rules,
    create_the5ers_rules,
)

from .online_learning_safeguards import (
    OnlineLearningGuard,
    OnlineLearningState,
    MambaContextBuffer,
    OnlineUpdateTracker,
)

from .market_simulation import (
    MarketSimulator,
    FillResult,
    SpreadConfig,
    SlippageModel,
    TradingSession,
    MarketCondition,
    get_default_simulator,
    set_default_simulator,
)


__all__ = [
    # Exceptions
    'PropBotException',
    'ConnectionError',
    'ReconnectionFailed',
    'RiskViolation',
    'InsufficientDataError',
    'NotCalibratedError',
    'OrderRejected',
    'InvalidSymbol',
    'AccountLocked',
    'ConfigurationError',
    'ModelNotTrainedError',
    'DataQualityError',
    
    # MT5
    'MT5Connector',
    'MT5Credentials',
    'ConnectionState',
    
    # Risk
    'RiskManager',
    'FirmRules',
    'AccountRiskState',
    'FirmType',
    'ViolationType',
    'create_gft_rules',
    'create_the5ers_rules',

    # Online Learning
    'OnlineLearningGuard',
    'OnlineLearningState',
    'MambaContextBuffer',
    'OnlineUpdateTracker',

    # Market Simulation
    'MarketSimulator',
    'FillResult',
    'SpreadConfig',
    'SlippageModel',
    'TradingSession',
    'MarketCondition',
    'get_default_simulator',
    'set_default_simulator',
]
