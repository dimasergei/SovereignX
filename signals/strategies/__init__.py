"""
Trading Strategies - Per-asset-class strategy implementations.

All strategies generate LIMIT orders only (no market orders).

Strategies:
- ForexStrategy: Session breakouts + mean reversion
- CryptoStrategy: 24/7 momentum pullbacks + range trading
- StockStrategy: Gap trading + momentum continuation
- IndexStrategy: Gap fade + trend following
- CommodityStrategy: Pure EMA trend following (oil, metals)
"""

from .base_strategy import BaseStrategy, LimitOrderSignal
from .forex_strategy import ForexStrategy
from .crypto_strategy import CryptoStrategy
from .stock_strategy import StockStrategy
from .index_strategy import IndexStrategy
from .commodity_strategy import CommodityStrategy

__all__ = [
    'BaseStrategy',
    'LimitOrderSignal',
    'ForexStrategy',
    'CryptoStrategy',
    'StockStrategy',
    'IndexStrategy',
    'CommodityStrategy',
]
