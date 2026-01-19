#!/usr/bin/env python3
"""
Sovereign V5 LIVE Trading Runner - GFT Account

⚠️  LIVE TRADING - REAL MONEY AT RISK ⚠️

Configuration:
- Account: GFT_2 ($10,000)
- Strategy: Mean Reversion ONLY
- Symbols: EURUSD, GBPUSD, AUDUSD, USDCAD (4 pairs, backtest-optimized)
- Sessions: Asian (11 PM - 4 AM) + London (4 AM - 8 AM) EST
- Filters: XGBoost (78.4% CV), Spread (30%), Session

Risk Management:
- 0.5% risk per trade
- 1:1 R:R (1 ATR SL/TP, 10 pip floor)
- Daily DD limit: 3% (no buffer)
- Total DD limit: 6% (no buffer)
- Per-trade floating: 1.5% guardian (2% hard breach)

Usage:
    python scripts/start_live_trading.py

Press Ctrl+C to stop and get final report.
"""

import json
import logging
import os
import signal
import sys
import time
import requests
import pandas as pd
from dataclasses import asdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Fix Windows console Unicode encoding for emoji support
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

from core.paper_executor import PaperExecutor, AccountState
from core.live_executor import LiveExecutor
from data.paper_fetcher import PaperDataFetcher
from signals.generator import SignalGenerator, TradingSignal
from core.news_calendar import get_news_calendar
from core.position_sizer import PositionSizer

# ============================================================================
# ADVANCED FEATURE IMPORTS - Previously implemented but not wired
# ============================================================================

# Signal Filters (Kelly, disagreement sizing, spread filter, time filter, volatility)
try:
    from signals.signal_filters import (
        SignalFilterPipeline,
        DisagreementSizer,
        SpreadFilter,
        TimeOfDayFilter,
        KellyCriterionSizer,
        VolatilityScaledStops,
        MarketData
    )
    SIGNAL_FILTERS_AVAILABLE = True
except ImportError as e:
    SIGNAL_FILTERS_AVAILABLE = False
    logging.warning(f"Signal filters not available: {e}")

# Correlation Manager (portfolio correlation, VaR, concentration risk)
try:
    from core.risk.correlation_manager import CorrelationManager, Position as CorrelationPosition
    CORRELATION_MANAGER_AVAILABLE = True
except ImportError as e:
    CORRELATION_MANAGER_AVAILABLE = False
    logging.warning(f"Correlation manager not available: {e}")

# Risk Engine (full prop firm compliance)
try:
    from core.risk_engine import RiskManager, FirmType, FirmRules
    RISK_ENGINE_AVAILABLE = True
except ImportError as e:
    RISK_ENGINE_AVAILABLE = False
    logging.warning(f"Risk engine not available: {e}")

# Continuous Learning + Experience Buffer
try:
    from core.continuous_learner import ContinuousLearner
    from core.experience_buffer import ExperienceBuffer
    CONTINUOUS_LEARNING_AVAILABLE = True
except ImportError as e:
    CONTINUOUS_LEARNING_AVAILABLE = False
    logging.warning(f"Continuous learning not available: {e}")

# Model Calibrator (tracks ML model performance, calibrates confidence)
try:
    from core.model_calibrator import ModelCalibrator
    MODEL_CALIBRATOR_AVAILABLE = True
except ImportError as e:
    MODEL_CALIBRATOR_AVAILABLE = False
    logging.warning(f"Model calibrator not available: {e}")

# Order Flow Analyzer (microstructure signals)
try:
    from signals.microstructure.order_flow import OrderFlowAnalyzer, LiquidityState
    ORDER_FLOW_AVAILABLE = True
except ImportError as e:
    ORDER_FLOW_AVAILABLE = False
    logging.warning(f"Order flow analyzer not available: {e}")

# Cross-Asset Correlations
try:
    from data.cross_asset import CrossAssetFeatureEngineer
    CROSS_ASSET_AVAILABLE = True
except ImportError as e:
    CROSS_ASSET_AVAILABLE = False
    logging.warning(f"Cross-asset features not available: {e}")

# Forex Alternative Data (COT, carry trades, sentiment)
try:
    from data.external.forex_alternative import ForexAlternativeData
    FOREX_ALT_AVAILABLE = True
except ImportError as e:
    FOREX_ALT_AVAILABLE = False
    logging.warning(f"Forex alternative data not available: {e}")

# Signal Logger for XGBoost Training Data Collection
try:
    from signals.signal_logger import get_signal_logger, SignalLogger
    SIGNAL_LOGGER_AVAILABLE = True
except ImportError as e:
    SIGNAL_LOGGER_AVAILABLE = False
    logging.warning(f"Signal logger not available: {e}")

# XGBoost Signal Filter (trained on backtest data)
try:
    from signals.xgboost_filter import get_xgboost_filter, XGBoostFilter
    XGBOOST_FILTER_AVAILABLE = True
except ImportError as e:
    XGBOOST_FILTER_AVAILABLE = False
    logging.warning(f"XGBoost filter not available: {e}")

# Market Calibrator (lossless parameter derivation)
try:
    from core.lossless.calibrator import MarketCalibrator
    CALIBRATOR_AVAILABLE = True
except ImportError as e:
    CALIBRATOR_AVAILABLE = False
    logging.warning(f"Market calibrator not available: {e}")

# Regime Detection (HMM + volatility regimes)
try:
    from models.regime.volatility_regime import VolatilityRegimeFilter
    REGIME_DETECTOR_AVAILABLE = True
except ImportError as e:
    REGIME_DETECTOR_AVAILABLE = False
    logging.warning(f"Regime detector not available: {e}")

# Crypto module imports
try:
    from crypto import CryptoStrategyEngine, CryptoRegimeDetector
    CRYPTO_AVAILABLE = True
except ImportError:
    CRYPTO_AVAILABLE = False

# MT5 imports (optional - for real data)
try:
    from core.mt5_connector import MT5Connector, MT5Credentials
    from data.mt5_fetcher import MT5DataFetcher
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False

# Account config imports
from config import gft_account_1, gft_account_2, gft_account_3, the5ers_account
from config import demo_account  # Forex.com Canada demo for paper trading


# ============================================================================
# CONFIGURATION
# ============================================================================

# Telegram Configuration
TELEGRAM_BOT_TOKEN = "8263208731:AAGR7fGUWXZhzRv_p8SQE7X7K8eqowp6Sjg"
TELEGRAM_CHAT_IDS = [7898079111]

# MT5 Configuration - GFT LIVE ACCOUNT
# LIVE TRADING ENABLED - Real money at risk
USE_MT5_DATA = True
MT5_LOGIN = gft_account_2.MT5_LOGIN
MT5_PASSWORD = gft_account_2.MT5_PASSWORD
MT5_SERVER = gft_account_2.MT5_SERVER
MT5_PATH = gft_account_2.MT5_PATH

# Account configurations - LIVE TRADING ON GFT_2
# Mean reversion only, 4 symbols, Asian+London sessions, XGBoost filter
ACCOUNTS = [
    {
        "name": "GFT_2",
        "initial_balance": 10000.0,  # USD
        "account_type": "GFT",
        "config": gft_account_2,
    },
]

# =============================================================================
# TRADING SYMBOLS - GFT uses ".x" suffix (e.g., EURUSD.x)
# =============================================================================

# METALS
METALS_SYMBOLS = ["XAUUSD.x", "XAGUSD.x"]

# FOREX ONLY - GFT MT5 uses ".x" suffix
# BACKTEST OPTIMIZED: Only pairs with >50% win rate in backtest
# Removed: USDJPY (45%), NZDUSD (42.9%), USDCHF (42.9%), EURJPY (41.9%), GBPJPY
FOREX_SYMBOLS = [
    "EURUSD.x",   # 52.4% WR - Most liquid, tightest spreads
    "GBPUSD.x",   # 52.4% WR - Good volatility
    "AUDUSD.x",   # 70.8% WR - Best performer
    "USDCAD.x",   # 69.2% WR - Second best performer
    # DISABLED based on backtest (<46% WR):
    # "USDJPY.x",   # 45.0% WR
    # "GBPJPY.x",   # Not tested, high volatility risk
    # "NZDUSD.x",   # 42.9% WR
    # "USDCHF.x",   # 42.9% WR
    # "EURJPY.x",   # 41.9% WR
    # "EURGBP.x",   # Previously disabled - 30% WR
]

# INDICES
INDICES_SYMBOLS = [
    "NAS100.x",   # Tech index (NASDAQ)
    "SPX500.x",   # S&P 500
    "US30.x",     # Dow Jones
    "UK100.x",    # FTSE 100
]

# COMMODITIES
COMMODITIES_SYMBOLS = [
    "WTI.x",      # Crude oil - very volatile
]

# US STOCKS (CFD)
STOCKS_SYMBOLS = [
    "AAPL.x",     # Apple
    "NVDA.x",     # NVIDIA
    "TSLA.x",     # Tesla
    "MSFT.x",     # Microsoft
    "AMZN.x",     # Amazon
    "META.x",     # Meta
    "JPM.x",      # JPMorgan
]

# CRYPTO - Disabled for Forex.com demo (crypto only available on GFT/The5ers)
CRYPTO_SYMBOLS = ["BTCUSD", "ETHUSD", "LTCUSD", "SOLUSD", "BCHUSD", "BNBUSD"]
CRYPTO_SYMBOLS_PAPER = ["BTCUSD.x", "ETHUSD.x", "LTCUSD.x", "SOLUSD.x", "BCHUSD.x", "BNBUSD.x"]  # For paper trading (GFT MT5)
CRYPTO_ENABLED = False  # Forex.com demo doesn't have crypto

# FOREX ONLY - matches live trading exactly (no metals, indices, stocks)
SYMBOLS = FOREX_SYMBOLS

# ============================================================================
# THE5ERS SYMBOL MAPPING
# ============================================================================
# GFT MT5 uses .x suffix, THE5ERS MT5 uses different naming conventions
# Special mappings for symbols that differ beyond just removing .x suffix
THE5ERS_SYMBOL_MAP = {
    # Oil symbols have completely different names on THE5ERS
    "WTI.x": "XTIUSD",      # WTI Crude Oil → XTIUSD
    "BRENT.x": "XBRUSD",    # Brent Crude Oil → XBRUSD
    # Add any other special mappings here as needed
}

def get_the5ers_symbol(gft_symbol: str) -> str:
    """Convert GFT symbol to THE5ERS symbol format."""
    if gft_symbol in THE5ERS_SYMBOL_MAP:
        return THE5ERS_SYMBOL_MAP[gft_symbol]
    # Default: just remove .x suffix
    return gft_symbol.replace(".x", "")

# Combined symbols for The5ers (with proper mapping)
THE5ERS_SYMBOLS = [get_the5ers_symbol(s) for s in SYMBOLS] + CRYPTO_SYMBOLS

# =============================================================================
# MARKET HOURS (all times in EST/EDT)
# =============================================================================
# Market hours by asset class
# Note: MT5 may have slightly different hours based on broker

MARKET_HOURS = {
    # Forex: 24/5 (Sunday 5pm EST - Friday 5pm EST)
    "forex": {
        "open_days": [0, 1, 2, 3, 4, 6],  # Mon-Fri + Sunday evening
        "sunday_open": 17,  # 5pm EST
        "friday_close": 17,  # 5pm EST
        "24h": True,
    },
    # US Stocks: 9:30am-4pm EST Mon-Fri (no extended hours for CFD)
    "stocks": {
        "open_days": [0, 1, 2, 3, 4],  # Mon-Fri
        "open_hour": 9,
        "open_minute": 30,
        "close_hour": 16,
        "close_minute": 0,
    },
    # US Indices: ~23 hrs/day with 1hr break (varies by broker)
    "indices": {
        "open_days": [0, 1, 2, 3, 4, 6],  # Mon-Fri + Sunday evening
        "sunday_open": 18,  # 6pm EST Sunday
        "friday_close": 17,  # 5pm EST Friday
        "break_start": 17,  # 5pm EST daily
        "break_end": 18,    # 6pm EST daily
        "24h": True,
    },
    # UK100: London hours 3am-11:30am EST + US overlap
    "uk100": {
        "open_days": [0, 1, 2, 3, 4],  # Mon-Fri
        "open_hour": 3,
        "open_minute": 0,
        "close_hour": 16,
        "close_minute": 0,
    },
    # Oil: Specific session hours
    "oil": {
        "open_days": [0, 1, 2, 3, 4],  # Mon-Fri
        "sunday_open": 18,  # 6pm EST Sunday
        "friday_close": 17,  # 5pm EST Friday
        "24h": True,
    },
    # Metals: 23 hrs/day
    "metals": {
        "open_days": [0, 1, 2, 3, 4],  # Mon-Fri
        "sunday_open": 18,  # 6pm EST Sunday
        "friday_close": 17,  # 5pm EST Friday
        "24h": True,
    },
    # Crypto: 24/7
    "crypto": {
        "open_days": [0, 1, 2, 3, 4, 5, 6],  # Every day
        "24h": True,
        "always_open": True,
    },
}


def get_market_type(symbol: str) -> str:
    """Determine market type from symbol."""
    # Strip broker suffixes (.x for GFT, . for Forex.com)
    symbol_upper = symbol.upper().replace('.X', '').rstrip('.')

    # Crypto (BTC, ETH, LTC, SOL, BCH, BNB, XRP, DOGE, ADA, DOT, AVAX, LINK, MATIC)
    crypto_patterns = ['BTC', 'ETH', 'LTC', 'SOL', 'BCH', 'BNB', 'XRP', 'DOGE', 'ADA', 'DOT', 'AVAX', 'LINK', 'MATIC']
    if any(c in symbol_upper for c in crypto_patterns):
        return "crypto"

    # Stocks
    stock_symbols = ['AAPL', 'NVDA', 'TSLA', 'JPM', 'MSFT', 'AMZN', 'META']
    if any(stock in symbol_upper for stock in stock_symbols):
        return "stocks"

    # UK100
    if 'UK100' in symbol_upper:
        return "uk100"

    # Indices
    if any(idx in symbol_upper for idx in ['NAS', 'SPX', 'US500', 'US30', 'DOW']):
        return "indices"

    # Oil (includes XTIUSD/XBRUSD for THE5ERS)
    if any(oil in symbol_upper for oil in ['USOIL', 'WTI', 'BRENT', 'OIL', 'XTI', 'XBR']):
        return "oil"

    # Metals
    if 'XAU' in symbol_upper or 'XAG' in symbol_upper:
        return "metals"

    # Default to forex
    return "forex"


def is_market_open(symbol: str, current_time: datetime = None) -> Tuple[bool, str]:
    """
    Check if market is open for trading.

    Args:
        symbol: Trading symbol
        current_time: Time to check (defaults to now EST)

    Returns:
        Tuple of (is_open: bool, reason: str)
    """
    try:
        import pytz
        est = pytz.timezone('US/Eastern')
        if current_time is None:
            current_time = datetime.now(est)
        elif current_time.tzinfo is None:
            current_time = est.localize(current_time)
        else:
            current_time = current_time.astimezone(est)
    except ImportError:
        # No pytz - use basic UTC offset for EST (UTC-5, ignoring DST)
        # WARNING: This won't handle DST correctly
        logging.warning("pytz not installed - market hours check may be inaccurate. Install with: pip install pytz")
        import time
        # Get current UTC time and subtract 5 hours for EST (approximate)
        utc_now = datetime.utcnow()
        # Simple EST approximation (doesn't handle DST)
        current_time = utc_now.replace(hour=(utc_now.hour - 5) % 24)
        if utc_now.hour < 5:
            # Adjust day if we crossed midnight
            current_time = current_time.replace(day=utc_now.day - 1 if utc_now.day > 1 else utc_now.day)

    market_type = get_market_type(symbol)
    hours = MARKET_HOURS.get(market_type, MARKET_HOURS["forex"])

    # Crypto is always open
    if hours.get("always_open"):
        return True, "24/7 market"

    weekday = current_time.weekday()  # 0=Monday, 6=Sunday
    hour = current_time.hour
    minute = current_time.minute

    # Check if trading day
    if weekday not in hours.get("open_days", [0, 1, 2, 3, 4]):
        return False, f"Market closed (weekend)"

    # For 24h markets, check Sunday open and Friday close
    if hours.get("24h"):
        # Sunday: check if after open time
        if weekday == 6:  # Sunday
            sunday_open = hours.get("sunday_open", 17)
            if hour < sunday_open:
                return False, f"Market opens Sunday {sunday_open}:00 EST"
            return True, "Market open"

        # Friday: check if before close time
        if weekday == 4:  # Friday
            friday_close = hours.get("friday_close", 17)
            if hour >= friday_close:
                return False, f"Market closed for weekend"

        return True, "Market open"

    # For regular hours markets (stocks)
    open_hour = hours.get("open_hour", 9)
    open_minute = hours.get("open_minute", 30)
    close_hour = hours.get("close_hour", 16)
    close_minute = hours.get("close_minute", 0)

    current_minutes = hour * 60 + minute
    open_minutes = open_hour * 60 + open_minute
    close_minutes = close_hour * 60 + close_minute

    if current_minutes < open_minutes:
        return False, f"Market opens {open_hour}:{open_minute:02d} EST"
    if current_minutes >= close_minutes:
        return False, f"Market closed after {close_hour}:{close_minute:02d} EST"

    return True, "Market open"


# ============================================================================
# SESSION FILTER - BACKTEST OPTIMIZED (EST timezone)
# ============================================================================
def is_good_trading_session() -> Tuple[bool, str]:
    """
    Check if current time is in a good trading session.

    IMPORTANT: All times are in EST (US Eastern).
    BACKTEST OPTIMIZED based on mean reversion win rates.

    ALLOWED sessions (EST):
    - Asian Session: 11:00 PM - 4:00 AM (63.9% WR - BEST)
    - London Session: 4:00 AM - 8:00 AM (55.4% WR - Good)

    BLOCKED sessions (EST):
    - NY Morning: 8:00 AM - 12:00 PM (32.6% WR - LOSING EDGE)
    - Dead Zone: 12:00 PM - 11:00 PM (Low liquidity, spreads)

    Returns:
        (is_good, reason): Tuple of boolean and description
    """
    try:
        import pytz
        est = pytz.timezone('US/Eastern')
        hour = datetime.now(est).hour
    except ImportError:
        # Fallback: approximate EST as UTC-5
        utc_hour = datetime.utcnow().hour
        hour = (utc_hour - 5) % 24

    # ALLOWED: Asian Session (11 PM - 4 AM) - 63.9% WR
    if 23 <= hour or hour < 4:
        return True, "Asian Session (63.9% WR) - BEST session"

    # ALLOWED: London Session (4 AM - 8 AM) - 55.4% WR
    elif 4 <= hour < 8:
        return True, "London Session (55.4% WR) - Good"

    # BLOCKED: NY Morning (8 AM - 12 PM) - 32.6% WR - LOSING EDGE
    elif 8 <= hour < 12:
        return False, "NY Morning (8 AM - 12 PM) - 32.6% WR - BLOCKED"

    # BLOCKED: Dead Zone (12 PM - 11 PM)
    elif 12 <= hour < 23:
        return False, "Dead Zone (12 PM - 11 PM) - Low liquidity - BLOCKED"

    else:
        return False, "Unknown session"


# Trading parameters
TIMEFRAME = "M15"
CRYPTO_TIMEFRAME = "H1"  # Use 1H for crypto (less noise)
BARS_TO_FETCH = 256  # Need 256+ bars for 5-level wavelet decomposition (69 features)
CRYPTO_BARS_TO_FETCH = 256  # Need 256+ bars for 5-level wavelet (same as forex)
SCAN_INTERVAL_SECONDS = 1  # Scan every 1 second for max responsiveness (logs only on signals/trades)
STATUS_LOG_INTERVAL_SECONDS = 300  # Log status every 5 minutes
TELEGRAM_STATUS_INTERVAL_SECONDS = 1800  # Telegram status every 30 minutes
STATE_SAVE_INTERVAL_SECONDS = 300  # Periodic state save every 5 minutes
DAILY_REPORT_HOUR = 17  # 5 PM for daily report

# Risk Management - 1:1 R:R with minimum pip floor
# SL = 1.0 ATR, TP = 1.0 ATR (both min 10 pips)
# 10-pip floor ensures spread < 30% of TP (e.g., 1.6 pip spread = 16%)
STOP_LOSS_ATR_MULT = 1.0      # 1.0 ATR for SL
TAKE_PROFIT_ATR_MULT = 1.0    # 1.0 ATR for TP
TRAILING_STOP_ATR = 0.5       # Trailing stop at 0.5 ATR once in profit
SIGNAL_COOLDOWN_SECONDS = 60  # 1 min cooldown - matches live
RACE_CONDITION_SECONDS = 120  # 2 min race prevention - matches live
# 1:1 R:R with 10-pip floor is sustainable at 55% win rate

# Time-based exit - DISABLED
TIME_EXIT_ENABLED = False

# Paths
LOGS_DIR = "logs"
STATE_DIR = "storage/state"


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_price_decimals(symbol: str) -> int:
    """Get appropriate decimal places for price display based on symbol type."""
    symbol_upper = symbol.upper().replace('.X', '')
    # Forex pairs need 4-5 decimals (JPY pairs use 2-3)
    if 'JPY' in symbol_upper:
        return 3
    elif any(fx in symbol_upper for fx in ['EUR', 'GBP', 'AUD', 'NZD', 'CAD', 'CHF']):
        return 5
    # Metals
    elif 'XAU' in symbol_upper:
        return 2
    elif 'XAG' in symbol_upper:
        return 3
    # Indices
    elif any(idx in symbol_upper for idx in ['NAS', 'SPX', 'US500', 'US30', 'UK100']):
        return 2
    # Crypto (BTC, ETH, LTC, SOL, BCH, BNB, XRP, DOGE, ADA, DOT, AVAX, LINK, MATIC)
    elif any(c in symbol_upper for c in ['BTC', 'ETH', 'LTC', 'SOL', 'BCH', 'BNB', 'XRP', 'DOGE', 'ADA', 'DOT', 'AVAX', 'LINK', 'MATIC']):
        return 2
    # Default
    return 2


# ============================================================================
# TELEGRAM NOTIFIER WITH COMMAND HANDLING
# ============================================================================

class TelegramNotifier:
    """Telegram notification sender with command handling."""

    def __init__(self, bot_token: str, chat_ids: List[int]):
        self.bot_token = bot_token
        self.chat_ids = chat_ids
        self.enabled = bool(bot_token and chat_ids)
        self.logger = logging.getLogger('Telegram')
        self.last_update_id = 0
        self.runner = None  # Will be set by PaperTradingRunner

        if not self.enabled:
            self.logger.warning("Telegram notifications disabled (no token/chat_ids)")

    def send(self, message: str, parse_mode: str = "HTML") -> bool:
        """Send message to all configured chat IDs."""
        if not self.enabled:
            return False

        success = True
        for chat_id in self.chat_ids:
            try:
                url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
                payload = {
                    "chat_id": chat_id,
                    "text": message,
                    "parse_mode": parse_mode,
                    "disable_web_page_preview": True,
                }
                response = requests.post(url, json=payload, timeout=10)

                if response.status_code != 200:
                    self.logger.warning(f"Telegram send failed: {response.text}")
                    success = False

            except Exception as e:
                self.logger.warning(f"Telegram error: {e}")
                success = False

        return success

    def send_startup(self, accounts: List[Dict], symbols: List[str]):
        """Send startup notification."""
        total_balance = sum(a['initial_balance'] for a in accounts)

        msg = (
            "🚀 <b>SOVEREIGN V5 - LIVE TRADING STARTED</b>\n\n"
            f"📊 <b>Accounts:</b>\n"
        )
        for acc in accounts:
            msg += f"  • {acc['name']}: ${acc['initial_balance']:,.0f} ({acc['account_type']})\n"

        msg += f"\n💰 <b>Total Capital:</b> ${total_balance:,.0f}\n"
        msg += f"📈 <b>Symbols:</b> {', '.join(symbols)}\n"
        msg += f"⏰ <b>Scan Interval:</b> {SCAN_INTERVAL_SECONDS}s\n"
        msg += f"\n✅ Ready to trade!"

        self.send(msg)

    def send_shutdown(self, summary: Dict):
        """Send shutdown notification with summary."""
        msg = (
            "🛑 <b>SOVEREIGN V5 - LIVE TRADING STOPPED</b>\n\n"
            f"⏱ <b>Runtime:</b> {summary.get('runtime', 'N/A')}\n"
            f"📊 <b>Signals:</b> {summary.get('total_signals', 0)}\n"
            f"📈 <b>Trades:</b> {summary.get('total_trades', 0)}\n\n"
        )

        for name, data in summary.get('accounts', {}).items():
            pnl = data.get('total_pnl', 0)
            pnl_emoji = "🟢" if pnl >= 0 else "🔴"
            msg += f"{pnl_emoji} <b>{name}:</b> ${pnl:+,.2f}\n"

        total_pnl = summary.get('total_pnl', 0)
        total_emoji = "🟢" if total_pnl >= 0 else "🔴"
        msg += f"\n{total_emoji} <b>Total P&L:</b> ${total_pnl:+,.2f}"

        self.send(msg)

    def _get_price_decimals(self, symbol: str) -> int:
        """Get appropriate decimal places for price display based on symbol type."""
        return get_price_decimals(symbol)

    def send_trade_opened(self, account: str, symbol: str, direction: str,
                          size: float, price: float, sl: float, tp: float,
                          risk_amount: float = 0, risk_pct: float = 0):
        """Send trade opened notification."""
        emoji = "📈" if direction.upper() in ("LONG", "BUY") else "📉"
        decimals = self._get_price_decimals(symbol)
        msg = (
            f"{emoji} <b>TRADE OPENED</b>\n\n"
            f"📊 <b>Account:</b> {account}\n"
            f"💱 <b>Symbol:</b> {symbol}\n"
            f"↗️ <b>Direction:</b> {direction.upper()}\n"
            f"📏 <b>Risk:</b> ${risk_amount:.2f} ({risk_pct:.2f}%)\n"
            f"💵 <b>Entry:</b> {price:.{decimals}f}\n"
            f"🛑 <b>SL:</b> {sl:.{decimals}f}\n"
            f"🎯 <b>TP:</b> {tp:.{decimals}f}"
        )
        self.send(msg)

    def send_trade_closed(self, account: str, symbol: str, pnl: float, reason: str):
        """Send trade closed notification."""
        emoji = "✅" if pnl >= 0 else "❌"
        msg = (
            f"{emoji} <b>TRADE CLOSED</b>\n\n"
            f"📊 <b>Account:</b> {account}\n"
            f"💱 <b>Symbol:</b> {symbol}\n"
            f"💰 <b>P&L:</b> ${pnl:+,.2f}\n"
            f"📝 <b>Reason:</b> {reason}"
        )
        self.send(msg)

    def send_status(self, accounts: Dict[str, AccountState], runtime: str):
        """Send periodic status update."""
        total_equity = sum(s.equity for s in accounts.values())
        total_pnl = sum(s.realized_pnl + s.unrealized_pnl for s in accounts.values())
        total_positions = sum(s.open_positions for s in accounts.values())

        pnl_emoji = "🟢" if total_pnl >= 0 else "🔴"

        msg = (
            f"📊 <b>STATUS UPDATE</b>\n\n"
            f"⏱ <b>Runtime:</b> {runtime}\n"
            f"💰 <b>Total Equity:</b> ${total_equity:,.2f}\n"
            f"{pnl_emoji} <b>Total P&L:</b> ${total_pnl:+,.2f}\n"
            f"📈 <b>Open Positions:</b> {total_positions}\n\n"
        )

        for name, state in accounts.items():
            dd_warning = "⚠️" if state.current_dd_pct > 3 else ""
            msg += (
                f"<b>{name}:</b> ${state.equity:,.0f} | "
                f"DD: {state.current_dd_pct:.1f}% {dd_warning}\n"
            )

        self.send(msg)

    def send_compliance_warning(self, account: str, warning: str, dd_pct: float):
        """Send compliance warning."""
        msg = (
            f"⚠️ <b>COMPLIANCE WARNING</b>\n\n"
            f"📊 <b>Account:</b> {account}\n"
            f"⚠️ <b>Warning:</b> {warning}\n"
            f"📉 <b>Drawdown:</b> {dd_pct:.2f}%\n\n"
            f"🛑 Trading may be paused soon!"
        )
        self.send(msg)

    def check_commands(self):
        """Check for incoming Telegram commands and process them."""
        if not self.enabled or not self.runner:
            return

        try:
            url = f"https://api.telegram.org/bot{self.bot_token}/getUpdates"
            params = {"offset": self.last_update_id + 1, "timeout": 1}
            response = requests.get(url, params=params, timeout=5)

            if response.status_code != 200:
                self.logger.warning(f"Telegram getUpdates failed: HTTP {response.status_code}")
                return

            data = response.json()
            if not data.get("ok"):
                self.logger.warning(f"Telegram getUpdates not ok: {data}")
                return

            updates = data.get("result", [])
            if updates:
                self.logger.debug(f"Telegram: received {len(updates)} updates")

            for update in updates:
                self.last_update_id = update["update_id"]
                message = update.get("message", {})
                chat_id = message.get("chat", {}).get("id")
                text = message.get("text", "").strip()

                # Only respond to authorized chat IDs
                if chat_id not in self.chat_ids:
                    self.logger.warning(f"Telegram: unauthorized chat_id {chat_id} (authorized: {self.chat_ids})")
                    continue

                # Process commands
                if text.startswith("/"):
                    self.logger.info(f"Telegram command received: {text} from chat_id {chat_id}")
                    self._handle_command(text, chat_id)

        except Exception as e:
            self.logger.warning(f"Telegram polling error: {e}")

    def _handle_command(self, text: str, chat_id: int):
        """Handle a Telegram command."""
        command = text.split()[0].lower()

        if command == "/status":
            self._cmd_status(chat_id)
        elif command == "/positions":
            self._cmd_positions(chat_id)
        elif command == "/trades":
            self._cmd_trades(chat_id)
        elif command == "/calibration" or command == "/cal":
            self._cmd_calibration(chat_id)
        elif command == "/help":
            self._cmd_help(chat_id)
        elif command == "/ping":
            self._send_to(chat_id, "🏓 <b>Pong!</b> Bot is running.")

    def _send_to(self, chat_id: int, message: str):
        """Send message to specific chat ID."""
        try:
            url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
            payload = {
                "chat_id": chat_id,
                "text": message,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            }
            requests.post(url, json=payload, timeout=10)
        except Exception:
            pass

    def _cmd_help(self, chat_id: int):
        """Send help message."""
        msg = (
            "📖 <b>SOVEREIGN V5 COMMANDS</b>\n\n"
            "/status - Account summary & P&L\n"
            "/positions - Open positions\n"
            "/trades - Recent trade history\n"
            "/cal - ML model calibration stats\n"
            "/ping - Check if bot is running\n"
            "/help - Show this help"
        )
        self._send_to(chat_id, msg)

    def _cmd_status(self, chat_id: int):
        """Send status summary."""
        if not self.runner:
            self._send_to(chat_id, "❌ Runner not initialized")
            return

        runtime = str(datetime.now() - self.runner.start_time).split('.')[0]
        total_equity = 0
        total_pnl = 0
        total_positions = 0

        msg = f"📊 <b>ACCOUNT STATUS</b>\n\n"
        msg += f"⏱ <b>Runtime:</b> {runtime}\n\n"

        for name, executor in self.runner.executors.items():
            state = executor.get_account_state()
            pnl = state.realized_pnl + state.unrealized_pnl
            total_equity += state.equity
            total_pnl += pnl
            total_positions += state.open_positions

            emoji = "🟢" if pnl >= 0 else "🔴"
            dd_warn = " ⚠️" if state.current_dd_pct > 3 else ""

            msg += (
                f"{emoji} <b>{name}</b>\n"
                f"   Equity: ${state.equity:,.0f} | P&L: ${pnl:+,.0f}\n"
                f"   DD: {state.current_dd_pct:.1f}%{dd_warn} | Pos: {state.open_positions}\n\n"
            )

        total_emoji = "🟢" if total_pnl >= 0 else "🔴"
        msg += f"━━━━━━━━━━━━━━━━━━━━\n"
        msg += f"{total_emoji} <b>TOTAL:</b> ${total_equity:,.0f}\n"
        msg += f"💰 <b>P&L:</b> ${total_pnl:+,.2f}\n"
        msg += f"📈 <b>Positions:</b> {total_positions}\n"
        msg += f"📊 <b>Signals:</b> {self.runner.total_signals} | <b>Trades:</b> {self.runner.total_trades}"

        self._send_to(chat_id, msg)

    def _cmd_positions(self, chat_id: int):
        """Send open positions with detailed risk info."""
        if not self.runner:
            self._send_to(chat_id, "❌ Runner not initialized")
            return

        msg = "📈 <b>OPEN POSITIONS</b>\n\n"
        total_positions = 0
        total_risk_dollars = 0

        for name, executor in self.runner.executors.items():
            positions = executor.get_open_positions()
            if not positions:
                continue

            state = executor.get_account_state()
            account_equity = state.equity

            msg += f"<b>{name}</b>\n"
            for pos in positions:
                total_positions += 1
                direction_str = pos.direction.value.upper() if hasattr(pos.direction, 'value') else str(pos.direction).upper()
                emoji = "📈" if direction_str == "LONG" else "📉"
                symbol_upper = pos.symbol.upper()

                # Calculate stop distance and risk
                if direction_str == "LONG":
                    stop_distance = pos.entry_price - pos.stop_loss
                else:
                    stop_distance = pos.stop_loss - pos.entry_price

                # Format size and calculate risk based on asset type
                size_str, dollar_risk = self._format_position_size(
                    symbol_upper, pos.size, pos.entry_price, stop_distance
                )

                risk_pct = (dollar_risk / account_equity * 100) if account_equity > 0 else 0
                total_risk_dollars += dollar_risk

                # Get proper decimal places for this symbol
                decimals = self._get_price_decimals(pos.symbol)
                msg += (
                    f"  {emoji} {pos.symbol}\n"
                    f"     {direction_str} {size_str} @ {pos.entry_price:.{decimals}f}\n"
                    f"     SL: {pos.stop_loss:.{decimals}f} | TP: {pos.take_profit:.{decimals}f}\n"
                    f"     Risk: ${dollar_risk:.0f} ({risk_pct:.2f}%) | P&L: ${pos.unrealized_pnl:+,.2f}\n"
                )
            msg += "\n"

        if total_positions == 0:
            msg += "No open positions."
        else:
            msg += f"<b>Total Risk:</b> ${total_risk_dollars:.0f}"

        self._send_to(chat_id, msg)

    def _format_position_size(self, symbol: str, size: float, price: float, stop_distance: float) -> tuple:
        """
        Format position size for display and calculate dollar risk.

        IMPORTANT: pos.size from PaperExecutor is in LOTS (or CFD units), NOT raw units.
        - Forex 0.02 = 0.02 lots (2,000 units)
        - WTI 5.18 = 5.18 lots (518 barrels)
        - Gold 0.5 = 0.5 lots (50 oz)

        Returns:
            Tuple of (size_string, dollar_risk)
        """
        symbol = symbol.upper().replace('.X', '')

        # Forex pairs (100,000 units per lot)
        # size IS in lots, not units
        if 'EUR' in symbol or 'GBP' in symbol or 'JPY' in symbol or 'USD' in symbol[:3]:
            lots = size  # Already in lots!
            contract_size = 100000
            # dollar_risk = stop_distance * lots * contract_size
            # For JPY pairs, stop is in yen, convert to USD approx
            if 'JPY' in symbol:
                # JPY pairs: stop in yen, ~156 yen per dollar
                dollar_risk = abs(stop_distance) * lots * contract_size / 156
            else:
                dollar_risk = abs(stop_distance) * lots * contract_size
            return f"{lots:.2f} lots", dollar_risk

        # Gold (100 oz per lot)
        elif 'XAU' in symbol:
            lots = size  # Already in lots
            oz = lots * 100
            dollar_risk = abs(stop_distance) * oz  # stop in $/oz
            return f"{oz:.1f} oz ({lots:.3f} lots)", dollar_risk

        # Silver (5000 oz per lot)
        elif 'XAG' in symbol:
            lots = size  # Already in lots
            oz = lots * 5000
            dollar_risk = abs(stop_distance) * oz  # stop in $/oz
            return f"{oz:.0f} oz ({lots:.3f} lots)", dollar_risk

        # Oil/WTI (100 barrels per lot) - includes XTIUSD/XBRUSD (THE5ERS)
        elif 'WTI' in symbol or 'OIL' in symbol or 'BRENT' in symbol or 'XTI' in symbol or 'XBR' in symbol:
            lots = size  # Already in lots
            barrels = lots * 100
            dollar_risk = abs(stop_distance) * barrels  # stop in $/barrel
            return f"{lots:.2f} lots ({barrels:.0f} bbl)", dollar_risk

        # Indices (1 contract per point typically)
        elif 'NAS' in symbol or 'SPX' in symbol or 'US500' in symbol or 'US30' in symbol:
            # For indices, size is contracts
            dollar_risk = abs(stop_distance) * size
            return f"{size:.1f} contracts", dollar_risk

        elif 'UK' in symbol or 'FTSE' in symbol:
            # UK100/FTSE: ~£1 per point ≈ $1.25
            dollar_risk = abs(stop_distance) * size * 1.25
            return f"{size:.1f} contracts", dollar_risk

        # Crypto
        elif 'BTC' in symbol:
            dollar_risk = abs(stop_distance) * size
            return f"{size:.4f} BTC", dollar_risk

        elif 'ETH' in symbol:
            dollar_risk = abs(stop_distance) * size
            return f"{size:.4f} ETH", dollar_risk

        # Stocks (1 share per lot)
        elif any(s in symbol for s in ['AAPL', 'NVDA', 'TSLA', 'MSFT', 'AMZN', 'META', 'JPM']):
            shares = size  # size is in shares/lots
            dollar_risk = abs(stop_distance) * shares
            return f"{shares:.0f} shares", dollar_risk

        # Default
        else:
            dollar_risk = abs(stop_distance) * size
            return f"{size:.2f} units", dollar_risk

    def _cmd_trades(self, chat_id: int):
        """Send recent trades."""
        if not self.runner:
            self._send_to(chat_id, "❌ Runner not initialized")
            return

        msg = "📜 <b>RECENT TRADES</b>\n\n"
        all_trades = []

        for name, executor in self.runner.executors.items():
            history = executor.get_trade_history()
            for trade in history[-3:]:  # Last 3 per account
                all_trades.append((name, trade))

        if not all_trades:
            msg += "No closed trades yet."
        else:
            # Show last 10 overall
            for name, trade in all_trades[-10:]:
                emoji = "✅" if trade.realized_pnl >= 0 else "❌"
                msg += (
                    f"{emoji} <b>{name}</b> | {trade.symbol}\n"
                    f"   {trade.direction.upper()} | P&L: ${trade.realized_pnl:+,.2f}\n\n"
                )

        self._send_to(chat_id, msg)

    def _cmd_calibration(self, chat_id: int):
        """Send ML model calibration statistics."""
        if not self.runner:
            self._send_to(chat_id, "❌ Runner not initialized")
            return

        msg = "🎯 <b>ML CALIBRATION STATS</b>\n\n"

        if not MODEL_CALIBRATOR_AVAILABLE or not self.runner.model_calibrator:
            msg += "Calibrator not available."
            self._send_to(chat_id, msg)
            return

        try:
            summary = self.runner.model_calibrator.get_summary()

            msg += f"📊 <b>Overall Performance</b>\n"
            msg += f"   Trades: {summary.get('total_records', 0)}\n"

            win_rate = summary.get('overall_win_rate')
            if win_rate is not None:
                msg += f"   Win Rate: {win_rate:.1%}\n"
            else:
                msg += f"   Win Rate: N/A (need more trades)\n"

            avg_conf = summary.get('avg_confidence')
            if avg_conf is not None:
                msg += f"   Avg Confidence: {avg_conf:.1%}\n"

            threshold = summary.get('calibrated_threshold', 0.5)
            msg += f"   Calibrated Threshold: {threshold:.2f}\n\n"

            # Per-model stats
            model_stats = summary.get('model_stats', {})
            if model_stats:
                msg += "📈 <b>Per-Model Stats</b>\n"
                for model_name, stats in model_stats.items():
                    samples = stats.get('samples', 0)
                    if samples > 0:
                        model_wr = stats.get('win_rate', 0)
                        model_conf = stats.get('avg_confidence', 0)
                        cal_err = stats.get('calibration_error', 0)
                        emoji = "✅" if model_wr > 0.5 else "⚠️"
                        msg += f"   {emoji} <b>{model_name}</b>: {model_wr:.1%} WR ({samples} trades)\n"
                        msg += f"      Conf: {model_conf:.1%} | Cal Error: {cal_err:.1%}\n"
                    else:
                        msg += f"   ⏳ <b>{model_name}</b>: No data yet\n"

            # Adjusted weights
            weights = summary.get('adjusted_weights', {})
            if any(w != 0.25 for w in weights.values()):
                msg += "\n⚖️ <b>Adjusted Weights</b>\n"
                for model_name, weight in sorted(weights.items(), key=lambda x: -x[1]):
                    msg += f"   {model_name}: {weight:.1%}\n"

        except Exception as e:
            msg += f"Error getting stats: {e}"

        self._send_to(chat_id, msg)


# ============================================================================
# LOGGING SETUP
# ============================================================================

def setup_logging():
    """Configure logging for paper trading with explicit console output."""
    os.makedirs(LOGS_DIR, exist_ok=True)

    log_file = os.path.join(LOGS_DIR, f"live_trading_{datetime.now().strftime('%Y%m%d')}.log")

    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Create file handler
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    # Create stream handler with explicit flush for Windows console
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    # Get root logger and configure it explicitly (don't rely on basicConfig)
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    # Remove any existing handlers to avoid duplicates
    root_logger.handlers.clear()

    # Add our handlers
    root_logger.addHandler(file_handler)
    root_logger.addHandler(stream_handler)

    # Reduce noise from external libraries
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('requests').setLevel(logging.WARNING)

    # Create and return the PaperTrading logger
    logger = logging.getLogger('PaperTrading')
    logger.setLevel(logging.INFO)

    # Force immediate flush after this setup
    sys.stdout.flush()

    return logger


# ============================================================================
# LIVE TRADING ENGINE
# ============================================================================

class PaperTradingRunner:
    """
    Runs paper trading across multiple accounts.
    """

    def __init__(self):
        """Initialize paper trading runner."""
        self.logger = setup_logging()
        self.logger.info("=" * 60)
        self.logger.info("  SOVEREIGN V5 - LIVE TRADING MODE")
        self.logger.info("=" * 60)

        # Initialize MT5 connection if available and enabled
        self.mt5_connector = None
        if USE_MT5_DATA and MT5_AVAILABLE:
            self.logger.info("[MT5] Connecting to MetaTrader 5 for real market data...")
            try:
                credentials = MT5Credentials(
                    login=MT5_LOGIN,
                    password=MT5_PASSWORD,
                    server=MT5_SERVER,
                    path=MT5_PATH
                )
                self.mt5_connector = MT5Connector(credentials)
                if self.mt5_connector.connect():
                    self.logger.info("[MT5] Connected successfully - using REAL market data")
                    self.data_fetcher = MT5DataFetcher(self.mt5_connector)
                else:
                    self.logger.warning("[MT5] Connection failed - falling back to synthetic data")
                    self.data_fetcher = PaperDataFetcher()
            except Exception as e:
                self.logger.error(f"[MT5] Error: {e} - falling back to synthetic data")
                self.data_fetcher = PaperDataFetcher()
        else:
            if not MT5_AVAILABLE:
                self.logger.warning("[MT5] MetaTrader5 library not installed - using synthetic data")
            else:
                self.logger.info("[CONFIG] USE_MT5_DATA=False - using synthetic data")
            self.data_fetcher = PaperDataFetcher()

        # Initialize SignalGenerator - MEAN REVERSION VALIDATION MODE
        # ML DISABLED - collecting clean signal data for XGBoost training
        # Signal path: mean_reversion → filters → execution → outcome logging
        try:
            self.signal_generator = SignalGenerator(
                use_ml=False,                   # ML DISABLED for clean MR validation
                min_confidence=0.40,            # Balanced for signal generation
                use_enhanced_features=False     # Simpler features for MR
            )
            self.logger.info("[MR-VALIDATION] Signal Generator: ML disabled, mean reversion only")
        except Exception as e:
            self.logger.warning(f"[ML] Signal generator init failed: {e}, using basic")
            self.signal_generator = SignalGenerator(min_confidence=0.40)

        self.position_sizer = PositionSizer()
        self.news_calendar = get_news_calendar()
        self.telegram = TelegramNotifier(TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_IDS)
        self.telegram.runner = self  # Enable command handling

        # Initialize crypto strategy engine for The5ers 24/7 trading
        # Disabled for Forex.com demo - crypto only available on GFT/The5ers
        self.crypto_engine = None
        if CRYPTO_AVAILABLE and CRYPTO_ENABLED:
            self.crypto_engine = CryptoStrategyEngine(account_balance=5000.0)
            self.logger.info("[CRYPTO] Crypto strategy engine initialized for The5ers")

        # ====================================================================
        # ADVANCED FEATURES INITIALIZATION
        # ====================================================================

        # Signal Filter Pipeline (Kelly, disagreement, spread, time, volatility)
        # CRITICAL FIX: Re-enabled spread filter and kelly sizing
        # Spread filter prevents trades where spread eats profits
        # Kelly sizing adjusts position based on edge
        self.signal_filter_pipeline = None
        if SIGNAL_FILTERS_AVAILABLE:
            self.signal_filter_pipeline = SignalFilterPipeline(
                enable_disagreement=True,   # Model consensus matters
                enable_spread=True,         # ENABLED: Reject high-spread entries
                enable_time=False,          # Session filter handled separately
                enable_volatility=False,    # Disabled: trade all regimes
                enable_kelly=True           # ENABLED: Risk-adjusted sizing
            )
            self.logger.info("[FILTERS] Signal filter pipeline initialized (disagreement + spread + kelly)")

        # Correlation Manager - MATCHED TO LIVE TRADING (1:1)
        self.correlation_manager = None
        if CORRELATION_MANAGER_AVAILABLE:
            self.correlation_manager = CorrelationManager(
                lookback_periods=40,      # Matches live (was 60)
                correlation_limit=0.85,   # 85% correlation allowed
                max_concentration=0.70    # Matches live (was 0.75)
            )
            self.logger.info("[CORRELATION] Correlation manager initialized (matches live)")

        # Order Flow Analyzer - MATCHED TO LIVE TRADING (1:1)
        self.order_flow_analyzers: Dict[str, 'OrderFlowAnalyzer'] = {}
        if ORDER_FLOW_AVAILABLE:
            for symbol in SYMBOLS:
                self.order_flow_analyzers[symbol] = OrderFlowAnalyzer(
                    buffer_size=500,         # Matches live (was 1000)
                    adverse_threshold=0.75   # Matches live (was 0.6)
                )
            self.logger.info(f"[ORDER_FLOW] Order flow analyzers initialized (matches live)")

        # Cross-Asset Feature Engineer
        self.cross_asset_engineer = None
        if CROSS_ASSET_AVAILABLE:
            # Use base symbols without suffix
            base_symbols = [s.replace('.x', '') for s in SYMBOLS]
            self.cross_asset_engineer = CrossAssetFeatureEngineer(
                symbols=base_symbols,
                correlation_spike_threshold=0.8
            )
            self.logger.info("[CROSS_ASSET] Cross-asset feature engineer initialized")

        # Forex Alternative Data (COT, carry trades)
        self.forex_alt_data = None
        if FOREX_ALT_AVAILABLE:
            self.forex_alt_data = ForexAlternativeData(cache_ttl_seconds=3600)
            self.logger.info("[ALT_DATA] Forex alternative data (COT, carry) initialized")

        # Market Calibrator (lossless parameter derivation)
        self.market_calibrators: Dict[str, 'MarketCalibrator'] = {}
        if CALIBRATOR_AVAILABLE:
            for symbol in SYMBOLS:
                self.market_calibrators[symbol] = MarketCalibrator()
            self.logger.info(f"[CALIBRATOR] Market calibrators initialized for {len(SYMBOLS)} symbols")

        # Regime Detector
        self.regime_detector = None
        if REGIME_DETECTOR_AVAILABLE:
            self.regime_detector = VolatilityRegimeFilter()
            self.logger.info("[REGIME] Volatility regime filter initialized")

        # DISABLED FOR CLEAN MEAN REVERSION VALIDATION
        # Continuous Learning - MATCHED TO LIVE TRADING (1:1)
        # Uncomment to re-enable after XGBoost data collection
        self.experience_buffer = None
        self.continuous_learner = None
        # if CONTINUOUS_LEARNING_AVAILABLE:
        #     self.experience_buffer = ExperienceBuffer(
        #         max_size=20000,              # Matches live (was 10000)
        #         save_path="storage/experiences"
        #     )
        #     self.continuous_learner = ContinuousLearner(
        #         experience_buffer=self.experience_buffer,
        #         models_path="storage/models",
        #         min_experiences_for_update=50,   # Matches live (was 100)
        #         update_interval_hours=2.0,       # Matches live (was 4.0)
        #         enabled=True
        #     )
        #     self.continuous_learner.start()
        #     self.logger.info("[LEARNING] Continuous learner started (matches live)")

        # DISABLED FOR CLEAN MEAN REVERSION VALIDATION
        # Model Calibrator - tracks ML performance and calibrates confidence
        # Uncomment to re-enable after XGBoost data collection
        self.model_calibrator = None
        # if MODEL_CALIBRATOR_AVAILABLE:
        #     self.model_calibrator = ModelCalibrator(
        #         min_samples=20,      # Need 20 trades before calibration kicks in
        #         window_size=100,     # Rolling window for recent performance
        #     )
        #     self.logger.info("[CALIBRATOR] Model calibrator initialized")

        # Signal Logger - XGBoost training data collection
        self.signal_logger = None
        if SIGNAL_LOGGER_AVAILABLE:
            self.signal_logger = get_signal_logger()
            self.logger.info(f"[SIGNAL_LOGGER] Logging to {self.signal_logger.log_path}")

        # XGBoost Signal Filter - trained on backtest data (78.4% CV accuracy)
        self.xgboost_filter = None
        if XGBOOST_FILTER_AVAILABLE:
            self.xgboost_filter = get_xgboost_filter()
            if self.xgboost_filter.is_ready:
                self.logger.info(f"[XGBOOST] Filter loaded: threshold={self.xgboost_filter.threshold}")
            else:
                self.logger.warning("[XGBOOST] Filter not ready - model not found")

        # Track filtered/blocked signals for analysis
        self.filtered_signals = 0
        self.filter_reasons: Dict[str, int] = {}

        # ====================================================================

        # Initialize accounts
        self.executors: Dict[str, PaperExecutor] = {}
        self._init_accounts()

        # State tracking
        self.running = True
        self.start_time = datetime.now()
        self.last_status_log = datetime.now()
        self.last_telegram_status = datetime.now()
        self.last_daily_report = datetime.now().date()
        self.last_state_save = datetime.now()  # Periodic state persistence
        self.total_signals = 0  # Only actionable signals (long/short)
        self.neutral_signals = 0  # Neutral signals (for debugging)
        self.total_trades = 0

        # Price cache
        self.current_prices: Dict[str, Dict[str, float]] = {}

        # Signal cooldown tracking (prevents flip-flopping)
        self.last_signal_time: Dict[str, datetime] = {}  # symbol -> last signal time
        self.last_any_signal_time: Optional[datetime] = None  # Race condition prevention (global cooldown)

        # Signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _init_accounts(self):
        """Initialize trading accounts with REAL MT5 execution."""
        os.makedirs(STATE_DIR, exist_ok=True)

        for account in ACCOUNTS:
            config_module = account.get("config")
            is_enabled = getattr(config_module, "ENABLED", True) if config_module else True

            if not is_enabled:
                self.logger.info(f"  [DISABLED] {account['name']}")
                continue

            # Use LiveExecutor for REAL order execution on demo account
            # Demo account = real MT5 orders, just with virtual money
            if self.mt5_connector:
                executor = LiveExecutor(
                    mt5_connector=self.mt5_connector,
                    account_name=account["name"],
                    account_type=account["account_type"],
                    config={"MAX_POSITIONS": 10}  # AGGRESSIVE: 10 positions (Guardian protects DD)
                )
                self.logger.info(
                    f"  [LIVE] {account['name']}: ${account['initial_balance']:,.0f} "
                    f"({account['account_type']}) - REAL MT5 ORDERS"
                )
            else:
                # Fallback to paper execution if MT5 not connected
                executor = PaperExecutor(
                    initial_balance=account["initial_balance"],
                    account_type=account["account_type"],
                    account_name=account["name"],
                    state_file=os.path.join(STATE_DIR, f"{account['name']}_paper.json"),
                    config={"MAX_POSITIONS": 10}
                )
                self.logger.info(
                    f"  [PAPER] {account['name']}: ${account['initial_balance']:,.0f} "
                    f"({account['account_type']}) - SIMULATED (no MT5)"
                )
            self.executors[account["name"]] = executor

        self.logger.info(f"  Symbols: {', '.join(SYMBOLS)}")
        self.logger.info("=" * 60)

    def _is_crypto(self, symbol: str) -> bool:
        """Check if symbol is a cryptocurrency (trades 24/7)."""
        crypto_patterns = ['BTC', 'ETH', 'SOL', 'XRP', 'ADA', 'DOT', 'AVAX', 'MATIC', 'LTC', 'BNB', 'DOGE', 'SHIB']
        upper = symbol.upper()
        return any(pattern in upper for pattern in crypto_patterns)

    def _is_market_open(self, symbol: str) -> bool:
        """
        Check if market is open for the given symbol.

        Uses asset-specific market hours:
        - Crypto: 24/7
        - Forex/Metals/Indices: Sunday 5-6 PM EST to Friday 5 PM EST
        - US Stocks: 9:30 AM - 4 PM EST Mon-Fri
        """
        is_open, reason = is_market_open(symbol)
        if not is_open:
            self.logger.debug(f"[MARKET] {symbol}: {reason}")
        return is_open

    def _signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully."""
        self.logger.info("\n[SHUTDOWN] Received signal, stopping gracefully...")
        self.running = False

    def run(self):
        """Main paper trading loop."""
        self.logger.info("[START] Live trading started")
        self.logger.info(f"[CONFIG] Scan interval: {SCAN_INTERVAL_SECONDS}s")
        self.logger.info(f"[CONFIG] Status log interval: {STATUS_LOG_INTERVAL_SECONDS}s")
        self.logger.info(f"[CONFIG] Telegram status interval: {TELEGRAM_STATUS_INTERVAL_SECONDS}s")

        # Log current EST time for market hours debugging
        try:
            import pytz
            est = pytz.timezone('US/Eastern')
            est_now = datetime.now(est)
            self.logger.info(f"[TIME] Current EST: {est_now.strftime('%Y-%m-%d %H:%M:%S %Z')} (weekday={est_now.weekday()})")
        except ImportError:
            self.logger.warning("[TIME] pytz not installed - market hours may be inaccurate!")

        # Log market status for each symbol
        open_symbols = [s for s in SYMBOLS if self._is_market_open(s)]
        closed_symbols = [s for s in SYMBOLS if not self._is_market_open(s)]
        if closed_symbols:
            self.logger.warning(f"[MARKET] Closed: {', '.join(closed_symbols)}")
        if open_symbols:
            self.logger.info(f"[MARKET] Open: {', '.join(open_symbols)}")
        else:
            self.logger.warning("[MARKET] All markets closed - no trading until markets reopen")

        # Log current trading session
        is_good_session, session_reason = is_good_trading_session()
        if is_good_session:
            self.logger.info(f"[SESSION] ✓ {session_reason}")
        else:
            self.logger.warning(f"[SESSION] ⚠ {session_reason} - trades blocked until 11 PM EST")

        # Refresh news calendar
        self.news_calendar.refresh()

        # Send Telegram startup notification
        self.telegram.send_startup(ACCOUNTS, SYMBOLS)

        scan_count = 0

        try:
            while self.running:
                scan_count += 1

                try:
                    # Fetch latest prices
                    self._fetch_prices()

                    # Update existing positions
                    self._update_positions()

                    # CRITICAL: Active compliance monitoring on EVERY cycle
                    # This catches DD breaches from adverse price moves
                    self._check_all_compliance()

                    # Check for new signals and execute trades
                    self._scan_for_signals()

                    # Log status periodically
                    self._maybe_log_status()

                    # Send Telegram status periodically
                    self._maybe_send_telegram_status()

                    # Save daily report
                    self._maybe_save_daily_report()

                    # Periodic state save (prevents position loss on crash)
                    self._maybe_save_state()

                    # Check for Telegram commands
                    self.telegram.check_commands()

                except Exception as e:
                    self.logger.error(f"[ERROR] Scan error: {e}", exc_info=True)

                # Wait for next scan
                if self.running:
                    time.sleep(SCAN_INTERVAL_SECONDS)

        except KeyboardInterrupt:
            self.logger.info("[SHUTDOWN] Keyboard interrupt received")
        finally:
            self._generate_final_report()

    def _fetch_prices(self):
        """Fetch current prices for all symbols and update advanced analyzers."""
        # Collect all prices for correlation manager update
        all_prices = {}

        for symbol in SYMBOLS:
            try:
                # Get historical bars for signal generation
                df = self.data_fetcher.get_historical_bars(
                    symbol, TIMEFRAME, BARS_TO_FETCH
                )

                if not df.empty:
                    # Cache for signal generation
                    self.signal_generator.update_related_data(symbol, df)

                    # Get current price
                    last_bar = df.iloc[-1]
                    bid = last_bar['close'] - (last_bar['close'] * 0.0001)
                    ask = last_bar['close'] + (last_bar['close'] * 0.0001)
                    spread = ask - bid

                    self.current_prices[symbol] = {
                        'bid': bid,
                        'ask': ask,
                        'price': last_bar['close'],
                        'close': last_bar['close'],
                        'high': last_bar['high'],
                        'low': last_bar['low'],
                        'spread': spread,
                        'volume': last_bar.get('volume', 0),
                    }

                    # Update correlation manager with prices
                    base_symbol = symbol.replace('.x', '')
                    all_prices[base_symbol] = last_bar['close']

                    # Update order flow analyzer with tick data
                    if ORDER_FLOW_AVAILABLE and symbol in self.order_flow_analyzers:
                        try:
                            self.order_flow_analyzers[symbol].process_quote(
                                bid=bid,
                                ask=ask,
                                bid_size=last_bar.get('volume', 100) * 0.5,
                                ask_size=last_bar.get('volume', 100) * 0.5,
                                last_price=last_bar['close'],
                                last_volume=last_bar.get('volume', 100)
                            )
                        except Exception:
                            pass

                    # Update spread filter history
                    if SIGNAL_FILTERS_AVAILABLE and self.signal_filter_pipeline:
                        self.signal_filter_pipeline.update_spread(symbol, spread)

                    # Update cross-asset feature engineer
                    if CROSS_ASSET_AVAILABLE and self.cross_asset_engineer:
                        try:
                            import pandas as pd
                            if 'time' in df.columns:
                                prices_series = pd.Series(
                                    df['close'].values,
                                    index=pd.to_datetime(df['time'])
                                )
                            else:
                                prices_series = pd.Series(df['close'].values)
                            self.cross_asset_engineer.update_prices(base_symbol, prices_series)
                        except Exception:
                            pass

                    # Update market calibrator with OHLC data
                    if CALIBRATOR_AVAILABLE and symbol in self.market_calibrators:
                        try:
                            self.market_calibrators[symbol].update(df)
                        except Exception:
                            pass

            except Exception as e:
                self.logger.warning(f"Failed to fetch {symbol}: {e}")

        # Update correlation manager with all prices
        if CORRELATION_MANAGER_AVAILABLE and self.correlation_manager and all_prices:
            try:
                self.correlation_manager.update_prices(all_prices)
            except Exception:
                pass

    def _update_positions(self):
        """Update all open positions with current prices and record outcomes."""
        for name, executor in self.executors.items():
            if executor.open_positions:
                # Map prices to both suffixed and unsuffixed symbol variants
                # GFT uses "XAUUSD.x", THE5ERS uses "XAUUSD"
                prices = {}
                for symbol, price_data in self.current_prices.items():
                    # Add the symbol as-is (e.g., "XAUUSD.x")
                    prices[symbol] = price_data
                    # Also add base symbol without .x suffix (e.g., "XAUUSD")
                    base_symbol = symbol.replace('.x', '')
                    if base_symbol != symbol:
                        prices[base_symbol] = price_data

                # TIME-BASED EXIT: Close positions based on age and profit
                if TIME_EXIT_ENABLED:
                    try:
                        import MetaTrader5 as mt5
                        mt5_positions = mt5.positions_get()
                        if mt5_positions:
                            now = datetime.now()
                            for mt5_pos in mt5_positions:
                                open_time = datetime.fromtimestamp(mt5_pos.time)
                                age_seconds = (now - open_time).total_seconds()
                                profit = mt5_pos.profit

                                should_close = False
                                close_reason = ""

                                # Rule 1: After 2 min, close if ANY profit
                                if age_seconds >= TIME_EXIT_SECONDS and profit >= TIME_EXIT_MIN_PROFIT:
                                    should_close = True
                                    close_reason = f"TIME_EXIT +${profit:.0f}"

                                # Rule 2: After 10 min, close regardless (cut stuck positions)
                                if age_seconds >= MAX_POSITION_SECONDS:
                                    should_close = True
                                    close_reason = f"MAX_TIME_EXIT {profit:+.0f}"

                                if should_close:
                                    close_type = mt5.ORDER_TYPE_SELL if mt5_pos.type == mt5.POSITION_TYPE_BUY else mt5.ORDER_TYPE_BUY
                                    request = {
                                        "action": mt5.TRADE_ACTION_DEAL,
                                        "symbol": mt5_pos.symbol,
                                        "volume": mt5_pos.volume,
                                        "type": close_type,
                                        "position": mt5_pos.ticket,
                                        "magic": 123456,
                                        "comment": close_reason
                                    }
                                    result = mt5.order_send(request)
                                    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                                        self.logger.info(
                                            f"[{name}] {close_reason}: {mt5_pos.symbol} closed after {age_seconds:.0f}s"
                                        )
                    except Exception as e:
                        self.logger.debug(f"Time exit check error: {e}")

                closed = executor.update_positions(prices)

                for pos in closed:
                    # LivePosition uses comment for close reason and unrealized_pnl for realized P&L
                    close_reason = getattr(pos, 'comment', 'CLOSED')
                    realized_pnl = getattr(pos, 'unrealized_pnl', 0.0)
                    self.logger.info(
                        f"[{name}] Position closed: {pos.symbol} "
                        f"{close_reason} P&L=${realized_pnl:+.2f}"
                    )
                    # Send Telegram notification
                    self.telegram.send_trade_closed(
                        name, pos.symbol, realized_pnl, close_reason
                    )

                    # Record trade outcome for continuous learning
                    if CONTINUOUS_LEARNING_AVAILABLE and self.experience_buffer:
                        try:
                            is_winner = realized_pnl > 0
                            # Calculate R-multiple (profit in terms of risk)
                            risk = abs(pos.entry_price - pos.stop_loss) * pos.size if pos.stop_loss else 0
                            r_multiple = realized_pnl / risk if risk > 0 else 0

                            self.experience_buffer.add_experience({
                                'symbol': pos.symbol,
                                'direction': pos.direction.value if hasattr(pos.direction, 'value') else str(pos.direction),
                                'entry_price': pos.entry_price,
                                'exit_price': getattr(pos, 'current_price', pos.entry_price),
                                'pnl': realized_pnl,
                                'is_winner': is_winner,
                                'r_multiple': r_multiple,
                                'holding_time': 0,  # LivePosition doesn't track exit_time
                                'exit_reason': close_reason,
                                'account': name,
                                'timestamp': datetime.now().isoformat(),
                            })

                            # Also record for Kelly criterion calculation
                            if SIGNAL_FILTERS_AVAILABLE and self.signal_filter_pipeline:
                                self.signal_filter_pipeline.record_trade_result(
                                    pnl=abs(realized_pnl),
                                    is_winner=is_winner
                                )

                            # Record for ML model calibration
                            if MODEL_CALIBRATOR_AVAILABLE and self.model_calibrator:
                                result = self.model_calibrator.record_outcome(
                                    won=is_winner,
                                    pnl=realized_pnl,
                                    symbol=pos.symbol
                                )
                                if result.get('total_records', 0) % 10 == 0:
                                    self.logger.info(f"[CALIBRATOR] {result.get('total_records')} trades recorded")

                            # Log outcome for XGBoost training data
                            if SIGNAL_LOGGER_AVAILABLE and self.signal_logger:
                                trade_id = getattr(pos, 'trade_id', None)
                                if trade_id:
                                    # Determine outcome from close_reason
                                    if 'TP' in close_reason.upper() or 'PROFIT' in close_reason.upper():
                                        outcome = 'TP'
                                    elif 'SL' in close_reason.upper() or 'STOP' in close_reason.upper():
                                        outcome = 'SL'
                                    else:
                                        outcome = 'TIMEOUT'
                                    self.signal_logger.log_outcome(trade_id, outcome)
                                    self.logger.debug(f"[SIGNAL_LOG] Logged outcome: {trade_id} -> {outcome}")
                        except Exception as e:
                            self.logger.debug(f"Failed to record experience: {e}")

    def _check_all_compliance(self):
        """
        CRITICAL: Active compliance monitoring on every scan cycle.

        This ensures DD breaches are caught even when:
        - No new prices are fetched
        - Positions aren't updated
        - Market is closed but positions are still valued

        Force-closes all positions if DD exceeds guardian limits.
        """
        for name, executor in self.executors.items():
            try:
                is_compliant, emergency_closed, dd_stats = executor.check_compliance()

                # Log emergency closures
                for pos in emergency_closed:
                    self.logger.critical(
                        f"[{name}] 🚨 EMERGENCY CLOSE: {pos.symbol} {pos.direction.value} "
                        f"P&L=${pos.realized_pnl:+.2f} reason={pos.comment}"
                    )
                    # Send critical Telegram alert
                    self.telegram.send_compliance_warning(
                        name,
                        f"EMERGENCY CLOSE: {pos.symbol} - {pos.comment}",
                        dd_stats['daily_dd_pct']
                    )

                # Log if trading is blocked
                if dd_stats['trading_blocked'] and not hasattr(self, f'_block_logged_{name}'):
                    self.logger.critical(
                        f"[{name}] ⛔ TRADING BLOCKED: {dd_stats['trading_blocked_reason']}"
                    )
                    setattr(self, f'_block_logged_{name}', True)
                elif not dd_stats['trading_blocked'] and hasattr(self, f'_block_logged_{name}'):
                    delattr(self, f'_block_logged_{name}')

            except Exception as e:
                self.logger.error(f"[{name}] Compliance check error: {e}")

    def _track_filter_reason(self, reason: str):
        """Track why a signal was filtered out."""
        self.filter_reasons[reason] = self.filter_reasons.get(reason, 0) + 1
        self.filtered_signals += 1

    def _scan_for_signals(self):
        """Scan for trading signals across all symbols - MATCHED TO LIVE TRADING (1:1)."""
        for symbol in SYMBOLS:
            try:
                # Skip if market is closed (except crypto which trades 24/7)
                if not self._is_market_open(symbol):
                    continue

                # Base symbol without suffix (for features/signals)
                base_symbol = symbol.replace('.x', '').replace('.X', '')

                # Get data for signal generation
                df = self.data_fetcher.get_historical_bars(
                    symbol, TIMEFRAME, BARS_TO_FETCH
                )

                if df.empty or len(df) < 50:
                    continue

                # ============================================================
                # MARKET CALIBRATION - matches live trading
                # ============================================================
                calibration = None
                if CALIBRATOR_AVAILABLE and symbol in self.market_calibrators:
                    try:
                        self.market_calibrators[symbol].update(df)
                        calibration = self.market_calibrators[symbol].get_calibration()
                    except Exception as e:
                        self.logger.debug(f"[CALIBRATOR] {symbol} error: {e}")

                # Generate signal with calibration - matches live trading
                sig = self.signal_generator.generate_signal(df, base_symbol, calibration=calibration)

                # Check if actionable
                if sig.action == "neutral":
                    self.neutral_signals += 1
                    continue

                # ============================================================
                # FEATURE CONFLUENCE - matches live trading exactly
                # ============================================================
                confluence_score = 1.0
                confluence_reasons = []

                # --- FOREX ALTERNATIVE DATA: COT, Carry, Sentiment ---
                if FOREX_ALT_AVAILABLE and self.forex_alt_data:
                    try:
                        import asyncio
                        try:
                            alt_signals = asyncio.run(self.forex_alt_data.get_all_signals(base_symbol))
                        except RuntimeError:
                            loop = asyncio.new_event_loop()
                            alt_signals = loop.run_until_complete(self.forex_alt_data.get_all_signals(base_symbol))
                            loop.close()

                        if alt_signals:
                            agg_signal = alt_signals.get('aggregate_signal', 0)
                            is_long = sig.action == 'long'
                            signal_aligned = (agg_signal > 0 and is_long) or (agg_signal < 0 and not is_long)

                            if signal_aligned and abs(agg_signal) > 0.2:
                                boost = 1.0 + (abs(agg_signal) * 0.15)
                                confluence_score *= boost
                                confluence_reasons.append(f"alt_data:{agg_signal:.2f}")
                            elif not signal_aligned and abs(agg_signal) > 0.3:
                                confluence_score *= 0.85
                                confluence_reasons.append(f"alt_contrary:{agg_signal:.2f}")
                    except Exception as e:
                        self.logger.debug(f"[ALT_DATA] {symbol} error: {e}")

                # --- REGIME DETECTION: Skip bad regimes ---
                if self.regime_detector:
                    try:
                        closes = df['close'].values[-50:].tolist()
                        regime = self.regime_detector.detect_regime(closes)
                        regime_name = getattr(regime, 'name', str(regime)) if regime else 'unknown'

                        if 'volatile' in regime_name.lower() and 'bull' not in regime_name.lower() and 'bear' not in regime_name.lower():
                            self.logger.debug(f"[REGIME] {symbol} skipped: bad regime ({regime_name})")
                            self._track_filter_reason('regime_filter')
                            continue

                        if 'bull' in regime_name.lower() and sig.action == 'long':
                            confluence_score *= 1.1
                            confluence_reasons.append(f"regime:{regime_name}")
                        elif 'bear' in regime_name.lower() and sig.action == 'short':
                            confluence_score *= 1.1
                            confluence_reasons.append(f"regime:{regime_name}")
                    except Exception as e:
                        self.logger.debug(f"[REGIME] {symbol} error: {e}")

                # --- CORRELATION CHECK: Prevent over-concentration ---
                skip_correlation = False
                if self.correlation_manager:
                    try:
                        for name, executor in self.executors.items():
                            open_positions = executor.get_open_positions()
                            if open_positions:
                                open_symbols = [p.symbol.upper().replace('.X', '') for p in open_positions]
                                base_currencies = []
                                for s in open_symbols:
                                    if len(s) >= 6:
                                        base_currencies.extend([s[:3], s[3:6]])
                                base_symbol_currencies = [base_symbol[:3], base_symbol[3:6]] if len(base_symbol) >= 6 else []

                                for curr in base_symbol_currencies:
                                    if base_currencies.count(curr) >= 3:
                                        self.logger.debug(f"[CORR] {symbol} skipped: {curr} in {base_currencies.count(curr)} positions")
                                        self._track_filter_reason('correlation_filter')
                                        skip_correlation = True
                                        break
                            if skip_correlation:
                                break
                    except Exception as e:
                        self.logger.debug(f"[CORR] {symbol} error: {e}")

                if skip_correlation:
                    continue

                # --- ORDER FLOW CHECK ---
                if ORDER_FLOW_AVAILABLE and symbol in self.order_flow_analyzers:
                    try:
                        ofa = self.order_flow_analyzers[symbol]
                        current_price = df['close'].iloc[-1]
                        spread_estimate = current_price * 0.0001  # Estimate spread
                        ofa.update(current_price - spread_estimate/2, current_price + spread_estimate/2, df['volume'].iloc[-1] if 'volume' in df else 0)
                        liquidity_state = ofa.get_liquidity_state()

                        if liquidity_state:
                            state_name = getattr(liquidity_state, 'name', str(liquidity_state)).lower()
                            if 'adverse' in state_name:
                                confluence_score *= 0.8
                                confluence_reasons.append('adverse_liq')
                            elif 'favorable' in state_name:
                                confluence_score *= 1.1
                                confluence_reasons.append('favorable_liq')
                    except Exception as e:
                        self.logger.debug(f"[ORDER_FLOW] {symbol} error: {e}")

                # Apply confluence score to signal confidence
                sig.confidence = min(0.95, sig.confidence * confluence_score)

                now = datetime.now()

                # RACE CONDITION CHECK: Global cooldown across ALL symbols
                # Prevents taking multiple signals in rapid succession
                if self.last_any_signal_time:
                    race_remaining = (now - self.last_any_signal_time).total_seconds()
                    if race_remaining < RACE_CONDITION_SECONDS:
                        self.logger.debug(
                            f"[RACE] {symbol}: {RACE_CONDITION_SECONDS - race_remaining:.0f}s until next signal allowed"
                        )
                        continue

                # PER-SYMBOL COOLDOWN: Prevent flip-flopping on same symbol
                last_signal = self.last_signal_time.get(symbol)
                if last_signal:
                    cooldown_remaining = (now - last_signal).total_seconds()
                    if cooldown_remaining < SIGNAL_COOLDOWN_SECONDS:
                        self.logger.debug(
                            f"[COOLDOWN] {symbol}: {SIGNAL_COOLDOWN_SECONDS - cooldown_remaining:.0f}s remaining"
                        )
                        continue

                # Update cooldown timers
                self.last_signal_time[symbol] = now
                self.last_any_signal_time = now  # Update global cooldown

                # Count actionable signals
                self.total_signals += 1

                confluence_str = f" [{', '.join(confluence_reasons)}]" if confluence_reasons else ""
                self.logger.info(
                    f"[SIGNAL] {symbol}: {sig.action.upper()} "
                    f"conf={sig.confidence:.2f} "
                    f"reason={sig.entry_reason}{confluence_str}"
                )

                # Compute features for XGBoost logging (while df is available)
                signal_features = self._compute_signal_features(df, symbol)

                # XGBoost filter - only trade when model predicts high win probability
                if XGBOOST_FILTER_AVAILABLE and self.xgboost_filter and self.xgboost_filter.is_ready:
                    should_trade, proba, reason = self.xgboost_filter.should_trade(signal_features)
                    if not should_trade:
                        self.filtered_signals += 1
                        self.filter_reasons['xgboost_filter'] = self.filter_reasons.get('xgboost_filter', 0) + 1
                        self.logger.info(f"[XGBOOST] {symbol} blocked: {reason}")
                        continue

                # Try to execute on each account
                self._execute_signal(sig, signal_features)

            except Exception as e:
                self.logger.warning(f"Signal scan error for {symbol}: {e}")

        # Scan crypto symbols for The5ers (24/7 trading)
        if self.crypto_engine and CRYPTO_AVAILABLE:
            self._scan_crypto_signals()

    def _scan_crypto_signals(self):
        """Scan for crypto signals for The5ers account (24/7 trading)."""
        # Use .x suffix symbols for data fetching (GFT MT5 requires suffix)
        for symbol_with_suffix in CRYPTO_SYMBOLS_PAPER:
            # Base symbol without suffix (for signal generation and tracking)
            symbol = symbol_with_suffix.replace('.x', '')
            try:
                # Crypto trades 24/7 - no market hours check needed

                # Get 1H data for primary signal (use suffixed symbol for MT5)
                df_1h = self.data_fetcher.get_historical_bars(
                    symbol_with_suffix, CRYPTO_TIMEFRAME, CRYPTO_BARS_TO_FETCH
                )

                if df_1h.empty or len(df_1h) < 100:
                    continue

                # Get 4H data for trend confirmation (resample from 1H)
                df_4h = df_1h.resample('4h', on='time').agg({
                    'open': 'first',
                    'high': 'max',
                    'low': 'min',
                    'close': 'last',
                    'volume': 'sum'
                }).dropna().reset_index() if 'time' in df_1h.columns else df_1h.iloc[::4]

                if len(df_4h) < 25:
                    # Not enough 4H data, use 1H only
                    df_4h = df_1h

                # Get The5ers account state
                the5ers_executor = self.executors.get("THE5ERS_1")
                if not the5ers_executor:
                    continue

                state = the5ers_executor.get_account_state()

                # Check if we already have max crypto positions (2)
                crypto_positions = [
                    p for p in the5ers_executor.get_open_positions()
                    if any(crypto in p.symbol.upper() for crypto in ['BTC', 'ETH', 'LTC', 'SOL', 'BCH', 'BNB'])
                ]
                if len(crypto_positions) >= 2:
                    continue

                # Check cooldown
                now = datetime.now()
                last_signal = self.last_signal_time.get(symbol)
                if last_signal:
                    cooldown_remaining = (now - last_signal).total_seconds()
                    if cooldown_remaining < SIGNAL_COOLDOWN_SECONDS:  # Same cooldown for paper validation
                        continue

                # Generate crypto signal
                crypto_signal = self.crypto_engine.generate_signal(
                    df_1h=df_1h,
                    df_4h=df_4h,
                    symbol=symbol,
                    current_equity=state.equity
                )

                if crypto_signal.action == "neutral":
                    self.neutral_signals += 1
                    continue

                # Update cooldown timer
                self.last_signal_time[symbol] = now
                self.total_signals += 1

                self.logger.info(
                    f"[CRYPTO] {symbol}: {crypto_signal.action.upper()} "
                    f"conf={crypto_signal.confidence:.2f} "
                    f"regime={crypto_signal.regime.value} "
                    f"reason={crypto_signal.reason}"
                )

                # Execute on The5ers account only
                self._execute_crypto_signal(crypto_signal, the5ers_executor, state)

            except Exception as e:
                self.logger.warning(f"Crypto scan error for {symbol}: {e}")

    def _execute_crypto_signal(self, sig, executor: PaperExecutor, state: AccountState):
        """Execute crypto signal on The5ers account."""
        try:
            # Check if we already have a position in this symbol
            existing = [
                p for p in executor.get_open_positions()
                if sig.symbol in p.symbol.upper()
            ]
            if existing:
                return

            # Position size already calculated by crypto engine
            if sig.position_size <= 0:
                return

            # Paper trading uses GFT MT5 which requires .x suffix
            # Live trading will use The5ers' own MT5 (no suffix needed)
            symbol_for_trade = f"{sig.symbol}.x"

            # Execute trade
            success, msg, position = executor.open_position(
                symbol=symbol_for_trade,
                direction=sig.action,
                size=sig.position_size,
                entry_price=sig.entry_price,
                stop_loss=sig.stop_loss,
                take_profit=sig.take_profit,
                signal_info={
                    "confidence": sig.confidence,
                    "regime": sig.regime.value,
                    "signal_type": sig.signal_type.value,
                    "confirmations": sig.confirmations,
                },
                comment=sig.reason
            )

            if success:
                self.total_trades += 1
                dec = get_price_decimals(symbol_for_trade)
                self.logger.info(
                    f"[THE5ERS_1] CRYPTO TRADE OPENED: {sig.action.upper()} {symbol_for_trade} "
                    f"size={sig.position_size:.4f} @ {sig.entry_price:.{dec}f} "
                    f"SL={sig.stop_loss:.{dec}f} TP={sig.take_profit:.{dec}f}"
                )
                # Send Telegram notification
                self.telegram.send_trade_opened(
                    "THE5ERS_1", symbol_for_trade, sig.action,
                    sig.position_size, sig.entry_price, sig.stop_loss, sig.take_profit,
                    risk_amount=sig.risk_amount,
                    risk_pct=sig.risk_pct * 100
                )
            else:
                self.logger.warning(f"[THE5ERS_1] Crypto trade blocked: {msg}")

        except Exception as e:
            self.logger.error(f"[THE5ERS_1] Crypto execution error: {e}", exc_info=True)

    def _compute_signal_features(self, df: pd.DataFrame, symbol: str) -> dict:
        """
        Compute features for XGBoost training data logging.

        Args:
            df: OHLCV DataFrame
            symbol: Trading symbol

        Returns:
            Dict with computed features
        """
        import numpy as np

        close = df['close'].values
        high = df['high'].values
        low = df['low'].values
        volume = df['volume'].values if 'volume' in df.columns else np.ones(len(close))

        # RSI (14-period)
        delta = np.diff(close)
        gains = np.where(delta > 0, delta, 0)
        losses = np.where(delta < 0, -delta, 0)
        avg_gain = np.mean(gains[-14:]) if len(gains) >= 14 else 0.001
        avg_loss = np.mean(losses[-14:]) if len(losses) >= 14 else 0.001
        rs = avg_gain / (avg_loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))

        # Z-score (20-period)
        mean_20 = np.mean(close[-20:]) if len(close) >= 20 else close[-1]
        std_20 = np.std(close[-20:]) if len(close) >= 20 else 0.001
        zscore = (close[-1] - mean_20) / (std_20 + 1e-10)

        # EMA calculations
        def ema(data, period):
            alpha = 2 / (period + 1)
            result = data[0]
            for val in data[1:]:
                result = alpha * val + (1 - alpha) * result
            return result

        ema20 = ema(close[-20:], 20) if len(close) >= 20 else close[-1]
        ema50 = ema(close[-50:], 50) if len(close) >= 50 else close[-1]

        ema20_distance_pct = ((close[-1] - ema20) / ema20) * 100
        ema50_distance_pct = ((close[-1] - ema50) / ema50) * 100

        # ATR (14-period)
        tr_list = []
        for i in range(-14, 0):
            if i == -14:
                tr = high[i] - low[i]
            else:
                tr = max(
                    high[i] - low[i],
                    abs(high[i] - close[i - 1]),
                    abs(low[i] - close[i - 1])
                )
            tr_list.append(tr)
        atr = np.mean(tr_list)
        atr_pct = (atr / close[-1]) * 100

        # Volume ratio
        vol_avg_20 = np.mean(volume[-20:]) if len(volume) >= 20 else volume[-1]
        volume_ratio = volume[-1] / (vol_avg_20 + 1e-10)

        # Momentum (10-bar)
        momentum_10 = ((close[-1] - close[-10]) / close[-10]) * 100 if len(close) >= 10 else 0

        return {
            'rsi': rsi,
            'zscore': zscore,
            'ema20_distance_pct': ema20_distance_pct,
            'ema50_distance_pct': ema50_distance_pct,
            'atr_pct': atr_pct,
            'volume_ratio': volume_ratio,
            'momentum_10': momentum_10
        }

    def _execute_signal(self, sig: TradingSignal, signal_features: dict = None):
        """Execute signal on all eligible accounts with advanced filtering."""
        # ====================================================================
        # GLOBAL FILTERS (apply once before iterating accounts)
        # ====================================================================

        # Get price and spread data for filters
        price_data = self.current_prices.get(sig.symbol, {})
        current_price = sig.current_price if sig.current_price > 0 else price_data.get('close', 0)
        current_spread = price_data.get('spread', 0)

        if current_price <= 0:
            return

        # 0. SESSION FILTER - Block dead zone (12 PM - 11 PM EST)
        # BLOCKED: 12:00 PM - 10:59 PM EST (lunch lull + rollover + dead zone)
        # ALLOWED: 11:00 PM - 11:59 AM EST (Asia, London, NY morning)
        # Total: 13 hours of trading during active sessions
        # Spread filter remains enabled as backup for bad spreads
        from datetime import datetime
        import pytz
        try:
            est_tz = pytz.timezone('America/New_York')
            now_est = datetime.now(est_tz)
            hour_est = now_est.hour

            # SESSION FILTER - Asset-class aware
            # Each asset class has its own session logic in strategy files:
            # - Forex: is_market_open() + breakout hours in generate_signal
            # - Crypto: 24/7 with 09:00-13:00 UTC preferred window
            # - Metals: 13:00-17:00 UTC primary, 07:00-10:00 UTC secondary
            # - Indices/Stocks: 9:30-11:30 + 14:00-16:00 EST, midday lull avoided
            #
            # This global filter only applies additional restrictions based on
            # backtest results showing poor win rates during certain hours.
            # FIX: Only apply to stocks/indices - other assets use strategy-level logic
            from config.asset_class_params import get_asset_class
            asset_class = get_asset_class(sig.symbol)

            # Stocks/indices: Block NY midday dead zone (12 PM - 2 PM EST)
            # Strategy already blocks 11:30-13:00, this extends protection
            if asset_class in ['stock', 'index'] and 12 <= hour_est < 14:
                self.filtered_signals += 1
                self.filter_reasons['session_blocked'] = self.filter_reasons.get('session_blocked', 0) + 1
                self.logger.info(f"[FILTER] {sig.symbol} blocked: Midday dead zone (hour={hour_est} EST)")
                return

            # Forex/Crypto/Metals: Let strategy-level session logic handle it
            # No additional global blocking - trust the research-based params

        except Exception as e:
            self.logger.debug(f"Session filter error: {e}")

        # 1. Order Flow Analysis - Check for adverse selection / liquidity issues
        if ORDER_FLOW_AVAILABLE and sig.symbol in self.order_flow_analyzers:
            try:
                flow_signal = self.order_flow_analyzers[sig.symbol].get_summary()
                if flow_signal.get('status') != 'no_data':
                    # Skip if very high adverse selection (institutional activity against us)
                    # PAPER VALIDATION: Raised threshold from 0.7 to 0.9
                    adverse = flow_signal.get('adverse_selection', 0)
                    if adverse > 0.9:
                        self.filtered_signals += 1
                        self.filter_reasons['adverse_selection'] = self.filter_reasons.get('adverse_selection', 0) + 1
                        self.logger.info(f"[FILTER] {sig.symbol} blocked: adverse selection {adverse:.2f}")
                        return

                    # Skip if liquidity is stressed
                    liq_state = flow_signal.get('liquidity_state', 'normal')
                    if liq_state in ['stressed', 'withdrawing']:
                        self.filtered_signals += 1
                        self.filter_reasons['liquidity'] = self.filter_reasons.get('liquidity', 0) + 1
                        self.logger.info(f"[FILTER] {sig.symbol} blocked: liquidity {liq_state}")
                        return
            except Exception:
                pass

        # 2. Signal Filter Pipeline (Kelly, spread, time, disagreement, volatility)
        position_scalar = 1.0
        if SIGNAL_FILTERS_AVAILABLE and self.signal_filter_pipeline:
            try:
                # Calculate expected SL/TP distances for spread-aware R:R filter
                atr_for_filter = sig.atr if sig.atr > 0 else current_price * 0.01

                # CRITICAL: Apply 10-pip floor BEFORE spread filter
                # Without this, spread filter sees raw ATR (~2 pips) instead of floored (10 pips)
                symbol_upper = sig.symbol.upper()
                if 'JPY' in symbol_upper:
                    min_sl_floor = 0.10   # 10 pips for JPY
                    min_tp_floor = 0.10
                else:
                    min_sl_floor = 0.0010  # 10 pips for others
                    min_tp_floor = 0.0010

                raw_sl = atr_for_filter * STOP_LOSS_ATR_MULT
                raw_tp = atr_for_filter * TAKE_PROFIT_ATR_MULT
                expected_sl_dist = max(raw_sl, min_sl_floor)
                expected_tp_dist = max(raw_tp, min_tp_floor)

                # Log floor application (INFO so it's visible)
                floor_applied = expected_tp_dist > raw_tp
                if floor_applied:
                    self.logger.info(f"[FLOOR] {sig.symbol}: TP floored {raw_tp:.5f} -> {expected_tp_dist:.5f} (10 pips)")

                # Log spread % for debugging
                if current_spread > 0 and expected_tp_dist > 0:
                    spread_pct = (current_spread / expected_tp_dist) * 100
                    self.logger.info(f"[SPREAD] {sig.symbol}: spread={current_spread:.5f}, TP={expected_tp_dist:.5f}, spread={spread_pct:.1f}% of TP")

                # Build market data for filters (including R:R info for spread filter)
                market_data = MarketData(
                    symbol=sig.symbol,
                    current_spread=current_spread,
                    average_spread=current_spread,  # Will use filter's internal avg
                    atr=atr_for_filter,
                    current_price=current_price,
                    tp_distance=expected_tp_dist,
                    sl_distance=expected_sl_dist
                )

                # Apply filter pipeline
                filtered_sig, filter_results = self.signal_filter_pipeline.apply(
                    signal=sig,
                    market_data=market_data,
                    model_agreement=sig.model_agreement
                )

                # Check if any filter blocked the signal
                for filter_name, result in filter_results.items():
                    if not result.passed:
                        self.filtered_signals += 1
                        self.filter_reasons[filter_name] = self.filter_reasons.get(filter_name, 0) + 1
                        self.logger.info(f"[FILTER] {sig.symbol} blocked by {filter_name}: {result.reason}")
                        return

                # Apply position scalar from filters (Kelly, disagreement, volatility)
                # CRITICAL FIX: Re-enabled filter scaling
                for result in filter_results.values():
                    if result.position_scalar > 0:
                        position_scalar *= result.position_scalar

                # Also apply model agreement scaling
                model_agreement = getattr(sig, 'model_agreement', 1.0)
                if model_agreement < 0.6:
                    position_scalar *= 0.5
                    self.logger.debug(f"[SCALAR] {sig.symbol}: Low agreement {model_agreement:.2f} -> 0.5x size")
                elif model_agreement < 0.8:
                    position_scalar *= 0.75
                    self.logger.debug(f"[SCALAR] {sig.symbol}: Med agreement {model_agreement:.2f} -> 0.75x size")

                # Update signal with filter modifications
                sig = filtered_sig
            except Exception as e:
                self.logger.debug(f"Filter pipeline error: {e}")

        # ====================================================================
        # PER-ACCOUNT EXECUTION
        # ====================================================================

        for name, executor in self.executors.items():
            try:
                # Session filter TEMPORARILY DISABLED for ML model testing
                # TODO: Re-enable after verifying models generate actionable signals
                # is_good_session, session_reason = is_good_trading_session()
                # if not is_good_session:
                #     self.logger.debug(f"[{name}] Session filter: {session_reason}")
                #     continue

                # Check news blackout
                if self.news_calendar.is_blackout_period(executor.account_type):
                    blackout_info = self.news_calendar.get_blackout_info(executor.account_type)
                    self.logger.warning(
                        f"[{name}] News blackout: {blackout_info.get('event', 'unknown')}"
                    )
                    continue

                # Get current account state
                state = executor.get_account_state()

                # Check if we can take more positions
                # AGGRESSIVE: 10 positions max (Guardian protects DD)
                if state.open_positions >= 10:
                    continue

                # Check if we already have a position in this symbol
                # Symbols come with .x suffix (from GFT MT5), strip for The5ers
                if executor.account_type == "GFT":
                    symbol_with_suffix = sig.symbol  # Already has .x
                else:
                    symbol_with_suffix = sig.symbol.replace('.x', '')  # Strip .x for The5ers
                existing = [
                    p for p in executor.get_open_positions()
                    if sig.symbol in p.symbol
                ]
                if existing:
                    continue

                # 3. Correlation Check - Prevent highly correlated positions
                if CORRELATION_MANAGER_AVAILABLE and self.correlation_manager:
                    try:
                        existing_positions = executor.get_open_positions()
                        if existing_positions:
                            # Build correlation position for new trade
                            new_corr_pos = CorrelationPosition(
                                symbol=sig.symbol.replace('.x', ''),
                                direction=1 if sig.action == 'long' else -1,
                                size=1.0,  # Placeholder
                                entry_price=current_price,
                                current_price=current_price,
                                entry_time=datetime.now()
                            )

                            # Build existing positions for correlation check
                            existing_corr = []
                            for pos in existing_positions:
                                dir_val = 1 if (hasattr(pos.direction, 'value') and pos.direction.value == 'long') or str(pos.direction).lower() == 'long' else -1
                                existing_corr.append(CorrelationPosition(
                                    symbol=pos.symbol.replace('.x', ''),
                                    direction=dir_val,
                                    size=pos.size,
                                    entry_price=pos.entry_price,
                                    current_price=current_price,
                                    entry_time=pos.entry_time
                                ))

                            # Check correlation limit
                            is_allowed, corr_reason = self.correlation_manager.check_correlation_limit(
                                new_corr_pos, existing_corr
                            )
                            if not is_allowed:
                                self.logger.info(f"[{name}] Correlation block: {corr_reason}")
                                continue
                    except Exception as e:
                        self.logger.debug(f"Correlation check error: {e}")

                # Calculate SL/TP using config multipliers
                atr = sig.atr if sig.atr > 0 else current_price * 0.01

                # Minimum distances - 1:1 R:R with 10-pip floor
                # 10-pip floor ensures spread (1.6 pips) < 30% of TP (16%)
                symbol_upper = sig.symbol.upper()
                if 'JPY' in symbol_upper:
                    min_sl_dist = 0.10   # 10 pips SL minimum for JPY
                    min_tp_dist = 0.10   # 10 pips TP minimum for JPY
                else:
                    min_sl_dist = 0.0010  # 10 pips SL minimum
                    min_tp_dist = 0.0010  # 10 pips TP minimum

                # SL = 1.0 ATR (or 10 pip min), TP = 1.0 ATR (or 10 pip min) = 1:1 R:R
                sl_distance = max(atr * STOP_LOSS_ATR_MULT, min_sl_dist)
                tp_distance = max(atr * TAKE_PROFIT_ATR_MULT, min_tp_dist)

                if sig.action == "long":
                    stop_loss = current_price - sl_distance
                    take_profit = current_price + tp_distance
                else:
                    stop_loss = current_price + sl_distance
                    take_profit = current_price - tp_distance

                # Calculate stop distance for compliance check
                stop_distance = abs(current_price - stop_loss)
                stop_distance_pct = (stop_distance / current_price) * 100

                # Get compliant position size (checks DD limits, prop firm rules)
                size_result, rejection = self.position_sizer.calculate_with_compliance(
                    account_balance=state.balance,
                    account_equity=state.equity,
                    stop_distance_pct=stop_distance_pct,
                    signal_confidence=sig.confidence,
                    account_type=executor.account_type,
                    current_dd_pct=state.current_dd_pct,
                    symbol=sig.symbol
                )

                if rejection:
                    self.logger.warning(f"[{name}] Position rejected: {rejection}")
                    continue

                # Get dollar risk from compliance check
                dollar_risk = size_result.get('risk_amount', 0)
                if dollar_risk <= 0:
                    continue

                # Apply filter pipeline position scalar (Kelly, disagreement, volatility)
                dollar_risk *= position_scalar

                # Calculate position size in LOTS using correct pip value math
                position_size = self._calculate_lots_from_risk(
                    symbol=sig.symbol,
                    dollar_risk=dollar_risk,
                    entry_price=current_price,
                    stop_price=stop_loss
                )

                if position_size <= 0:
                    continue

                # Record ML prediction for calibration (before trade opens)
                if MODEL_CALIBRATOR_AVAILABLE and self.model_calibrator:
                    try:
                        # Get ML predictions from signal if available
                        model_preds = getattr(sig, 'ml_predictions', {})
                        model_confs = getattr(sig, 'ml_confidences', {})
                        ml_direction = getattr(sig, 'ml_direction', sig.direction)
                        ml_confidence = getattr(sig, 'ml_confidence', sig.confidence)
                        regime = getattr(sig, 'ml_regime', getattr(sig, 'regime', 'unknown'))
                        if hasattr(regime, 'value'):
                            regime = regime.value

                        self.model_calibrator.record_prediction(
                            symbol=sig.symbol,
                            model_predictions=model_preds if model_preds else {'rule_based': sig.direction},
                            model_confidences=model_confs if model_confs else {'rule_based': sig.confidence},
                            ensemble_direction=ml_direction,
                            ensemble_confidence=ml_confidence,
                            regime=str(regime)
                        )
                    except Exception as e:
                        self.logger.debug(f"Failed to record prediction: {e}")

                # Execute trade
                success, msg, position = executor.open_position(
                    symbol=symbol_with_suffix,
                    direction=sig.action,
                    size=position_size,
                    entry_price=current_price,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    signal_info={
                        "confidence": sig.confidence,
                        "strategies": sig.strategies_agreeing,
                        "primary": sig.primary_strategy,
                        "position_scalar": position_scalar,  # Track filter scaling
                    },
                    comment=sig.entry_reason
                )

                if success:
                    self.total_trades += 1
                    dec = get_price_decimals(symbol_with_suffix)
                    scalar_info = f" (scaled {position_scalar:.2f})" if position_scalar < 1.0 else ""
                    self.logger.info(
                        f"[{name}] TRADE OPENED: {sig.action.upper()} {symbol_with_suffix} "
                        f"size={position_size:.4f}{scalar_info} @ {current_price:.{dec}f} "
                        f"SL={stop_loss:.{dec}f} TP={take_profit:.{dec}f}"
                    )
                    # Send Telegram notification
                    self.telegram.send_trade_opened(
                        name, symbol_with_suffix, sig.action,
                        position_size, current_price, stop_loss, take_profit,
                        risk_amount=size_result.get('risk_amount', 0),
                        risk_pct=size_result.get('risk_pct', 0)
                    )

                    # Log signal for XGBoost training data
                    if SIGNAL_LOGGER_AVAILABLE and self.signal_logger and signal_features:
                        try:
                            import uuid
                            trade_id = f"{symbol_with_suffix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
                            spread_pct = (current_spread / tp_distance) if tp_distance > 0 else 0

                            self.signal_logger.log_entry(
                                symbol=symbol_with_suffix,
                                direction=sig.direction,
                                rsi=signal_features.get('rsi', 50),
                                zscore=signal_features.get('zscore', 0),
                                spread_pct=spread_pct,
                                atr_pct=signal_features.get('atr_pct', 0),
                                ema20_distance_pct=signal_features.get('ema20_distance_pct', 0),
                                ema50_distance_pct=signal_features.get('ema50_distance_pct', 0),
                                volume_ratio=signal_features.get('volume_ratio', 1),
                                momentum_10=signal_features.get('momentum_10', 0),
                                entry_price=current_price,
                                sl_price=stop_loss,
                                tp_price=take_profit,
                                trade_id=trade_id
                            )
                            # Store trade_id with position for outcome logging
                            if position:
                                position.trade_id = trade_id
                            self.logger.debug(f"[SIGNAL_LOG] Logged entry: {trade_id}")
                        except Exception as e:
                            self.logger.debug(f"[SIGNAL_LOG] Failed to log entry: {e}")
                else:
                    self.logger.warning(f"[{name}] Trade blocked: {msg}")

            except Exception as e:
                self.logger.error(f"[{name}] Execution error: {e}", exc_info=True)

    def _calculate_lots_from_risk(self, symbol: str, dollar_risk: float, entry_price: float, stop_price: float) -> float:
        """
        Calculate position size in LOTS to achieve target dollar risk.

        This is the CORRECT way to size positions:
        lots = dollar_risk / (pips_to_stop * pip_value_per_lot)

        Args:
            symbol: Trading symbol
            dollar_risk: Target dollar risk (e.g., $500 for 1% of $50k)
            entry_price: Entry price
            stop_price: Stop loss price

        Returns:
            Position size in lots
        """
        symbol_upper = symbol.upper().replace('.X', '').rstrip('.')
        stop_distance = abs(entry_price - stop_price)

        if stop_distance <= 0:
            return 0.01  # Minimum

        # Maximum lot sizes - allow proper risk-based sizing
        # $500 risk / (20 pips * $10/pip) = 2.5 lots is normal
        # Cap at 5 lots to prevent margin issues on $50k account
        MAX_FOREX_LOTS = 5.0   # Allow proper risk-based sizing
        MAX_METALS_LOTS = 1.0
        MAX_INDEX_LOTS = 5.0

        # JPY pairs (pip = 0.01)
        if symbol_upper.endswith('JPY') or 'JPY' in symbol_upper:
            pip_size = 0.01
            pips_to_stop = stop_distance / pip_size
            # Pip value per lot = 100,000 * 0.01 / rate = 1000 / rate
            pip_value_per_lot = 1000 / entry_price
            lots = dollar_risk / (pips_to_stop * pip_value_per_lot)
            lots = min(lots, MAX_FOREX_LOTS)
            return max(0.01, round(lots, 2))

        # USD quote pairs (EURUSD, GBPUSD, AUDUSD, NZDUSD) - pip value = $10/lot
        if symbol_upper.startswith(('EUR', 'GBP', 'AUD', 'NZD')) and 'USD' in symbol_upper:
            pip_size = 0.0001
            pips_to_stop = stop_distance / pip_size
            pip_value_per_lot = 10.0  # $10 per pip per standard lot
            lots = dollar_risk / (pips_to_stop * pip_value_per_lot)
            lots = min(lots, MAX_FOREX_LOTS)
            return max(0.01, round(lots, 2))

        # USD base pairs (USDCAD, USDCHF) - pip value varies with quote rate
        if symbol_upper.startswith('USD') and not symbol_upper.endswith('JPY'):
            pip_size = 0.0001
            pips_to_stop = stop_distance / pip_size
            # Pip value = 100,000 * 0.0001 / rate = 10 / rate
            pip_value_per_lot = 10.0 / entry_price
            lots = dollar_risk / (pips_to_stop * pip_value_per_lot)
            lots = min(lots, MAX_FOREX_LOTS)
            return max(0.01, round(lots, 2))

        # Cross pairs (EURGBP, GBPCHF, etc.) - approximate with $10/pip
        if any(ccy in symbol_upper for ccy in ['EUR', 'GBP', 'AUD', 'NZD', 'CAD', 'CHF']):
            pip_size = 0.0001
            pips_to_stop = stop_distance / pip_size
            pip_value_per_lot = 10.0  # Approximate
            lots = dollar_risk / (pips_to_stop * pip_value_per_lot)
            lots = min(lots, MAX_FOREX_LOTS)
            return max(0.01, round(lots, 2))

        # Gold (XAU) - $1 move per oz, 100 oz per lot
        if 'XAU' in symbol_upper:
            # For gold, stop_distance is in $ per oz
            # Risk per lot = stop_distance * 100
            risk_per_lot = stop_distance * 100
            lots = dollar_risk / risk_per_lot
            lots = min(lots, MAX_METALS_LOTS)
            return max(0.01, round(lots, 2))

        # Silver (XAG) - $1 move per oz, 5000 oz per lot
        if 'XAG' in symbol_upper:
            risk_per_lot = stop_distance * 5000
            lots = dollar_risk / risk_per_lot
            lots = min(lots, MAX_METALS_LOTS)
            return max(0.01, round(lots, 2))

        # Oil - $1 move per barrel, 100 barrels per lot
        if any(oil in symbol_upper for oil in ['USOIL', 'WTI', 'BRENT', 'OIL', 'XTI', 'XBR']):
            risk_per_lot = stop_distance * 100
            lots = dollar_risk / risk_per_lot
            lots = min(lots, MAX_METALS_LOTS)
            return max(0.01, round(lots, 2))

        # Indices - $1 per point per lot (approximate)
        if any(idx in symbol_upper for idx in ['NAS', 'SPX', 'US500', 'US30', 'UK100', 'DOW', 'USTEC']):
            risk_per_lot = stop_distance * 1.0  # $1 per point
            lots = dollar_risk / risk_per_lot
            lots = min(lots, MAX_INDEX_LOTS)
            return max(0.1, round(lots, 1))

        # Default: use forex-like calculation
        pip_size = 0.0001
        pips_to_stop = stop_distance / pip_size
        pip_value_per_lot = 10.0
        lots = dollar_risk / (pips_to_stop * pip_value_per_lot)
        return max(0.01, min(lots, MAX_FOREX_LOTS))

    def _normalize_size(self, symbol: str, raw_size: float, price: float) -> float:
        """
        DEPRECATED: Old position sizing function.
        Kept for backwards compatibility but should not be used.
        Use _calculate_lots_from_risk instead.
        """
        # This function had incorrect math - keeping minimal version
        symbol_upper = symbol.upper().replace('.X', '').rstrip('.')

        MAX_FOREX_LOTS = 5.0
        MAX_METALS_LOTS = 1.0

        # Simple fallback - just cap the raw_size as lots
        if 'XAU' in symbol_upper or 'XAG' in symbol_upper:
            return max(0.01, min(round(raw_size, 2), MAX_METALS_LOTS))

        return max(0.01, min(round(raw_size, 2), MAX_FOREX_LOTS))

    def _maybe_log_status(self):
        """Log status if interval has passed."""
        now = datetime.now()
        elapsed = (now - self.last_status_log).total_seconds()

        if elapsed >= STATUS_LOG_INTERVAL_SECONDS:
            self._log_status()
            self.last_status_log = now

    def _maybe_send_telegram_status(self):
        """Send Telegram status if interval has passed."""
        now = datetime.now()
        elapsed = (now - self.last_telegram_status).total_seconds()

        if elapsed >= TELEGRAM_STATUS_INTERVAL_SECONDS:
            states = {name: exec.get_account_state() for name, exec in self.executors.items()}
            runtime = str(now - self.start_time).split('.')[0]
            self.telegram.send_status(states, runtime)
            self.last_telegram_status = now

    def _log_status(self):
        """Log current account status."""
        self.logger.info("-" * 60)
        self.logger.info("  ACCOUNT STATUS")
        self.logger.info("-" * 60)

        total_equity = 0
        total_pnl = 0

        for name, executor in self.executors.items():
            state = executor.get_account_state()
            total_equity += state.equity
            total_pnl += state.realized_pnl + state.unrealized_pnl

            self.logger.info(
                f"  {name:12} | Equity: ${state.equity:>10,.2f} | "
                f"P&L: ${state.realized_pnl + state.unrealized_pnl:>+8,.2f} | "
                f"DD: {state.current_dd_pct:>5.2f}% | "
                f"Pos: {state.open_positions}"
            )

            # Compliance warning removed - was spamming Telegram at 4% DD

        self.logger.info("-" * 60)
        self.logger.info(
            f"  TOTAL        | Equity: ${total_equity:>10,.2f} | "
            f"P&L: ${total_pnl:>+8,.2f}"
        )
        self.logger.info(
            f"  Signals: {self.total_signals} (actionable) | "
            f"Neutral: {self.neutral_signals} | "
            f"Filtered: {self.filtered_signals} | "
            f"Trades: {self.total_trades} | "
            f"Runtime: {datetime.now() - self.start_time}"
        )
        # Log filter reasons if any
        if self.filter_reasons:
            filter_str = ", ".join(f"{k}:{v}" for k, v in self.filter_reasons.items())
            self.logger.info(f"  Filter breakdown: {filter_str}")
        self.logger.info("-" * 60)

    def _maybe_save_daily_report(self):
        """Save daily report at configured hour."""
        now = datetime.now()

        # Check if we've passed the report hour and haven't saved today
        if now.hour >= DAILY_REPORT_HOUR and now.date() > self.last_daily_report:
            self._save_daily_report()
            self.last_daily_report = now.date()

    def _maybe_save_state(self):
        """Periodically save state to prevent position loss on crash."""
        now = datetime.now()
        elapsed = (now - self.last_state_save).total_seconds()

        if elapsed >= STATE_SAVE_INTERVAL_SECONDS:
            for name, executor in self.executors.items():
                executor._save_state()
            self.last_state_save = now
            self.logger.debug(f"[STATE] Periodic state save completed for {len(self.executors)} accounts")

    def _save_daily_report(self):
        """Save daily trading report."""
        os.makedirs(LOGS_DIR, exist_ok=True)

        report = {
            "date": datetime.now().isoformat(),
            "runtime_hours": (datetime.now() - self.start_time).total_seconds() / 3600,
            "total_signals": self.total_signals,
            "neutral_signals": self.neutral_signals,
            "total_trades": self.total_trades,
            "accounts": {}
        }

        for name, executor in self.executors.items():
            state = executor.get_account_state()
            report["accounts"][name] = {
                "account_type": executor.account_type,
                "initial_balance": state.initial_balance,
                "balance": state.balance,
                "equity": state.equity,
                "realized_pnl": state.realized_pnl,
                "unrealized_pnl": state.unrealized_pnl,
                "total_pnl": state.realized_pnl + state.unrealized_pnl,
                "pnl_pct": ((state.equity - state.initial_balance) / state.initial_balance) * 100,
                "current_dd_pct": state.current_dd_pct,
                "max_dd_pct": state.max_dd_pct,
                "total_trades": state.total_trades,
                "win_rate": state.win_rate,
                "profit_factor": state.profit_factor,
                "open_positions": state.open_positions,
            }

        # Calculate totals
        total_initial = sum(r["initial_balance"] for r in report["accounts"].values())
        total_equity = sum(r["equity"] for r in report["accounts"].values())
        total_pnl = sum(r["total_pnl"] for r in report["accounts"].values())

        report["summary"] = {
            "total_initial_balance": total_initial,
            "total_equity": total_equity,
            "total_pnl": total_pnl,
            "total_pnl_pct": (total_pnl / total_initial) * 100 if total_initial > 0 else 0,
        }

        # Save report
        report_file = os.path.join(
            LOGS_DIR,
            f"daily_report_{datetime.now().strftime('%Y%m%d')}.json"
        )

        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        self.logger.info(f"[REPORT] Daily report saved: {report_file}")

    def _generate_final_report(self):
        """Generate and display final report."""
        self.logger.info("\n")
        self.logger.info("=" * 60)
        self.logger.info("  FINAL LIVE TRADING REPORT")
        self.logger.info("=" * 60)

        runtime = datetime.now() - self.start_time
        self.logger.info(f"  Start Time:     {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        self.logger.info(f"  End Time:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self.logger.info(f"  Runtime:        {runtime}")
        self.logger.info(f"  Total Signals:  {self.total_signals} (actionable)")
        self.logger.info(f"  Neutral Signals: {self.neutral_signals}")
        self.logger.info(f"  Filtered:       {self.filtered_signals}")
        self.logger.info(f"  Total Trades:   {self.total_trades}")

        # Log filter breakdown
        if self.filter_reasons:
            self.logger.info("\n  FILTER BREAKDOWN:")
            for reason, count in sorted(self.filter_reasons.items(), key=lambda x: -x[1]):
                self.logger.info(f"    {reason}: {count}")

        self.logger.info("=" * 60)

        total_initial = 0
        total_equity = 0
        total_realized = 0
        total_unrealized = 0

        # Build summary for Telegram
        summary = {
            "runtime": str(runtime).split('.')[0],
            "total_signals": self.total_signals,
            "total_trades": self.total_trades,
            "accounts": {},
            "total_pnl": 0,
        }

        for name, executor in self.executors.items():
            state = executor.get_account_state()

            total_initial += state.initial_balance
            total_equity += state.equity
            total_realized += state.realized_pnl
            total_unrealized += state.unrealized_pnl

            pnl = state.realized_pnl + state.unrealized_pnl
            pnl_pct = (pnl / state.initial_balance) * 100

            summary["accounts"][name] = {"total_pnl": pnl}

            self.logger.info(f"\n  [{name}] ({executor.account_type})")
            self.logger.info(f"  {'-' * 40}")
            self.logger.info(f"  Initial Balance:  ${state.initial_balance:>10,.2f}")
            self.logger.info(f"  Current Balance:  ${state.balance:>10,.2f}")
            self.logger.info(f"  Current Equity:   ${state.equity:>10,.2f}")
            self.logger.info(f"  Realized P&L:     ${state.realized_pnl:>+10,.2f}")
            self.logger.info(f"  Unrealized P&L:   ${state.unrealized_pnl:>+10,.2f}")
            self.logger.info(f"  Total P&L:        ${pnl:>+10,.2f} ({pnl_pct:+.2f}%)")
            self.logger.info(f"  Max Drawdown:     {state.max_dd_pct:>10.2f}%")
            self.logger.info(f"  Total Trades:     {state.total_trades:>10}")
            self.logger.info(f"  Win Rate:         {state.win_rate:>10.1f}%")
            self.logger.info(f"  Profit Factor:    {state.profit_factor:>10.2f}")
            self.logger.info(f"  Open Positions:   {state.open_positions:>10}")

            # Print trade history (last 5)
            history = executor.get_trade_history()
            if history:
                self.logger.info(f"\n  Recent Trades (last 5):")
                for trade in history[-5:]:
                    self.logger.info(
                        f"    {trade.symbol} {trade.direction.upper()} "
                        f"${trade.realized_pnl:+.2f} ({trade.status})"
                    )

        # Summary
        total_pnl = total_realized + total_unrealized
        total_pnl_pct = (total_pnl / total_initial) * 100 if total_initial > 0 else 0
        summary["total_pnl"] = total_pnl

        self.logger.info("\n" + "=" * 60)
        self.logger.info("  COMBINED SUMMARY")
        self.logger.info("=" * 60)
        self.logger.info(f"  Total Initial:    ${total_initial:>10,.2f}")
        self.logger.info(f"  Total Equity:     ${total_equity:>10,.2f}")
        self.logger.info(f"  Total P&L:        ${total_pnl:>+10,.2f} ({total_pnl_pct:+.2f}%)")
        self.logger.info(f"  Realized P&L:     ${total_realized:>+10,.2f}")
        self.logger.info(f"  Unrealized P&L:   ${total_unrealized:>+10,.2f}")
        self.logger.info("=" * 60)

        # Save final report
        self._save_daily_report()

        # Send Telegram shutdown notification
        self.telegram.send_shutdown(summary)

        # Stop continuous learner
        if CONTINUOUS_LEARNING_AVAILABLE and self.continuous_learner:
            self.logger.info("[LEARNING] Stopping continuous learner...")
            try:
                self.continuous_learner.stop()
                if self.experience_buffer:
                    exp_count = len(self.experience_buffer) if hasattr(self.experience_buffer, '__len__') else 'N/A'
                    self.logger.info(f"[LEARNING] Experiences recorded: {exp_count}")
            except Exception as e:
                self.logger.warning(f"[LEARNING] Shutdown error: {e}")

        # Disconnect MT5 if connected
        if self.mt5_connector:
            self.logger.info("[MT5] Disconnecting from MetaTrader 5...")
            self.mt5_connector.disconnect()

        self.logger.info("\n[END] Live trading session complete")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    """Main entry point."""
    print("\n" + "=" * 60)
    print("  SOVEREIGN V5 - LIVE TRADING")
    print("  Press Ctrl+C to stop")
    print("=" * 60 + "\n")

    runner = PaperTradingRunner()
    runner.run()


if __name__ == "__main__":
    main()
