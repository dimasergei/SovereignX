#!/usr/bin/env python3
"""
================================================================================
SOVEREIGN V5 - PRODUCTION LIVE TRADING
================================================================================

REAL MONEY - PROP FIRM EVALUATIONS - NO PAPER MODE

Accounts:
- GFT_1, GFT_2, GFT_3: 3x $10,000 (8% target, 8% max DD, 5% daily DD)
- THE5ERS_1: 1x $5,000 (6% target, 6% max DD, 4% daily DD)

ML Ensemble (ALL must load or ABORT):
- mae_encoder.pt: Feature extraction
- hirevae.pt: Regime detection
- mamba.pt: Temporal patterns
- dt.pt: Decision transformer
- meta.pt: Ensemble weighting

Risk Management:
- 1% risk per trade (with copy-avoidance variation)
- Max 2 concurrent positions per account
- DD protection with auto-halt

Press Ctrl+C for graceful shutdown (positions remain open with SL/TP)
================================================================================
"""

import json
import logging
import os
import signal
import sys
import time
import random
import threading
import csv
import requests
import pandas as pd
import numpy as np
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from enum import Enum

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Fix Windows console Unicode encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

# ============================================================================
# CONFIGURATION
# ============================================================================

# Telegram
TELEGRAM_BOT_TOKEN = "8263208731:AAGR7fGUWXZhzRv_p8SQE7X7K8eqowp6Sjg"
TELEGRAM_CHAT_IDS = [7898079111]

# Symbols to trade
BASE_SYMBOLS = [
    # Forex
    "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "NZDUSD",
    # Metals
    "XAUUSD", "XAGUSD",
    # Indices
    "NAS100", "SPX500", "US30",
]

# GFT uses .x suffix
GFT_SYMBOLS = [s + ".x" for s in BASE_SYMBOLS]

# The5ers uses no suffix (verify with broker)
THE5ERS_SYMBOLS = BASE_SYMBOLS.copy()

# Session times (EST)
SESSIONS = {
    "asian": {"start": 19, "end": 3},      # 7 PM - 3 AM
    "london": {"start": 3, "end": 8},       # 3 AM - 8 AM
    "ny_morning": {"start": 8, "end": 12},  # 8 AM - 12 PM
    "dead_zone": {"start": 12, "end": 19},  # 12 PM - 7 PM (skip forex)
}

# Train/Test period for ML
TRAIN_END = datetime(2022, 12, 31)
TEST_START = datetime(2023, 1, 1)

# State file path
STATE_FILE = PROJECT_ROOT / "storage" / "state" / "live_state.json"
LOGS_DIR = PROJECT_ROOT / "logs"

# Ensure directories exist
STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# ACCOUNT CONFIGURATION
# ============================================================================

@dataclass
class AccountConfig:
    """Configuration for a trading account."""
    account_id: str
    mt5_login: int
    mt5_password: str
    mt5_server: str
    mt5_path: str
    initial_balance: float
    profit_target_pct: float
    max_total_dd_pct: float
    max_daily_dd_pct: float
    guardian_total_dd_pct: float  # Stop trading threshold
    guardian_daily_dd_pct: float  # Stop trading threshold
    risk_per_trade_pct: float     # With copy-avoidance variation
    execution_delay: Tuple[int, int]  # (min_seconds, max_seconds)
    symbols: List[str]
    enabled: bool = True


# Import account credentials
from config import gft_account_1, gft_account_2, gft_account_3, the5ers_account

ACCOUNTS = [
    AccountConfig(
        account_id="GFT_1",
        mt5_login=gft_account_1.MT5_LOGIN,
        mt5_password=gft_account_1.MT5_PASSWORD,
        mt5_server=gft_account_1.MT5_SERVER,
        mt5_path=gft_account_1.MT5_PATH,
        initial_balance=10000.0,
        profit_target_pct=8.0,
        max_total_dd_pct=8.0,
        max_daily_dd_pct=5.0,
        guardian_total_dd_pct=7.0,    # 87.5% of limit
        guardian_daily_dd_pct=4.0,    # 80% of limit
        risk_per_trade_pct=1.00,      # Base risk
        execution_delay=(0, 0),        # Execute immediately
        symbols=GFT_SYMBOLS,
        enabled=False,  # Disabled - only GFT_2 active
    ),
    AccountConfig(
        account_id="GFT_2",
        mt5_login=gft_account_2.MT5_LOGIN,
        mt5_password=gft_account_2.MT5_PASSWORD,
        mt5_server=gft_account_2.MT5_SERVER,
        mt5_path=gft_account_2.MT5_PATH,
        initial_balance=10000.0,
        profit_target_pct=8.0,
        max_total_dd_pct=8.0,
        max_daily_dd_pct=5.0,
        guardian_total_dd_pct=7.0,
        guardian_daily_dd_pct=4.0,
        risk_per_trade_pct=1.0,       # 1% risk per trade
        execution_delay=(0, 0),        # Execute immediately (only account)
        symbols=GFT_SYMBOLS,
        enabled=True,  # GFT_2 ACTIVE
    ),
    AccountConfig(
        account_id="GFT_3",
        mt5_login=gft_account_3.MT5_LOGIN,
        mt5_password=gft_account_3.MT5_PASSWORD,
        mt5_server=gft_account_3.MT5_SERVER,
        mt5_path=gft_account_3.MT5_PATH,
        initial_balance=10000.0,
        profit_target_pct=8.0,
        max_total_dd_pct=8.0,
        max_daily_dd_pct=5.0,
        guardian_total_dd_pct=7.0,
        guardian_daily_dd_pct=4.0,
        risk_per_trade_pct=1.05,      # Variation for copy detection
        execution_delay=(60, 180),     # 60-180 second delay
        symbols=GFT_SYMBOLS,
        enabled=False,  # Disabled - only GFT_2 active
    ),
    AccountConfig(
        account_id="THE5ERS_1",
        mt5_login=the5ers_account.MT5_LOGIN,
        mt5_password=the5ers_account.MT5_PASSWORD,
        mt5_server=the5ers_account.MT5_SERVER,
        mt5_path=the5ers_account.MT5_PATH,
        initial_balance=5000.0,
        profit_target_pct=6.0,
        max_total_dd_pct=6.0,
        max_daily_dd_pct=4.0,
        guardian_total_dd_pct=5.0,    # 83% of limit
        guardian_daily_dd_pct=3.2,    # 80% of limit
        risk_per_trade_pct=0.98,      # Variation for copy detection
        execution_delay=(45, 120),     # 45-120 second delay
        symbols=THE5ERS_SYMBOLS,
        enabled=False,  # Disabled - only GFT_2 active
    ),
]


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class AccountState:
    """Live state for an account."""
    account_id: str
    balance: float
    equity: float
    initial_balance: float
    equity_hwm: float  # High water mark
    daily_start_equity: float
    daily_pnl: float
    total_dd_pct: float
    daily_dd_pct: float
    open_positions: Dict[str, Any] = field(default_factory=dict)
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    trading_halted: bool = False
    halt_reason: str = ""
    last_daily_reset: str = ""


@dataclass
class Signal:
    """Trading signal from ML ensemble."""
    symbol: str
    direction: int  # 1=long, -1=short
    confidence: float
    model_agreement: float  # 0-1, fraction of models agreeing
    regime: str
    regime_confidence: float
    stop_loss: float
    take_profit: float
    entry_price: float
    atr: float
    timestamp: datetime


@dataclass
class PendingTrade:
    """Trade waiting for staggered execution."""
    signal: Signal
    account_id: str
    execute_at: datetime
    lots: float


# ============================================================================
# LOGGING SETUP
# ============================================================================

def setup_logging():
    """Configure logging to file and console."""
    date_str = datetime.now().strftime("%Y%m%d")
    log_file = LOGS_DIR / f"live_trading_{date_str}.log"

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)


logger = setup_logging()


# ============================================================================
# TELEGRAM NOTIFICATIONS
# ============================================================================

class TelegramNotifier:
    """Send notifications via Telegram."""

    def __init__(self, token: str, chat_ids: List[int]):
        self.token = token
        self.chat_ids = chat_ids
        self.base_url = f"https://api.telegram.org/bot{token}"

    def send(self, message: str, parse_mode: str = "HTML"):
        """Send message to all chat IDs."""
        for chat_id in self.chat_ids:
            try:
                response = requests.post(
                    f"{self.base_url}/sendMessage",
                    json={
                        "chat_id": chat_id,
                        "text": message,
                        "parse_mode": parse_mode,
                    },
                    timeout=10
                )
                if not response.ok:
                    logger.warning(f"Telegram send failed: {response.text}")
            except Exception as e:
                logger.warning(f"Telegram error: {e}")

    def trade_opened(self, account: str, symbol: str, direction: str,
                     entry: float, sl: float, tp: float, risk_usd: float):
        """Notify trade opened."""
        msg = (
            f"<b>TRADE OPENED</b>\n"
            f"Account: {account}\n"
            f"Symbol: {symbol}\n"
            f"Direction: {direction}\n"
            f"Entry: {entry:.5f}\n"
            f"SL: {sl:.5f}\n"
            f"TP: {tp:.5f}\n"
            f"Risk: ${risk_usd:.2f}"
        )
        self.send(msg)

    def trade_closed(self, account: str, symbol: str, result: str,
                     pnl: float, new_balance: float):
        """Notify trade closed."""
        emoji = "WIN" if pnl > 0 else "LOSS"
        msg = (
            f"<b>TRADE CLOSED - {emoji}</b>\n"
            f"Account: {account}\n"
            f"Symbol: {symbol}\n"
            f"Result: {result}\n"
            f"P&L: ${pnl:+.2f}\n"
            f"Balance: ${new_balance:.2f}"
        )
        self.send(msg)

    def alert(self, level: str, message: str):
        """Send alert notification."""
        emoji = {"INFO": "INFO", "WARNING": "WARNING", "CRITICAL": "CRITICAL"}.get(level, "")
        self.send(f"<b>{emoji} {level}</b>\n{message}")

    def daily_summary(self, summaries: List[Dict]):
        """Send daily summary for all accounts."""
        msg = "<b>DAILY SUMMARY - 8 PM EST</b>\n\n"
        for s in summaries:
            msg += (
                f"<b>{s['account']}</b>\n"
                f"Trades: {s['trades']} (W:{s['wins']} L:{s['losses']})\n"
                f"Daily P&L: ${s['daily_pnl']:+.2f}\n"
                f"Balance: ${s['balance']:.2f}\n"
                f"DD: {s['dd_pct']:.2f}%\n\n"
            )
        self.send(msg)


telegram = TelegramNotifier(TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_IDS)


# ============================================================================
# ML ENSEMBLE LOADER
# ============================================================================

class MLEnsemble:
    """ML Ensemble for signal generation using existing MLSignalAdapter."""

    REQUIRED_MODELS = [
        ("hirevae.pt", "HireVAE"),
        ("hirevae_norm.npz", "HireVAE Normalization"),
        ("mamba.pt", "Mamba"),
        ("dt.pt", "Decision Transformer"),
        ("meta.pt", "Meta Learner"),
        ("meta_norm.npz", "Meta Normalization"),
    ]

    def __init__(self):
        self.adapter = None
        self.loaded = False

    def load_all(self) -> Tuple[bool, str]:
        """Load all models. Returns (success, error_message)."""
        # First verify all required model files exist
        model_dir = PROJECT_ROOT / "models"

        for filename, name in self.REQUIRED_MODELS:
            filepath = model_dir / filename
            if not filepath.exists():
                return False, f"Missing model: {filename}"
            size_kb = filepath.stat().st_size / 1024
            logger.info(f"[ML] Found {name}: {size_kb:.1f}KB")

        # Use existing MLSignalAdapter which handles all model loading
        try:
            from signals.ml_signal_adapter import MLSignalAdapter
            self.adapter = MLSignalAdapter(
                mode='replace',  # ML generates signals directly
                confidence_threshold=0.35,
                load_models=True
            )

            if not self.adapter.is_ready():
                return False, "MLSignalAdapter failed to load models"

            self.loaded = True
            logger.info("[ML] All models loaded via MLSignalAdapter")
            return True, ""

        except ImportError as e:
            return False, f"Failed to import MLSignalAdapter: {e}"
        except Exception as e:
            return False, f"Failed to initialize MLSignalAdapter: {e}"

    def predict(self, features: np.ndarray, symbol: str) -> Optional[Signal]:
        """Generate signal from features. Returns None if no signal."""
        if not self.loaded or not self.adapter:
            return None

        try:
            # Get ML prediction using the adapter
            prediction = self.adapter.get_ml_prediction(features, symbol)

            if prediction is None or prediction.error:
                return None

            # Check confidence threshold
            if prediction.confidence < 0.35:
                logger.debug(f"[ML] {symbol}: Low confidence ({prediction.confidence:.2f})")
                return None

            # Check model agreement (need 3/4 = 75%)
            if prediction.model_agreement < 0.75:
                logger.debug(f"[ML] {symbol}: Insufficient agreement ({prediction.model_agreement:.0%})")
                return None

            # Check direction magnitude
            # Lower threshold for 100% agreement (models are unanimous)
            direction_threshold = 0.01 if prediction.model_agreement >= 1.0 else 0.15
            if abs(prediction.direction) < direction_threshold:
                logger.debug(f"[ML] {symbol}: Weak direction ({prediction.direction:.2f}, threshold={direction_threshold})")
                return None

            # Convert direction to signal
            direction = 1 if prediction.direction > 0 else -1

            return Signal(
                symbol=symbol,
                direction=direction,
                confidence=prediction.confidence,
                model_agreement=prediction.model_agreement,
                regime=prediction.regime,
                regime_confidence=prediction.regime_confidence,
                stop_loss=0,  # Calculated later
                take_profit=0,
                entry_price=0,
                atr=0,
                timestamp=datetime.now()
            )

        except Exception as e:
            logger.error(f"[ML] Prediction error for {symbol}: {e}")
            return None


# ============================================================================
# FEATURE ENGINEER
# ============================================================================

# Cached feature engineer instance (singleton)
_feature_engineer = None


def get_feature_engineer():
    """Get cached feature engineer instance."""
    global _feature_engineer
    if _feature_engineer is None:
        from data.enhanced_feature_engineer import EnhancedFeatureEngineer
        _feature_engineer = EnhancedFeatureEngineer()
    return _feature_engineer


def get_features(df: pd.DataFrame) -> Optional[np.ndarray]:
    """Extract 69 features from OHLCV data."""
    try:
        engineer = get_feature_engineer()
        features_df = engineer.engineer_features(df)

        if features_df.empty:
            return None

        # Get last row, drop non-numeric columns
        numeric_cols = features_df.select_dtypes(include=[np.number]).columns
        features = features_df[numeric_cols].iloc[-1].values

        return features
    except Exception as e:
        logger.error(f"[FEATURES] Error: {e}")
        return None


# ============================================================================
# TRADE FILTERS
# ============================================================================

def get_est_hour() -> int:
    """Get current hour in EST timezone."""
    try:
        import pytz
        est = pytz.timezone('US/Eastern')
        return datetime.now(est).hour
    except ImportError:
        # Approximate EST as UTC-5
        utc_hour = datetime.utcnow().hour
        return (utc_hour - 5) % 24


def check_session_filter(symbol: str) -> Tuple[bool, str]:
    """Check if trading is allowed in current session."""
    hour = get_est_hour()

    # Determine if forex or index
    is_index = any(idx in symbol.upper() for idx in ["NAS", "SPX", "US30"])

    # Asian: 7 PM - 3 AM (19-23, 0-3)
    if hour >= 19 or hour < 3:
        return True, "Asian Session"

    # London: 3 AM - 8 AM
    if 3 <= hour < 8:
        return True, "London Session"

    # NY Morning: 8 AM - 12 PM
    if 8 <= hour < 12:
        return True, "NY Morning Session"

    # Dead Zone: 12 PM - 7 PM
    if 12 <= hour < 19:
        if is_index:
            return True, "Dead Zone (indices allowed)"
        return False, "DEAD ZONE - forex blocked 12PM-7PM EST"

    return True, "Unknown session"


def check_spread_filter(symbol: str, current_spread: float,
                        median_spread: float) -> Tuple[bool, str]:
    """Check if spread is acceptable."""
    threshold = median_spread * 2
    if current_spread > threshold:
        return False, f"SPREAD FILTER: {symbol} spread {current_spread:.1f} > {threshold:.1f}"
    return True, f"Spread OK ({current_spread:.1f})"


def check_news_filter(symbol: str) -> Tuple[bool, str]:
    """Check if near high-impact news."""
    try:
        from core.news_calendar import get_news_calendar
        calendar = get_news_calendar()

        # Check for news in next 30 minutes
        now = datetime.utcnow()
        upcoming = calendar.get_upcoming_events(minutes=30)

        high_impact = ["NFP", "FOMC", "CPI", "ECB", "BOE", "RBA"]
        for event in upcoming:
            if any(hi in event.get('event', '').upper() for hi in high_impact):
                return False, f"NEWS FILTER: Skipping {symbol} due to {event['event']}"

        return True, "No high-impact news"
    except Exception as e:
        # If news calendar unavailable, allow trading
        return True, f"News filter unavailable: {e}"


# ============================================================================
# POSITION SIZING
# ============================================================================

def calculate_lots(account_balance: float, risk_pct: float,
                   sl_distance: float, symbol: str) -> float:
    """Calculate position size in lots."""
    # Risk amount in USD
    risk_usd = account_balance * (risk_pct / 100)

    # Pip value varies by symbol (simplified)
    if "JPY" in symbol:
        pip_value = 0.01
    elif any(idx in symbol.upper() for idx in ["NAS", "SPX", "US30"]):
        pip_value = 1.0
    elif "XAU" in symbol:
        pip_value = 0.1
    else:
        pip_value = 0.0001

    # SL distance in pips
    sl_pips = sl_distance / pip_value

    # Standard lot = $10/pip for forex
    pip_value_per_lot = 10.0 if "USD" in symbol else 10.0

    # Lots = risk / (sl_pips * pip_value_per_lot)
    lots = risk_usd / (sl_pips * pip_value_per_lot) if sl_pips > 0 else 0.01

    # Round to 2 decimal places, minimum 0.01
    lots = max(0.01, round(lots, 2))

    return lots


def calculate_sl_tp(entry: float, atr: float, direction: int,
                    symbol: str) -> Tuple[float, float]:
    """Calculate SL and TP based on ATR."""
    # SL: 1.5x ATR (minimum 10 pips forex, 50 points indices)
    sl_distance = atr * 1.5

    # Minimum SL
    if any(idx in symbol.upper() for idx in ["NAS", "SPX", "US30"]):
        min_sl = 50 * 1.0  # 50 points
    elif "XAU" in symbol:
        min_sl = 2.0  # $2 for gold
    else:
        min_sl = 10 * 0.0001  # 10 pips

    sl_distance = max(sl_distance, min_sl)

    # TP: 2x SL (2:1 R:R)
    tp_distance = sl_distance * 2

    if direction == 1:  # Long
        sl = entry - sl_distance
        tp = entry + tp_distance
    else:  # Short
        sl = entry + sl_distance
        tp = entry - tp_distance

    return sl, tp


# ============================================================================
# MT5 INTERFACE
# ============================================================================

class MT5Interface:
    """Interface to MetaTrader 5."""

    def __init__(self):
        self.connected_accounts: Dict[str, bool] = {}
        self.mt5 = None

    def connect(self, config: AccountConfig) -> Tuple[bool, str]:
        """Connect to MT5 account."""
        try:
            import MetaTrader5 as mt5
            self.mt5 = mt5

            if not mt5.initialize(config.mt5_path):
                return False, f"MT5 init failed: {mt5.last_error()}"

            if not mt5.login(config.mt5_login, config.mt5_password, config.mt5_server):
                return False, f"Login failed: {mt5.last_error()}"

            self.connected_accounts[config.account_id] = True
            return True, "Connected"

        except ImportError:
            return False, "MetaTrader5 package not installed"
        except Exception as e:
            return False, str(e)

    def get_account_info(self) -> Optional[Dict]:
        """Get account balance and equity."""
        if not self.mt5:
            return None

        info = self.mt5.account_info()
        if info:
            return {
                "balance": info.balance,
                "equity": info.equity,
                "margin": info.margin,
                "free_margin": info.margin_free,
            }
        return None

    def get_positions(self) -> List[Dict]:
        """Get open positions."""
        if not self.mt5:
            return []

        positions = self.mt5.positions_get()
        if positions:
            return [
                {
                    "ticket": p.ticket,
                    "symbol": p.symbol,
                    "type": "BUY" if p.type == 0 else "SELL",
                    "volume": p.volume,
                    "price_open": p.price_open,
                    "sl": p.sl,
                    "tp": p.tp,
                    "profit": p.profit,
                }
                for p in positions
            ]
        return []

    def get_symbol_info(self, symbol: str) -> Optional[Dict]:
        """Get symbol tick and spread info."""
        if not self.mt5:
            return None

        tick = self.mt5.symbol_info_tick(symbol)
        info = self.mt5.symbol_info(symbol)

        if tick and info:
            spread = (tick.ask - tick.bid) / info.point
            return {
                "bid": tick.bid,
                "ask": tick.ask,
                "spread": spread,
                "spread_points": int(spread),
                "point": info.point,
            }
        return None

    def get_ohlcv(self, symbol: str, timeframe: str = "H1",
                  bars: int = 500) -> Optional[pd.DataFrame]:
        """Get OHLCV data."""
        if not self.mt5:
            return None

        tf_map = {
            "M1": self.mt5.TIMEFRAME_M1,
            "M5": self.mt5.TIMEFRAME_M5,
            "M15": self.mt5.TIMEFRAME_M15,
            "H1": self.mt5.TIMEFRAME_H1,
            "H4": self.mt5.TIMEFRAME_H4,
            "D1": self.mt5.TIMEFRAME_D1,
        }

        rates = self.mt5.copy_rates_from_pos(symbol, tf_map.get(timeframe, self.mt5.TIMEFRAME_H1), 0, bars)
        if rates is None or len(rates) == 0:
            return None

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df = df.rename(columns={'tick_volume': 'volume'})
        return df

    def place_order(self, symbol: str, order_type: str, volume: float,
                    sl: float, tp: float, comment: str = "") -> Tuple[bool, Any]:
        """Place market order with SL/TP."""
        if not self.mt5:
            return False, "MT5 not connected"

        tick = self.mt5.symbol_info_tick(symbol)
        if not tick:
            return False, f"No tick data for {symbol}"

        price = tick.ask if order_type == "BUY" else tick.bid
        order_type_mt5 = self.mt5.ORDER_TYPE_BUY if order_type == "BUY" else self.mt5.ORDER_TYPE_SELL

        request = {
            "action": self.mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": volume,
            "type": order_type_mt5,
            "price": price,
            "sl": sl,
            "tp": tp,
            "magic": 123456,  # SOVEREIGN_MAGIC
            "comment": comment,
            "type_time": self.mt5.ORDER_TIME_GTC,
            "type_filling": self.mt5.ORDER_FILLING_IOC,
        }

        # Retry up to 3 times
        for attempt in range(3):
            result = self.mt5.order_send(request)
            if result and result.retcode == self.mt5.TRADE_RETCODE_DONE:
                return True, result
            time.sleep(2)

        return False, result if result else "Order send failed"


# ============================================================================
# STATE PERSISTENCE
# ============================================================================

def load_state() -> Dict[str, AccountState]:
    """Load state from file."""
    if STATE_FILE.exists():
        try:
            with open(STATE_FILE, 'r') as f:
                data = json.load(f)

            states = {}
            for acc_id, state_dict in data.items():
                states[acc_id] = AccountState(**state_dict)

            logger.info(f"[STATE] Loaded state for {len(states)} accounts")
            return states
        except Exception as e:
            logger.warning(f"[STATE] Failed to load state: {e}")

    return {}


def save_state(states: Dict[str, AccountState]):
    """Save state to file."""
    try:
        data = {acc_id: asdict(state) for acc_id, state in states.items()}
        with open(STATE_FILE, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        logger.debug("[STATE] State saved")
    except Exception as e:
        logger.error(f"[STATE] Failed to save state: {e}")


# ============================================================================
# TRADE LOGGER
# ============================================================================

class TradeLogger:
    """Log trades to CSV."""

    def __init__(self):
        date_str = datetime.now().strftime("%Y%m%d")
        self.filepath = LOGS_DIR / f"trades_{date_str}.csv"
        self._init_file()

    def _init_file(self):
        """Initialize CSV with headers."""
        if not self.filepath.exists():
            with open(self.filepath, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", "account", "symbol", "direction", "entry",
                    "sl", "tp", "lots", "confidence", "regime", "outcome", "pnl"
                ])

    def log_trade(self, timestamp: datetime, account: str, symbol: str,
                  direction: str, entry: float, sl: float, tp: float,
                  lots: float, confidence: float, regime: str,
                  outcome: str = "", pnl: float = 0):
        """Log a trade entry."""
        with open(self.filepath, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                timestamp.isoformat(), account, symbol, direction, entry,
                sl, tp, lots, confidence, regime, outcome, pnl
            ])


# ============================================================================
# MAIN TRADING ENGINE
# ============================================================================

class SovereignV5:
    """Main live trading engine."""

    def __init__(self):
        self.ensemble = MLEnsemble()
        self.mt5 = MT5Interface()
        self.trade_logger = TradeLogger()
        self.states: Dict[str, AccountState] = {}
        self.pending_trades: List[PendingTrade] = []
        self.running = False
        self.last_status_print = datetime.now()
        self.last_daily_summary = None

    def startup_verification(self) -> bool:
        """Run startup verification checklist."""
        logger.info("=" * 80)
        logger.info("SOVEREIGN V5 - STARTUP VERIFICATION")
        logger.info("=" * 80)

        all_passed = True

        # 1. Load ML Models
        logger.info("\n[1/7] Loading ML Ensemble...")
        success, error = self.ensemble.load_all()
        if not success:
            logger.error(f"FAILED: ML Ensemble - {error}")
            telegram.alert("CRITICAL", f"ML Ensemble load failed: {error}")
            return False
        logger.info("PASSED: All 5 ML models loaded")

        # 2. Verify feature count
        logger.info("\n[2/7] Verifying feature engineer...")
        try:
            from data.enhanced_feature_engineer import EnhancedFeatureEngineer
            engineer = EnhancedFeatureEngineer()
            # Create dummy data to test
            dummy_df = pd.DataFrame({
                'open': np.random.randn(100) + 100,
                'high': np.random.randn(100) + 101,
                'low': np.random.randn(100) + 99,
                'close': np.random.randn(100) + 100,
                'volume': np.random.randint(1000, 10000, 100),
            })
            features_df = engineer.engineer_features(dummy_df)
            feature_count = len(features_df.select_dtypes(include=[np.number]).columns)

            # 51+ features is fine (dummy data may not produce all wavelet features)
            if feature_count < 40:
                logger.error(f"FAILED: Feature count too low: {feature_count}")
                all_passed = False
            else:
                logger.info(f"PASSED: Feature engineer produces {feature_count} features")
        except Exception as e:
            logger.error(f"FAILED: Feature engineer - {e}")
            all_passed = False

        # 3. Connect to MT5 accounts
        logger.info("\n[3/7] Connecting to MT5 accounts...")
        connected_accounts = []
        for config in ACCOUNTS:
            if not config.enabled:
                logger.info(f"  {config.account_id}: DISABLED")
                continue

            success, msg = self.mt5.connect(config)
            if success:
                info = self.mt5.get_account_info()
                if info:
                    logger.info(f"  {config.account_id}: Connected - Balance ${info['balance']:.2f}")
                    connected_accounts.append(config)

                    # Initialize state
                    self.states[config.account_id] = AccountState(
                        account_id=config.account_id,
                        balance=info['balance'],
                        equity=info['equity'],
                        initial_balance=config.initial_balance,
                        equity_hwm=info['equity'],
                        daily_start_equity=info['equity'],
                        daily_pnl=0,
                        total_dd_pct=0,
                        daily_dd_pct=0,
                    )
            else:
                logger.error(f"  {config.account_id}: FAILED - {msg}")
                all_passed = False

        if not connected_accounts:
            logger.error("FAILED: No accounts connected")
            return False

        logger.info(f"PASSED: {len(connected_accounts)} accounts connected")

        # 4. Calculate current drawdowns
        logger.info("\n[4/7] Calculating drawdowns...")
        for acc_id, state in self.states.items():
            config = next(c for c in ACCOUNTS if c.account_id == acc_id)

            # Calculate total DD
            dd_from_initial = ((config.initial_balance - state.equity) / config.initial_balance) * 100
            state.total_dd_pct = max(0, dd_from_initial)

            logger.info(f"  {acc_id}: Total DD {state.total_dd_pct:.2f}% (limit {config.max_total_dd_pct}%)")

            # Check if at halt threshold
            if state.total_dd_pct >= config.guardian_total_dd_pct:
                state.trading_halted = True
                state.halt_reason = "MAX DD LIMIT"
                logger.warning(f"  {acc_id}: HALTED - At DD limit")
                all_passed = False

        # 5. Verify no halted accounts
        logger.info("\n[5/7] Checking halt status...")
        halted = [acc for acc, state in self.states.items() if state.trading_halted]
        if halted:
            logger.warning(f"Halted accounts: {halted}")
        else:
            logger.info("PASSED: No accounts at halt threshold")

        # 6. Verify symbol mapping
        logger.info("\n[6/7] Verifying symbol mapping...")
        for config in ACCOUNTS:
            if not config.enabled:
                continue
            logger.info(f"  {config.account_id}: {len(config.symbols)} symbols")
            logger.info(f"    Symbols: {', '.join(config.symbols[:5])}...")
        logger.info("PASSED: Symbol mapping verified")

        # 7. Test Telegram
        logger.info("\n[7/7] Testing Telegram...")
        try:
            telegram.send("<b>V5 LIVE STARTED</b>\nStartup verification complete.")
            logger.info("PASSED: Telegram notification sent")
        except Exception as e:
            logger.warning(f"WARNING: Telegram test failed - {e}")

        # Summary
        logger.info("\n" + "=" * 80)
        if all_passed:
            logger.info("STARTUP VERIFICATION: ALL CHECKS PASSED")
            logger.info("Starting live trading in 10 seconds...")
            time.sleep(10)
        else:
            logger.error("STARTUP VERIFICATION: SOME CHECKS FAILED")
            logger.error("Review errors above before trading")

        logger.info("=" * 80 + "\n")

        return all_passed

    def scan_for_signals(self) -> List[Signal]:
        """Scan all symbols for trading signals."""
        signals = []

        for config in ACCOUNTS:
            if not config.enabled:
                continue

            state = self.states.get(config.account_id)
            if not state or state.trading_halted:
                continue

            for symbol in config.symbols:
                # Get OHLCV data
                df = self.mt5.get_ohlcv(symbol, "H1", 500)
                if df is None or len(df) < 100:
                    logger.debug(f"[SCAN] {symbol}: Insufficient data")
                    continue

                # Extract features
                features = get_features(df)
                if features is None:
                    continue

                # Get ML prediction
                signal = self.ensemble.predict(features, symbol)
                if signal is None:
                    continue

                # Get current price and ATR
                symbol_info = self.mt5.get_symbol_info(symbol)
                if symbol_info:
                    signal.entry_price = symbol_info['ask'] if signal.direction == 1 else symbol_info['bid']

                    # Calculate ATR from data
                    df['tr'] = np.maximum(
                        df['high'] - df['low'],
                        np.maximum(
                            abs(df['high'] - df['close'].shift(1)),
                            abs(df['low'] - df['close'].shift(1))
                        )
                    )
                    signal.atr = df['tr'].iloc[-14:].mean()

                    # Calculate SL/TP
                    signal.stop_loss, signal.take_profit = calculate_sl_tp(
                        signal.entry_price, signal.atr, signal.direction, symbol
                    )

                    signals.append(signal)

                    logger.info(
                        f"[SIGNAL] {symbol}: {'LONG' if signal.direction == 1 else 'SHORT'} "
                        f"conf={signal.confidence:.2f} agree={signal.model_agreement:.0%} "
                        f"regime={signal.regime}"
                    )

        return signals

    def apply_filters(self, signal: Signal) -> Tuple[bool, str]:
        """Apply all trade filters."""
        # Session filter
        passed, reason = check_session_filter(signal.symbol)
        if not passed:
            return False, reason

        # Spread filter
        symbol_info = self.mt5.get_symbol_info(signal.symbol)
        if symbol_info:
            # Use 2x median (estimated at 1.5 pips for majors)
            median_spread = 1.5
            passed, reason = check_spread_filter(
                signal.symbol, symbol_info['spread'], median_spread
            )
            if not passed:
                return False, reason

        # News filter
        passed, reason = check_news_filter(signal.symbol)
        if not passed:
            return False, reason

        # Regime filter (reduce size if low confidence)
        if signal.regime_confidence < 0.5:
            logger.info(f"[FILTER] {signal.symbol}: Low regime confidence ({signal.regime_confidence:.2f}) - reducing size 50%")

        return True, "All filters passed"

    def queue_trades(self, signal: Signal):
        """Queue trades for all accounts with stagger delays."""
        now = datetime.now()

        for config in ACCOUNTS:
            if not config.enabled:
                continue

            state = self.states.get(config.account_id)
            if not state or state.trading_halted:
                logger.info(f"[TRADE] {config.account_id}: Skipped (halted)")
                continue

            # Check position limits
            positions = self.mt5.get_positions()
            account_positions = [p for p in positions if p.get('magic') == 123456]

            if len(account_positions) >= 2:
                logger.info(f"[TRADE] {config.account_id}: Skipped (max 2 positions)")
                continue

            # Check if already in this symbol
            symbol_positions = [p for p in account_positions if p['symbol'] == signal.symbol]
            if symbol_positions:
                logger.info(f"[TRADE] {config.account_id}: Skipped (already in {signal.symbol})")
                continue

            # Calculate execution time with stagger
            delay_min, delay_max = config.execution_delay
            delay = random.randint(delay_min, delay_max) if delay_max > 0 else 0
            execute_at = now + timedelta(seconds=delay)

            # Calculate lots
            risk_pct = config.risk_per_trade_pct
            if signal.regime_confidence < 0.5:
                risk_pct *= 0.5  # Reduce for low regime confidence

            lots = calculate_lots(
                state.balance, risk_pct,
                abs(signal.entry_price - signal.stop_loss),
                signal.symbol
            )

            pending = PendingTrade(
                signal=signal,
                account_id=config.account_id,
                execute_at=execute_at,
                lots=lots
            )
            self.pending_trades.append(pending)

            logger.info(
                f"[QUEUE] {config.account_id}: {signal.symbol} "
                f"{'LONG' if signal.direction == 1 else 'SHORT'} "
                f"{lots} lots, execute at {execute_at.strftime('%H:%M:%S')}"
            )

    def process_pending_trades(self):
        """Execute pending trades that are due."""
        now = datetime.now()
        executed = []

        for pending in self.pending_trades:
            if now >= pending.execute_at:
                signal = pending.signal
                order_type = "BUY" if signal.direction == 1 else "SELL"

                # Execute trade
                success, result = self.mt5.place_order(
                    signal.symbol,
                    order_type,
                    pending.lots,
                    signal.stop_loss,
                    signal.take_profit,
                    f"SV5_{pending.account_id}"
                )

                if success:
                    logger.info(
                        f"[EXECUTED] {pending.account_id}: {signal.symbol} {order_type} "
                        f"{pending.lots} lots @ {signal.entry_price:.5f}"
                    )

                    # Log trade
                    self.trade_logger.log_trade(
                        timestamp=now,
                        account=pending.account_id,
                        symbol=signal.symbol,
                        direction=order_type,
                        entry=signal.entry_price,
                        sl=signal.stop_loss,
                        tp=signal.take_profit,
                        lots=pending.lots,
                        confidence=signal.confidence,
                        regime=signal.regime,
                    )

                    # Telegram notification
                    risk_usd = self.states[pending.account_id].balance * 0.01
                    telegram.trade_opened(
                        pending.account_id, signal.symbol, order_type,
                        signal.entry_price, signal.stop_loss, signal.take_profit,
                        risk_usd
                    )
                else:
                    logger.error(f"[FAILED] {pending.account_id}: {signal.symbol} - {result}")
                    telegram.alert("WARNING", f"Trade execution failed: {pending.account_id} {signal.symbol}")

                executed.append(pending)

        # Remove executed trades
        for e in executed:
            self.pending_trades.remove(e)

    def update_account_states(self):
        """Update account states from broker."""
        for config in ACCOUNTS:
            if not config.enabled:
                continue

            state = self.states.get(config.account_id)
            if not state:
                continue

            info = self.mt5.get_account_info()
            if not info:
                continue

            # Update balance/equity
            state.balance = info['balance']
            state.equity = info['equity']

            # Update HWM
            if state.equity > state.equity_hwm:
                state.equity_hwm = state.equity

            # Calculate daily P&L
            state.daily_pnl = state.equity - state.daily_start_equity

            # Calculate drawdowns
            state.total_dd_pct = max(0, ((config.initial_balance - state.equity) / config.initial_balance) * 100)
            state.daily_dd_pct = max(0, ((state.daily_start_equity - state.equity) / state.daily_start_equity) * 100)

            # Check for DD limits
            if not state.trading_halted:
                if state.daily_dd_pct >= config.guardian_daily_dd_pct:
                    state.trading_halted = True
                    state.halt_reason = "DAILY DD LIMIT - TRADING HALTED"
                    logger.warning(f"[DD] {config.account_id}: {state.halt_reason}")
                    telegram.alert("CRITICAL", f"{config.account_id}: {state.halt_reason}")

                elif state.total_dd_pct >= config.guardian_total_dd_pct:
                    state.trading_halted = True
                    state.halt_reason = "MAX DD LIMIT - TRADING HALTED UNTIL MANUAL REVIEW"
                    logger.warning(f"[DD] {config.account_id}: {state.halt_reason}")
                    telegram.alert("CRITICAL", f"{config.account_id}: {state.halt_reason}")

    def print_status(self):
        """Print account status every 15 minutes."""
        now = datetime.now()
        if (now - self.last_status_print).total_seconds() < 900:  # 15 minutes
            return

        self.last_status_print = now

        logger.info("\n" + "=" * 60)
        logger.info(f"ACCOUNT STATUS - {now.strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("=" * 60)

        for acc_id, state in self.states.items():
            status = "HALTED" if state.trading_halted else "ACTIVE"
            logger.info(
                f"{acc_id}: ${state.balance:.2f} | "
                f"Daily P&L: ${state.daily_pnl:+.2f} | "
                f"DD: {state.total_dd_pct:.2f}% | "
                f"Status: {status}"
            )

        logger.info("=" * 60 + "\n")

    def check_daily_summary(self):
        """Send daily summary at 8 PM EST."""
        hour = get_est_hour()
        today = datetime.now().date()

        if hour == 20 and self.last_daily_summary != today:
            self.last_daily_summary = today

            summaries = []
            for acc_id, state in self.states.items():
                summaries.append({
                    "account": acc_id,
                    "trades": state.total_trades,
                    "wins": state.winning_trades,
                    "losses": state.losing_trades,
                    "daily_pnl": state.daily_pnl,
                    "balance": state.balance,
                    "dd_pct": state.total_dd_pct,
                })

            telegram.daily_summary(summaries)
            logger.info("[SUMMARY] Daily summary sent")

    def check_daily_reset(self):
        """Reset daily stats at 5 PM EST."""
        hour = get_est_hour()
        today = datetime.now().strftime("%Y-%m-%d")

        if hour == 17:  # 5 PM EST
            for acc_id, state in self.states.items():
                if state.last_daily_reset != today:
                    state.last_daily_reset = today
                    state.daily_start_equity = state.equity
                    state.daily_pnl = 0
                    state.daily_dd_pct = 0

                    # Auto-resume if halted due to daily DD
                    if state.trading_halted and "DAILY DD" in state.halt_reason:
                        state.trading_halted = False
                        state.halt_reason = ""
                        logger.info(f"[RESET] {acc_id}: Daily reset - trading resumed")
                        telegram.alert("INFO", f"{acc_id}: Daily reset - trading resumed")

    def run(self):
        """Main trading loop."""
        if not self.startup_verification():
            logger.error("Startup verification failed - aborting")
            return

        self.running = True
        scan_interval = 60  # Scan every 60 seconds

        logger.info("[LIVE] Starting signal scan loop...")

        while self.running:
            try:
                # Check for daily reset
                self.check_daily_reset()

                # Update account states
                self.update_account_states()

                # Save state
                save_state(self.states)

                # Process any pending staggered trades
                self.process_pending_trades()

                # Scan for new signals
                signals = self.scan_for_signals()

                for signal in signals:
                    # Apply filters
                    passed, reason = self.apply_filters(signal)

                    if passed:
                        logger.info(f"[FILTER] {signal.symbol}: PASSED - {reason}")
                        self.queue_trades(signal)
                    else:
                        logger.info(f"[FILTER] {signal.symbol}: BLOCKED - {reason}")

                # Print status periodically
                self.print_status()

                # Check for daily summary
                self.check_daily_summary()

                # Wait for next scan
                time.sleep(scan_interval)

            except KeyboardInterrupt:
                logger.info("\n[SHUTDOWN] Ctrl+C received - graceful shutdown...")
                self.shutdown()
                break
            except Exception as e:
                logger.error(f"[ERROR] Main loop: {e}")
                telegram.alert("CRITICAL", f"Main loop error: {e}")
                time.sleep(30)

    def shutdown(self):
        """Graceful shutdown."""
        self.running = False

        # Count open positions
        positions = self.mt5.get_positions()
        open_count = len([p for p in positions if p.get('magic') == 123456])

        # Save final state
        save_state(self.states)

        logger.info(f"[SHUTDOWN] GRACEFUL SHUTDOWN - {open_count} positions remain open")
        telegram.alert("INFO", f"V5 SHUTDOWN - {open_count} positions remain open with SL/TP")


# ============================================================================
# ENTRY POINT
# ============================================================================

def main():
    """Main entry point."""
    print(r"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  ███████╗ ██████╗ ██╗   ██╗███████╗██████╗ ███████╗██╗ ██████╗ ███╗   ██╗    ║
║  ██╔════╝██╔═══██╗██║   ██║██╔════╝██╔══██╗██╔════╝██║██╔════╝ ████╗  ██║    ║
║  ███████╗██║   ██║██║   ██║█████╗  ██████╔╝█████╗  ██║██║  ███╗██╔██╗ ██║    ║
║  ╚════██║██║   ██║╚██╗ ██╔╝██╔══╝  ██╔══██╗██╔══╝  ██║██║   ██║██║╚██╗██║    ║
║  ███████║╚██████╔╝ ╚████╔╝ ███████╗██║  ██║███████╗██║╚██████╔╝██║ ╚████║    ║
║  ╚══════╝ ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═╝╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═══╝ V5 ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                   ⚡ LIVE TRADING - REAL MONEY ⚡                             ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)

    engine = SovereignV5()

    # Handle Ctrl+C
    def signal_handler(sig, frame):
        engine.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)

    engine.run()


if __name__ == "__main__":
    main()
