#!/usr/bin/env python3
"""
ICT Smart Money Concepts Trading Bot - Clean, Minimal Implementation.

Single strategy. Proven edge. No complexity.

Features:
- Pure ICT/TJR methodology
- M15 entries, H1/H4 bias
- Kill zone trading (London, NY)
- Asian range liquidity sweeps
- FVG/OB limit orders
- Prop firm compliant risk management
- Telegram notifications

Usage:
    python bots/ict_bot.py
"""

import os
import sys
import json
import logging
import signal
import argparse
import importlib
from datetime import datetime, time, date, timedelta
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import time as time_module

import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import MetaTrader5 as mt5
except ImportError:
    print("ERROR: MetaTrader5 not installed")
    sys.exit(1)

try:
    import requests
except ImportError:
    requests = None

# Config will be loaded dynamically based on command-line argument
cfg = None

# =============================================================================
# LOGGING SETUP
# =============================================================================

logger = None

def setup_logging():
    """Setup logging after config is loaded."""
    global logger
    os.makedirs(cfg.LOG_DIR, exist_ok=True)

    # Use EST/EDT (America/Toronto) for timestamps - user's local timezone
    try:
        from zoneinfo import ZoneInfo
        eastern = ZoneInfo('America/Toronto')
    except ImportError:
        import pytz
        eastern = pytz.timezone('America/Toronto')

    class EasternFormatter(logging.Formatter):
        def formatTime(self, record, datefmt=None):
            from datetime import timezone as tz
            dt = datetime.fromtimestamp(record.created, tz.utc).astimezone(eastern)
            if datefmt:
                return dt.strftime(datefmt)
            return dt.strftime('%Y-%m-%d %H:%M:%S') + ' EST'

    formatter = EasternFormatter('%(asctime)s | %(levelname)-8s | %(message)s')

    # Use UTC date for log filename (consistent file naming)
    from datetime import timezone
    utc_now = datetime.now(timezone.utc)

    file_handler = logging.FileHandler(f'{cfg.LOG_DIR}/ict_bot_{utc_now.strftime("%Y%m%d")}.log')
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logging.basicConfig(
        level=getattr(logging, cfg.LOG_LEVEL),
        handlers=[file_handler, stream_handler]
    )
    logger = logging.getLogger(__name__)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class AsianRange:
    high: float
    low: float
    date: date
    symbol: str
    range_pips: float

    @property
    def mid(self) -> float:
        return (self.high + self.low) / 2


@dataclass
class LiquidityLevel:
    price: float
    level_type: str  # 'BSL' or 'SSL'
    strength: int
    source: str
    swept: bool = False


@dataclass
class FairValueGap:
    top: float
    bottom: float
    direction: str
    index: int

    @property
    def mid(self) -> float:
        return (self.top + self.bottom) / 2


@dataclass
class PendingOrder:
    symbol: str
    ticket: int
    direction: str
    limit_price: float
    stop_loss: float
    take_profit: float
    entry_type: str
    kill_zone: str
    created_at: datetime
    expires_at: datetime
    confluence: List[str] = field(default_factory=list)


@dataclass
class Trade:
    symbol: str
    direction: str
    entry_price: float
    stop_loss: float
    take_profit: float
    outcome: str
    pnl_r: float
    pnl_pips: float
    timestamp: datetime
    kill_zone: str
    entry_type: str


# =============================================================================
# TELEGRAM NOTIFICATIONS
# =============================================================================

def send_telegram(message: str):
    """Send Telegram notification."""
    if not cfg.TELEGRAM_ENABLED or requests is None:
        return

    for chat_id in cfg.TELEGRAM_CHAT_IDS:
        try:
            url = f"https://api.telegram.org/bot{cfg.TELEGRAM_TOKEN}/sendMessage"
            payload = {"chat_id": chat_id, "text": message, "parse_mode": "HTML"}
            requests.post(url, json=payload, timeout=5)
        except Exception as e:
            logger.warning(f"Telegram failed: {e}")


# =============================================================================
# PRICE UTILITIES
# =============================================================================

def get_symbol_config(symbol: str) -> Dict:
    """Get symbol-specific configuration."""
    return cfg.SYMBOL_CONFIG.get(symbol, cfg.SYMBOL_CONFIG.get(symbol.replace('.x', ''), {
        'pip_value': 0.0001,
        'spread_pips': 2.0,
        'min_asian_range': 10,
        'max_asian_range': 50,
        'sweep_buffer': 5,
        'fvg_min_size': 3,
        'displacement_min': 10,
    }))


def price_to_pips(symbol: str, price_diff: float) -> float:
    """Convert price difference to pips."""
    config = get_symbol_config(symbol)
    return abs(price_diff) / config['pip_value']


def pips_to_price(symbol: str, pips: float) -> float:
    """Convert pips to price."""
    config = get_symbol_config(symbol)
    return pips * config['pip_value']


# =============================================================================
# ICT ANALYSIS FUNCTIONS
# =============================================================================

def find_swing_points(df: pd.DataFrame, lookback: int = 5) -> List[Dict]:
    """Find swing highs and lows."""
    swings = []
    half = lookback // 2

    if len(df) < lookback:
        return swings

    highs = df['high'].values
    lows = df['low'].values

    for i in range(half, len(df) - half):
        is_high = all(highs[i] >= highs[j] for j in range(i - half, i + half + 1) if j != i)
        is_low = all(lows[i] <= lows[j] for j in range(i - half, i + half + 1) if j != i)

        if is_high:
            swings.append({'price': highs[i], 'index': i, 'type': 'high'})
        if is_low:
            swings.append({'price': lows[i], 'index': i, 'type': 'low'})

    return sorted(swings, key=lambda x: x['index'])


def get_asian_range(df: pd.DataFrame, target_date: date, symbol: str) -> Optional[AsianRange]:
    """Get Asian session range for a specific date."""
    config = get_symbol_config(symbol)

    asian_df = df[
        (df.index.date == target_date) &
        (df.index.time >= cfg.ASIAN_SESSION['start']) &
        (df.index.time < cfg.ASIAN_SESSION['end'])
    ]

    if len(asian_df) < 5:
        return None

    high = asian_df['high'].max()
    low = asian_df['low'].min()
    range_pips = price_to_pips(symbol, high - low)

    if range_pips < config['min_asian_range'] or range_pips > config['max_asian_range']:
        return None

    return AsianRange(high=high, low=low, date=target_date, symbol=symbol, range_pips=range_pips)


def find_liquidity_levels(df: pd.DataFrame, asian_range: Optional[AsianRange], symbol: str) -> List[LiquidityLevel]:
    """Find liquidity levels including Asian range."""
    levels = []

    if asian_range:
        levels.append(LiquidityLevel(asian_range.high, 'BSL', 2, 'asian'))
        levels.append(LiquidityLevel(asian_range.low, 'SSL', 2, 'asian'))

    swings = find_swing_points(df, cfg.SWING_LOOKBACK)
    for swing in swings[-20:]:
        if swing['type'] == 'high':
            levels.append(LiquidityLevel(swing['price'], 'BSL', 1, 'swing'))
        else:
            levels.append(LiquidityLevel(swing['price'], 'SSL', 1, 'swing'))

    return levels


def detect_sweep(df: pd.DataFrame, i: int, levels: List[LiquidityLevel], symbol: str,
                 swept_levels: set = None) -> Optional[Dict]:
    """Detect liquidity sweep at bar i."""
    if i < 1:
        return None

    config = get_symbol_config(symbol)
    candle = df.iloc[i]
    buffer = pips_to_price(symbol, config['sweep_buffer'])
    swept_levels = swept_levels or set()

    for level in levels:
        if level.swept:
            continue

        # Skip levels already swept this session (prevents duplicate signals)
        level_key = f"{level.level_type}_{level.price:.5f}"
        if level_key in swept_levels:
            continue

        # BSL sweep (wick above, close below) -> bearish
        if level.level_type == 'BSL':
            if candle['high'] > level.price + buffer and candle['close'] < level.price:
                level.swept = True
                return {
                    'level': level,
                    'level_key': level_key,
                    'direction': 'bearish',
                    'sweep_price': candle['high'],
                    'sl_price': candle['high'] + buffer
                }

        # SSL sweep (wick below, close above) -> bullish
        elif level.level_type == 'SSL':
            if candle['low'] < level.price - buffer and candle['close'] > level.price:
                level.swept = True
                return {
                    'level': level,
                    'level_key': level_key,
                    'direction': 'bullish',
                    'sweep_price': candle['low'],
                    'sl_price': candle['low'] - buffer
                }

    return None


def check_displacement(df: pd.DataFrame, i: int, direction: str, symbol: str) -> bool:
    """Check for displacement move after sweep."""
    if i < 3:
        return False

    config = get_symbol_config(symbol)
    recent = df.iloc[i-3:i+1]
    move = abs(recent['close'].iloc[-1] - recent['open'].iloc[0])
    move_pips = price_to_pips(symbol, move)

    if direction == 'bullish':
        bullish_bars = sum(1 for _, r in recent.iterrows() if r['close'] > r['open'])
        return move_pips >= config['displacement_min'] and bullish_bars >= 2
    else:
        bearish_bars = sum(1 for _, r in recent.iterrows() if r['close'] < r['open'])
        return move_pips >= config['displacement_min'] and bearish_bars >= 2


def detect_mss(df: pd.DataFrame, i: int, direction: str, symbol: str) -> bool:
    """Detect Market Structure Shift."""
    if i < 20:
        return False

    recent_df = df.iloc[max(0, i-20):i+1]
    swings = find_swing_points(recent_df, 3)

    recent_highs = [s for s in swings if s['type'] == 'high'][-3:]
    recent_lows = [s for s in swings if s['type'] == 'low'][-3:]

    if len(recent_highs) < 2 or len(recent_lows) < 2:
        return False

    current_price = df.iloc[i]['close']

    if direction == 'bullish':
        if recent_highs[-2]['price'] > recent_highs[-1]['price']:
            if current_price > recent_highs[-1]['price']:
                return check_displacement(df, i, 'bullish', symbol)
    else:
        if recent_lows[-2]['price'] < recent_lows[-1]['price']:
            if current_price < recent_lows[-1]['price']:
                return check_displacement(df, i, 'bearish', symbol)

    return False


def find_fvg(df: pd.DataFrame, i: int, direction: str, symbol: str) -> Optional[FairValueGap]:
    """Find Fair Value Gap."""
    if i < 5:
        return None

    config = get_symbol_config(symbol)

    for j in range(i - 2, max(0, i - cfg.FVG_LOOKBACK), -1):
        c1 = df.iloc[j]
        c3 = df.iloc[j + 2]

        if direction == 'bullish':
            if c1['high'] < c3['low']:
                gap_pips = price_to_pips(symbol, c3['low'] - c1['high'])
                if gap_pips >= config['fvg_min_size']:
                    return FairValueGap(c3['low'], c1['high'], 'bullish', j + 1)
        else:
            if c1['low'] > c3['high']:
                gap_pips = price_to_pips(symbol, c1['low'] - c3['high'])
                if gap_pips >= config['fvg_min_size']:
                    return FairValueGap(c1['low'], c3['high'], 'bearish', j + 1)

    return None


def find_order_block(df: pd.DataFrame, i: int, direction: str, symbol: str) -> Optional[Dict]:
    """Find Order Block."""
    if i < 10:
        return None

    config = get_symbol_config(symbol)
    recent = df.iloc[max(0, i - cfg.OB_LOOKBACK):i+1]

    if direction == 'bullish':
        for j in range(len(recent) - 3, 0, -1):
            move = recent.iloc[j + 2]['close'] - recent.iloc[j]['open']
            if price_to_pips(symbol, move) > config['displacement_min']:
                for k in range(j, -1, -1):
                    candle = recent.iloc[k]
                    if candle['close'] < candle['open']:
                        return {'top': candle['high'], 'bottom': candle['low'],
                                'mid': (candle['high'] + candle['low']) / 2}
                break
    else:
        for j in range(len(recent) - 3, 0, -1):
            move = recent.iloc[j]['open'] - recent.iloc[j + 2]['close']
            if price_to_pips(symbol, move) > config['displacement_min']:
                for k in range(j, -1, -1):
                    candle = recent.iloc[k]
                    if candle['close'] > candle['open']:
                        return {'top': candle['high'], 'bottom': candle['low'],
                                'mid': (candle['high'] + candle['low']) / 2}
                break

    return None


# =============================================================================
# ICT BOT CLASS
# =============================================================================

class ICTBot:
    """
    ICT Smart Money Concepts Trading Bot.

    Clean, minimal implementation of proven ICT methodology.
    """

    def __init__(self):
        self.running = False
        self.connected = False

        # State tracking
        self.asian_ranges: Dict[str, AsianRange] = {}
        self.session_traded: Dict[str, bool] = {}  # {symbol_date_killzone: True}
        self.pending_orders: Dict[str, PendingOrder] = {}  # {symbol: order}
        self.open_positions: Dict[str, int] = {}  # {symbol: ticket}
        self.swept_levels: Dict[str, set] = {}  # {symbol: set of swept price levels}

        # Performance tracking
        self.trades_today: List[Trade] = []
        self.daily_pnl_r = 0.0

        # Account info
        self.account_balance = 0.0
        self.account_equity = 0.0

        logger.info("ICT Bot initialized")

    # =========================================================================
    # MT5 CONNECTION
    # =========================================================================

    def connect(self) -> bool:
        """Connect to MT5."""
        logger.info("Connecting to MT5...")

        try:
            if not mt5.initialize(
                path=cfg.MT5_PATH,
                login=cfg.MT5_LOGIN,
                password=cfg.MT5_PASSWORD,
                server=cfg.MT5_SERVER
            ):
                logger.error(f"MT5 connection failed: {mt5.last_error()}")
                return False

            info = mt5.account_info()
            if info is None:
                logger.error("Failed to get account info")
                return False

            self.account_balance = info.balance
            self.account_equity = info.equity
            self.connected = True

            logger.info(f"Connected: Account {info.login}, Balance: ${info.balance:.2f}")
            send_telegram(f"<b>ICT Bot Started</b>\nAccount: {info.login}\nBalance: ${info.balance:.2f}")

            # Enable symbols
            for symbol in cfg.SYMBOLS:
                mt5.symbol_select(symbol, True)

            return True
        except Exception as e:
            logger.error(f"Connection exception: {e}")
            return False

    def disconnect(self):
        """Disconnect from MT5."""
        if self.connected:
            try:
                mt5.shutdown()
            except:
                pass
            self.connected = False
            logger.info("Disconnected from MT5")

    def check_connection(self) -> bool:
        """Check if MT5 connection is still alive and reconnect if needed."""
        try:
            info = mt5.account_info()
            if info is None:
                logger.warning("MT5 connection lost - reconnecting...")
                self.connected = False
                mt5.shutdown()
                time_module.sleep(2)
                return self.connect()
            return True
        except Exception as e:
            logger.error(f"Connection check failed: {e}")
            self.connected = False
            try:
                mt5.shutdown()
            except:
                pass
            time_module.sleep(2)
            return self.connect()

    # =========================================================================
    # TIME/SESSION CHECKS
    # =========================================================================

    def get_current_killzone(self) -> Optional[str]:
        """Get current kill zone or None if outside."""
        now = datetime.utcnow().time()

        if cfg.LONDON_KILLZONE['start'] <= now < cfg.LONDON_KILLZONE['end']:
            # Check Monday skip
            if cfg.SKIP_MONDAY_ASIAN and datetime.utcnow().weekday() == 0:
                return None
            return 'london'

        if cfg.NY_KILLZONE['start'] <= now < cfg.NY_KILLZONE['end']:
            # Check Friday skip
            if cfg.SKIP_FRIDAY_NY and datetime.utcnow().weekday() == 4:
                return None
            return 'ny'

        return None

    def is_asian_session(self) -> bool:
        """Check if currently in Asian session."""
        now = datetime.utcnow().time()
        return cfg.ASIAN_SESSION['start'] <= now < cfg.ASIAN_SESSION['end']

    def is_weekend(self) -> bool:
        """Check if weekend."""
        return datetime.utcnow().weekday() >= 5

    def can_trade_session(self, symbol: str, kill_zone: str) -> bool:
        """Check if we can trade this session."""
        today = datetime.utcnow().date()
        key = f"{symbol}_{today}_{kill_zone}"
        return not self.session_traded.get(key, False)

    def mark_session_traded(self, symbol: str, kill_zone: str):
        """Mark session as traded."""
        today = datetime.utcnow().date()
        key = f"{symbol}_{today}_{kill_zone}"
        self.session_traded[key] = True

    # =========================================================================
    # DATA RETRIEVAL
    # =========================================================================

    def get_ohlcv(self, symbol: str, timeframe: str, bars: int = 500) -> Optional[pd.DataFrame]:
        """Get OHLCV data from MT5."""
        try:
            tf_map = {
                'M1': mt5.TIMEFRAME_M1,
                'M5': mt5.TIMEFRAME_M5,
                'M15': mt5.TIMEFRAME_M15,
                'H1': mt5.TIMEFRAME_H1,
                'H4': mt5.TIMEFRAME_H4,
                'D1': mt5.TIMEFRAME_D1,
            }

            tf = tf_map.get(timeframe, mt5.TIMEFRAME_M15)
            rates = mt5.copy_rates_from_pos(symbol, tf, 0, bars)

            if rates is None or len(rates) == 0:
                return None

            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.set_index('time', inplace=True)
            return df
        except Exception as e:
            logger.error(f"Error getting OHLCV for {symbol}: {e}")
            return None

    def get_current_price(self, symbol: str) -> Optional[float]:
        """Get current bid price."""
        try:
            tick = mt5.symbol_info_tick(symbol)
            return tick.bid if tick else None
        except Exception as e:
            logger.error(f"Error getting price for {symbol}: {e}")
            return None

    # =========================================================================
    # RISK MANAGEMENT
    # =========================================================================

    def calculate_position_size(self, symbol: str, sl_pips: float) -> float:
        """Calculate position size based on risk."""
        account = mt5.account_info()
        if not account:
            return 0.01

        risk_amount = account.balance * (cfg.RISK_PER_TRADE / 100)
        config = get_symbol_config(symbol)

        # Get pip value
        symbol_info = mt5.symbol_info(symbol)
        if not symbol_info:
            return 0.01

        # Calculate lot size
        pip_value_per_lot = symbol_info.trade_tick_value / symbol_info.trade_tick_size * config['pip_value']
        if pip_value_per_lot <= 0 or sl_pips <= 0:
            return 0.01

        lots = risk_amount / (sl_pips * pip_value_per_lot)

        # Round to broker requirements
        min_lot = symbol_info.volume_min
        max_lot = symbol_info.volume_max
        step = symbol_info.volume_step

        lots = max(min_lot, min(max_lot, round(lots / step) * step))
        return lots

    def check_drawdown_limits(self) -> bool:
        """Check if drawdown limits are breached."""
        account = mt5.account_info()
        if not account:
            return False

        # Daily drawdown
        daily_dd = (self.account_balance - account.equity) / self.account_balance * 100
        if daily_dd > cfg.MAX_DAILY_DD_PCT:
            logger.warning(f"Daily drawdown limit breached: {daily_dd:.2f}%")
            return False

        # Total drawdown
        total_dd = (self.account_balance - account.balance) / self.account_balance * 100
        if total_dd > cfg.MAX_TOTAL_DD_PCT:
            logger.warning(f"Total drawdown limit breached: {total_dd:.2f}%")
            return False

        return True

    # =========================================================================
    # ORDER EXECUTION
    # =========================================================================

    def place_limit_order(self, symbol: str, direction: str, price: float,
                          sl: float, tp: float, entry_type: str,
                          kill_zone: str, confluence: List[str]) -> Optional[int]:
        """Place a limit order."""
        sl_pips = price_to_pips(symbol, abs(price - sl))
        lots = self.calculate_position_size(symbol, sl_pips)

        # Get current price and symbol info
        tick = mt5.symbol_info_tick(symbol)
        symbol_info = mt5.symbol_info(symbol)
        if not tick or not symbol_info:
            logger.error(f"Cannot get tick/info for {symbol}")
            return None

        current_bid = tick.bid
        current_ask = tick.ask
        min_stop = symbol_info.trade_stops_level * symbol_info.point

        # Log order details for debugging
        logger.info(f"Order params: {symbol} {direction} entry={price:.5f} sl={sl:.5f} tp={tp:.5f} "
                   f"bid={current_bid:.5f} ask={current_ask:.5f} min_stop={min_stop:.5f}")

        # Validate SL/TP are on correct side
        if direction == 'buy':
            if sl >= price:
                logger.error(f"Invalid BUY: SL ({sl:.5f}) must be below entry ({price:.5f})")
                return None
            if tp <= price:
                logger.error(f"Invalid BUY: TP ({tp:.5f}) must be above entry ({price:.5f})")
                return None
            # Check if limit price is below current ask (valid for buy limit)
            if price >= current_ask:
                logger.warning(f"BUY LIMIT price {price:.5f} >= ask {current_ask:.5f}, using market order")
                order_type = mt5.ORDER_TYPE_BUY
                price = current_ask
            else:
                order_type = mt5.ORDER_TYPE_BUY_LIMIT
        else:  # sell
            if sl <= price:
                logger.error(f"Invalid SELL: SL ({sl:.5f}) must be above entry ({price:.5f})")
                return None
            if tp >= price:
                logger.error(f"Invalid SELL: TP ({tp:.5f}) must be below entry ({price:.5f})")
                return None
            # Check if limit price is above current bid (valid for sell limit)
            if price <= current_bid:
                logger.warning(f"SELL LIMIT price {price:.5f} <= bid {current_bid:.5f}, using market order")
                order_type = mt5.ORDER_TYPE_SELL
                price = current_bid
            else:
                order_type = mt5.ORDER_TYPE_SELL_LIMIT

        # Check minimum stop distance
        if abs(price - sl) < min_stop:
            logger.error(f"SL too close: {abs(price-sl):.5f} < min {min_stop:.5f}")
            return None
        if abs(price - tp) < min_stop:
            logger.error(f"TP too close: {abs(price-tp):.5f} < min {min_stop:.5f}")
            return None

        # Determine action type
        if order_type in [mt5.ORDER_TYPE_BUY, mt5.ORDER_TYPE_SELL]:
            action = mt5.TRADE_ACTION_DEAL
        else:
            action = mt5.TRADE_ACTION_PENDING

        request = {
            'action': action,
            'symbol': symbol,
            'volume': lots,
            'type': order_type,
            'price': price,
            'sl': sl,
            'tp': tp,
            'deviation': 20,
            'magic': 123456,
            'comment': f'ICT_{entry_type}_{kill_zone}',
            'type_time': mt5.ORDER_TIME_GTC,
            'type_filling': mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)

        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            error = result.comment if result else mt5.last_error()
            logger.error(f"Order failed for {symbol}: {error} (retcode={result.retcode if result else 'None'})")
            return None

        # Market orders return deal ticket, limit orders return order ticket
        if action == mt5.TRADE_ACTION_DEAL:
            ticket = result.deal
            logger.info(f"Market order filled: {symbol} {direction} @ {price:.5f}, SL={sl:.5f}, TP={tp:.5f}, Deal={ticket}")
            # Track as open position immediately
            positions = mt5.positions_get(symbol=symbol)
            if positions:
                self.open_positions[symbol] = positions[0].ticket
        else:
            ticket = result.order
            logger.info(f"Limit order placed: {symbol} {direction} @ {price:.5f}, SL={sl:.5f}, TP={tp:.5f}, Ticket={ticket}")

        # Track pending order
        self.pending_orders[symbol] = PendingOrder(
            symbol=symbol,
            ticket=ticket,
            direction=direction,
            limit_price=price,
            stop_loss=sl,
            take_profit=tp,
            entry_type=entry_type,
            kill_zone=kill_zone,
            created_at=datetime.utcnow(),
            expires_at=datetime.utcnow() + timedelta(hours=12),
            confluence=confluence
        )

        if cfg.NOTIFY_ORDERS:
            msg = (f"<b>Limit Order Placed</b>\n"
                   f"Symbol: {symbol}\n"
                   f"Direction: {direction.upper()}\n"
                   f"Entry: {price:.5f}\n"
                   f"SL: {sl:.5f}\n"
                   f"TP: {tp:.5f}\n"
                   f"Entry Type: {entry_type.upper()}\n"
                   f"Confluence: {', '.join(confluence)}")
            send_telegram(msg)

        return ticket

    def cancel_order(self, ticket: int, symbol: str, reason: str = ""):
        """Cancel a pending order."""
        request = {
            'action': mt5.TRADE_ACTION_REMOVE,
            'order': ticket,
        }

        result = mt5.order_send(request)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            logger.info(f"Order {ticket} cancelled: {reason}")
            if symbol in self.pending_orders:
                del self.pending_orders[symbol]
        else:
            logger.warning(f"Failed to cancel order {ticket}")

    def check_pending_orders(self):
        """Check and manage pending orders."""
        for symbol, order in list(self.pending_orders.items()):
            # Check if filled
            mt5_order = mt5.orders_get(ticket=order.ticket)
            if mt5_order is None or len(mt5_order) == 0:
                # Order no longer pending - either filled or cancelled
                positions = mt5.positions_get(symbol=symbol)
                if positions and len(positions) > 0:
                    # Order filled
                    logger.info(f"Order filled: {symbol}")
                    self.open_positions[symbol] = positions[0].ticket

                    if cfg.NOTIFY_TRADES:
                        send_telegram(f"<b>Trade Opened</b>\n{symbol} {order.direction.upper()}")

                del self.pending_orders[symbol]
                continue

            # Check expiry
            if datetime.utcnow() > order.expires_at:
                self.cancel_order(order.ticket, symbol, "Expired")
                continue

            # Check invalidation (SL hit before fill)
            current_price = self.get_current_price(symbol)
            if current_price:
                if order.direction == 'buy' and current_price <= order.stop_loss:
                    self.cancel_order(order.ticket, symbol, "Invalidated - SL hit")
                elif order.direction == 'sell' and current_price >= order.stop_loss:
                    self.cancel_order(order.ticket, symbol, "Invalidated - SL hit")

    def check_open_positions(self):
        """Check open positions for TP/SL hits."""
        positions = mt5.positions_get()
        if not positions:
            self.open_positions.clear()
            return

        current_tickets = {p.symbol: p.ticket for p in positions}
        self.open_positions = current_tickets

    # =========================================================================
    # SIGNAL GENERATION
    # =========================================================================

    def scan_for_signals(self, symbol: str, kill_zone: str) -> Optional[Dict]:
        """Scan for ICT setup on a symbol."""
        # Get M15 data
        df = self.get_ohlcv(symbol, 'M15', 500)
        if df is None or len(df) < 100:
            return None

        # Get today's Asian range
        today = datetime.utcnow().date()
        if symbol not in self.asian_ranges or self.asian_ranges[symbol].date != today:
            asian_range = get_asian_range(df, today, symbol)
            if asian_range:
                self.asian_ranges[symbol] = asian_range
                logger.info(f"{symbol} Asian range: {asian_range.high:.5f} - {asian_range.low:.5f} "
                           f"({asian_range.range_pips:.1f} pips)")

        asian_range = self.asian_ranges.get(symbol)
        if not asian_range:
            return None

        # Find liquidity levels
        lookback_start = today - timedelta(days=5)
        lookback_df = df[df.index.date >= lookback_start]
        levels = find_liquidity_levels(lookback_df, asian_range, symbol)

        # Get current bar index
        current_idx = len(df) - 1

        # Get swept levels for this symbol (prevents duplicate signals)
        if symbol not in self.swept_levels:
            self.swept_levels[symbol] = set()

        # Detect sweep
        sweep = detect_sweep(df, current_idx, levels, symbol, self.swept_levels[symbol])
        if not sweep:
            return None

        direction = sweep['direction']

        # Check for MSS or displacement
        has_mss = detect_mss(df, current_idx, direction, symbol)
        has_displacement = check_displacement(df, current_idx, direction, symbol)

        if not has_mss and not has_displacement:
            return None

        confluence = ['SWEEP']
        if has_mss:
            confluence.append('MSS')
        elif has_displacement:
            confluence.append('DISPLACEMENT')

        # Find entry zone
        entry_zone = None
        entry_type = None

        fvg = find_fvg(df, current_idx, direction, symbol)
        if fvg:
            entry_zone = {'top': fvg.top, 'bottom': fvg.bottom, 'mid': fvg.mid}
            entry_type = 'fvg'
            confluence.append('FVG')
        else:
            ob = find_order_block(df, current_idx, direction, symbol)
            if ob:
                entry_zone = ob
                entry_type = 'ob'
                confluence.append('OB')

        if not entry_zone:
            return None

        # Check premium/discount
        if direction == 'bullish' and entry_zone['mid'] < asian_range.mid:
            confluence.append('DISCOUNT')
        elif direction == 'bearish' and entry_zone['mid'] > asian_range.mid:
            confluence.append('PREMIUM')

        # Calculate entry, SL, TP
        buffer = pips_to_price(symbol, get_symbol_config(symbol)['sweep_buffer'])

        if direction == 'bullish':
            entry_price = entry_zone['mid']
            # SL below sweep low AND below entry zone bottom
            stop_loss = min(sweep['sl_price'], entry_zone['bottom'] - buffer)

            bsl_targets = [l for l in levels if l.level_type == 'BSL'
                         and l.price > entry_price and not l.swept]
            take_profit = min(l.price for l in bsl_targets) if bsl_targets else asian_range.high
            action = 'buy'
        else:
            entry_price = entry_zone['mid']
            # SL above sweep high AND above entry zone top
            stop_loss = max(sweep['sl_price'], entry_zone['top'] + buffer)

            ssl_targets = [l for l in levels if l.level_type == 'SSL'
                         and l.price < entry_price and not l.swept]
            take_profit = max(l.price for l in ssl_targets) if ssl_targets else asian_range.low
            action = 'sell'

        # Validate R:R
        risk = abs(entry_price - stop_loss)
        reward = abs(take_profit - entry_price)

        if risk <= 0:
            return None

        target_rr = reward / risk
        if target_rr < cfg.MIN_RR_RATIO:
            return None

        return {
            'symbol': symbol,
            'direction': action,
            'entry_price': entry_price,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'target_rr': target_rr,
            'entry_type': entry_type,
            'kill_zone': kill_zone,
            'confluence': confluence,
            'level_key': sweep.get('level_key'),  # For tracking swept levels
        }

    # =========================================================================
    # MAIN LOOP
    # =========================================================================

    def run_cycle(self):
        """Run one scan cycle."""
        if not self.connected:
            return

        try:
            # Update account info
            account = mt5.account_info()
            if account:
                self.account_equity = account.equity
            else:
                logger.warning("Could not get account info in cycle")
                return

            # Check drawdown limits
            if not self.check_drawdown_limits():
                logger.warning("Drawdown limit reached - pausing trading")
                return

            # Check pending orders
            self.check_pending_orders()

            # Check open positions
            self.check_open_positions()

        except Exception as e:
            logger.error(f"Error in cycle setup: {e}")
            return

        # Get current kill zone
        kill_zone = self.get_current_killzone()

        if kill_zone is None:
            return

        logger.debug(f"Scanning in {kill_zone.upper()} kill zone")

        # Scan each symbol
        for symbol in cfg.SYMBOLS:
            # Skip if already traded this session
            if not self.can_trade_session(symbol, kill_zone):
                continue

            # Skip if pending order exists
            if symbol in self.pending_orders:
                continue

            # Skip if position open
            if symbol in self.open_positions:
                continue

            # Scan for signal
            signal = self.scan_for_signals(symbol, kill_zone)

            if signal:
                logger.info(f"Signal detected: {symbol} {signal['direction']} "
                           f"R:R={signal['target_rr']:.2f} [{', '.join(signal['confluence'])}]")

                # Mark this level as swept to prevent duplicate signals
                if signal.get('level_key'):
                    self.swept_levels[symbol].add(signal['level_key'])

                # Mark session as traded IMMEDIATELY (prevents duplicates even if order fails)
                self.mark_session_traded(symbol, kill_zone)

                if cfg.NOTIFY_SIGNALS:
                    msg = (f"<b>ICT Signal</b>\n"
                           f"Symbol: {symbol}\n"
                           f"Direction: {signal['direction'].upper()}\n"
                           f"R:R: {signal['target_rr']:.2f}\n"
                           f"Confluence: {', '.join(signal['confluence'])}\n"
                           f"Kill Zone: {kill_zone.upper()}")
                    send_telegram(msg)

                # Place limit order
                logger.info(f"Placing order: {symbol} {signal['direction']} @ {signal['entry_price']:.5f}")
                ticket = self.place_limit_order(
                    symbol=signal['symbol'],
                    direction=signal['direction'],
                    price=signal['entry_price'],
                    sl=signal['stop_loss'],
                    tp=signal['take_profit'],
                    entry_type=signal['entry_type'],
                    kill_zone=kill_zone,
                    confluence=signal['confluence']
                )

                if ticket:
                    logger.info(f"Order placed successfully: {symbol} ticket={ticket}")
                else:
                    logger.error(f"ORDER FAILED: {symbol} - check MT5 connection and symbol permissions")

    def run(self):
        """Main bot loop."""
        logger.info("=" * 60)
        logger.info("ICT Bot Starting")
        logger.info("=" * 60)

        if not self.connect():
            return

        self.running = True

        # Setup signal handlers
        def shutdown(signum, frame):
            logger.info("Shutdown signal received")
            self.running = False

        signal.signal(signal.SIGINT, shutdown)
        signal.signal(signal.SIGTERM, shutdown)

        logger.info(f"Symbols: {cfg.SYMBOLS}")
        logger.info(f"Risk per trade: {cfg.RISK_PER_TRADE}%")
        logger.info(f"Min R:R: {cfg.MIN_RR_RATIO}")
        logger.info("Bot running... Press Ctrl+C to stop")

        last_summary_date = None
        last_heartbeat = time_module.time()
        cycle_count = 0

        try:
            while self.running:
                try:
                    cycle_count += 1

                    # Heartbeat every 5 minutes to show bot is alive
                    now = time_module.time()
                    if now - last_heartbeat >= 300:
                        kill_zone = self.get_current_killzone()
                        status = f"in {kill_zone.upper()}" if kill_zone else "outside kill zones"
                        logger.info(f"Heartbeat: Bot alive, cycle #{cycle_count}, {status}")
                        last_heartbeat = now
                        # Force flush logs
                        for handler in logging.getLogger().handlers:
                            handler.flush()

                    # Check MT5 connection health
                    if not self.check_connection():
                        logger.error("Failed to reconnect to MT5 - waiting 60s")
                        time_module.sleep(60)
                        continue

                    # Daily summary
                    today = datetime.utcnow().date()
                    if last_summary_date != today:
                        if last_summary_date is not None and cfg.NOTIFY_DAILY_SUMMARY:
                            self.send_daily_summary()
                        last_summary_date = today
                        self.reset_daily_stats()
                        logger.info(f"New trading day: {today}")

                    # Skip weekends
                    if self.is_weekend():
                        logger.debug("Weekend - sleeping")
                        time_module.sleep(300)
                        continue

                    # Run scan cycle
                    self.run_cycle()

                    # Force flush logs after each cycle
                    for handler in logging.getLogger().handlers:
                        handler.flush()

                    # Sleep based on session
                    kill_zone = self.get_current_killzone()
                    if kill_zone:
                        time_module.sleep(cfg.SCAN_INTERVAL_SECONDS)
                    else:
                        time_module.sleep(cfg.SLEEP_OUTSIDE_KILLZONE)

                except Exception as e:
                    logger.error(f"Cycle error: {e}", exc_info=True)
                    # Force flush on error
                    for handler in logging.getLogger().handlers:
                        handler.flush()
                    time_module.sleep(30)

        finally:
            self.disconnect()
            logger.info("ICT Bot stopped")

    def reset_daily_stats(self):
        """Reset daily statistics."""
        self.trades_today.clear()
        self.daily_pnl_r = 0.0
        self.session_traded.clear()
        self.swept_levels.clear()  # Reset swept level tracking for new day

        account = mt5.account_info()
        if account:
            self.account_balance = account.balance

    def send_daily_summary(self):
        """Send daily summary."""
        if not self.trades_today:
            msg = f"<b>ICT Bot Daily Summary</b>\nNo trades today"
        else:
            wins = sum(1 for t in self.trades_today if t.pnl_r > 0)
            losses = len(self.trades_today) - wins
            total_r = sum(t.pnl_r for t in self.trades_today)

            msg = (f"<b>ICT Bot Daily Summary</b>\n"
                   f"Trades: {len(self.trades_today)}\n"
                   f"Wins: {wins} | Losses: {losses}\n"
                   f"Total P&L: {total_r:+.2f}R")

        send_telegram(msg)


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def load_config(config_name: str):
    """Load config module by name."""
    global cfg

    config_map = {
        'gft1': 'config.ict_config_gft1',
        'gft2': 'config.ict_config',
        'gft3': 'config.ict_config_gft3',
    }

    module_name = config_map.get(config_name.lower())
    if not module_name:
        print(f"ERROR: Unknown config '{config_name}'. Use: gft1, gft2, gft3")
        sys.exit(1)

    cfg = importlib.import_module(module_name)
    return cfg


def main():
    """Main entry point."""
    global cfg

    parser = argparse.ArgumentParser(description='ICT Smart Money Concepts Bot')
    parser.add_argument('--config', '-c', type=str, default='gft2',
                       choices=['gft1', 'gft2', 'gft3'],
                       help='Config to use: gft1, gft2 (default), or gft3')
    args = parser.parse_args()

    # Load config
    cfg = load_config(args.config)

    # Setup logging after config is loaded
    setup_logging()

    print(f"""
    ============================================================
    |         ICT Smart Money Concepts Bot                     |
    |         Single Strategy. Proven Edge.                    |
    |         Account: {cfg.ACCOUNT_NAME:<39}|
    ============================================================
    """)

    bot = ICTBot()
    bot.run()


if __name__ == "__main__":
    main()
