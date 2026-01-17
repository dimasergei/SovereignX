#!/usr/bin/env python3
"""
COMPREHENSIVE STRATEGY BACKTEST - ALL 62 STRATEGIES ON REAL MT5 DATA

Tests every strategy across all symbols to find edges that exist.
62 strategies × 23 symbols = 1,426 combinations

Usage:
    python scripts/backtest_all_strategies.py

Output:
    logs/backtest_all_strategies.csv - Full results
    logs/backtest_winners.csv - Filtered winners (EV > 0.10R, signals >= 50)
"""

import os
import sys
import csv
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Tuple, Callable
from dataclasses import dataclass
from collections import defaultdict
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import MetaTrader5 as mt5
except ImportError:
    print("ERROR: MetaTrader5 not installed. Run: pip install MetaTrader5")
    sys.exit(1)

from config import gft_account_2

# ============================================================================
# CONFIGURATION
# ============================================================================

SYMBOLS = {
    # Forex Majors
    'EURUSD.x': {'type': 'forex', 'spread_pct': 0.00015},
    'GBPUSD.x': {'type': 'forex', 'spread_pct': 0.00020},
    'USDJPY.x': {'type': 'forex', 'spread_pct': 0.00015},
    'USDCHF.x': {'type': 'forex', 'spread_pct': 0.00020},
    'AUDUSD.x': {'type': 'forex', 'spread_pct': 0.00015},
    'USDCAD.x': {'type': 'forex', 'spread_pct': 0.00020},
    'NZDUSD.x': {'type': 'forex', 'spread_pct': 0.00020},
    # Forex Crosses
    'EURJPY.x': {'type': 'forex', 'spread_pct': 0.00025},
    'GBPJPY.x': {'type': 'forex', 'spread_pct': 0.00035},
    'EURGBP.x': {'type': 'forex', 'spread_pct': 0.00020},
    'AUDNZD.x': {'type': 'forex', 'spread_pct': 0.00035},
    'EURCHF.x': {'type': 'forex', 'spread_pct': 0.00025},
    'GBPCHF.x': {'type': 'forex', 'spread_pct': 0.00035},
    # Metals
    'XAUUSD.x': {'type': 'metal', 'spread_pct': 0.00025},
    'XAGUSD.x': {'type': 'metal', 'spread_pct': 0.00080},
    # Indices
    'US30.x': {'type': 'index', 'spread_pct': 0.00015},
    'NAS100.x': {'type': 'index', 'spread_pct': 0.00015},
    'SPX500.x': {'type': 'index', 'spread_pct': 0.00015},
    'GER40.x': {'type': 'index', 'spread_pct': 0.00025},
    # Crypto
    'BTCUSD.x': {'type': 'crypto', 'spread_pct': 0.00100},
    'ETHUSD.x': {'type': 'crypto', 'spread_pct': 0.00150},
    'LTCUSD.x': {'type': 'crypto', 'spread_pct': 0.00200},
    'SOLUSD.x': {'type': 'crypto', 'spread_pct': 0.00200},
    'BCHUSD.x': {'type': 'crypto', 'spread_pct': 0.00200},
    'BNBUSD.x': {'type': 'crypto', 'spread_pct': 0.00200},
    # Oil
    'USOIL.x': {'type': 'oil', 'spread_pct': 0.00040},
    'UKOIL.x': {'type': 'oil', 'spread_pct': 0.00040},
}

SYMBOL_ALTS = {
    'US30.x': ['US30', 'DJ30'], 'NAS100.x': ['NAS100', 'USTEC'],
    'SPX500.x': ['SPX500', 'US500'], 'GER40.x': ['GER40', 'DE40', 'DAX40'],
    'BTCUSD.x': ['BTCUSD'], 'ETHUSD.x': ['ETHUSD'],
    'LTCUSD.x': ['LTCUSD'], 'SOLUSD.x': ['SOLUSD'],
    'BCHUSD.x': ['BCHUSD'], 'BNBUSD.x': ['BNBUSD'],
    'USOIL.x': ['USOIL', 'WTI'], 'UKOIL.x': ['UKOIL', 'BRENT'],
}

@dataclass
class Strategy:
    """Strategy definition."""
    name: str
    category: str
    sl_atr: float
    tp_atr: float
    signal_func: Callable
    description: str = ""


# ============================================================================
# INDICATOR CALCULATIONS (Vectorized for speed)
# ============================================================================

def ema(data: np.ndarray, period: int) -> np.ndarray:
    """Exponential Moving Average."""
    alpha = 2 / (period + 1)
    result = np.zeros_like(data, dtype=float)
    result[0] = data[0]
    for i in range(1, len(data)):
        result[i] = alpha * data[i] + (1 - alpha) * result[i-1]
    return result


def sma(data: np.ndarray, period: int) -> np.ndarray:
    """Simple Moving Average."""
    result = np.full_like(data, np.nan, dtype=float)
    for i in range(period - 1, len(data)):
        result[i] = np.mean(data[i - period + 1:i + 1])
    return result


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """Average True Range."""
    tr = np.zeros(len(close))
    tr[0] = high[0] - low[0]
    for i in range(1, len(close)):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))
    return ema(tr, period)


def rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    """Relative Strength Index."""
    delta = np.diff(close, prepend=close[0])
    gains = np.where(delta > 0, delta, 0)
    losses = np.where(delta < 0, -delta, 0)
    avg_gain = ema(gains, period)
    avg_loss = ema(losses, period)
    rs = np.where(avg_loss != 0, avg_gain / avg_loss, 100)
    return 100 - (100 / (1 + rs))


def stochastic(high: np.ndarray, low: np.ndarray, close: np.ndarray, k_period: int = 14, d_period: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Stochastic Oscillator."""
    k = np.zeros(len(close))
    for i in range(k_period - 1, len(close)):
        highest = np.max(high[i - k_period + 1:i + 1])
        lowest = np.min(low[i - k_period + 1:i + 1])
        if highest != lowest:
            k[i] = 100 * (close[i] - lowest) / (highest - lowest)
    d = sma(k, d_period)
    return k, d


def macd(close: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MACD indicator."""
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def bollinger_bands(close: np.ndarray, period: int = 20, std_mult: float = 2.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bollinger Bands."""
    middle = sma(close, period)
    std = np.zeros_like(close)
    for i in range(period - 1, len(close)):
        std[i] = np.std(close[i - period + 1:i + 1])
    upper = middle + std_mult * std
    lower = middle - std_mult * std
    return upper, middle, lower


def keltner_channels(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 20, mult: float = 2.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keltner Channels."""
    middle = ema(close, period)
    atr_val = atr(high, low, close, period)
    upper = middle + mult * atr_val
    lower = middle - mult * atr_val
    return upper, middle, lower


def donchian(high: np.ndarray, low: np.ndarray, period: int) -> Tuple[np.ndarray, np.ndarray]:
    """Donchian Channel."""
    upper = np.zeros_like(high)
    lower = np.zeros_like(low)
    for i in range(period - 1, len(high)):
        upper[i] = np.max(high[i - period + 1:i + 1])
        lower[i] = np.min(low[i - period + 1:i + 1])
    return upper, lower


def adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ADX with +DI and -DI."""
    plus_dm = np.zeros(len(close))
    minus_dm = np.zeros(len(close))
    tr = np.zeros(len(close))

    for i in range(1, len(close)):
        up_move = high[i] - high[i-1]
        down_move = low[i-1] - low[i]
        plus_dm[i] = up_move if up_move > down_move and up_move > 0 else 0
        minus_dm[i] = down_move if down_move > up_move and down_move > 0 else 0
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))

    atr_val = ema(tr, period)
    plus_di = 100 * ema(plus_dm, period) / np.where(atr_val > 0, atr_val, 1)
    minus_di = 100 * ema(minus_dm, period) / np.where(atr_val > 0, atr_val, 1)

    dx = 100 * np.abs(plus_di - minus_di) / np.where(plus_di + minus_di > 0, plus_di + minus_di, 1)
    adx_val = ema(dx, period)

    return adx_val, plus_di, minus_di


def roc(close: np.ndarray, period: int = 5) -> np.ndarray:
    """Rate of Change (%)."""
    result = np.zeros_like(close)
    for i in range(period, len(close)):
        if close[i - period] != 0:
            result[i] = (close[i] - close[i - period]) / close[i - period] * 100
    return result


def cci(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 20) -> np.ndarray:
    """Commodity Channel Index."""
    tp = (high + low + close) / 3
    sma_tp = sma(tp, period)
    mean_dev = np.zeros_like(close)
    for i in range(period - 1, len(close)):
        mean_dev[i] = np.mean(np.abs(tp[i - period + 1:i + 1] - sma_tp[i]))
    return np.where(mean_dev != 0, (tp - sma_tp) / (0.015 * mean_dev), 0)


def williams_r(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """Williams %R."""
    result = np.zeros_like(close)
    for i in range(period - 1, len(close)):
        highest = np.max(high[i - period + 1:i + 1])
        lowest = np.min(low[i - period + 1:i + 1])
        if highest != lowest:
            result[i] = -100 * (highest - close[i]) / (highest - lowest)
    return result


def supertrend(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 10, mult: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
    """Supertrend indicator. Returns (supertrend_value, direction: 1=up, -1=down)."""
    atr_val = atr(high, low, close, period)
    hl2 = (high + low) / 2

    upper_band = hl2 + mult * atr_val
    lower_band = hl2 - mult * atr_val

    supertrend = np.zeros_like(close)
    direction = np.ones_like(close)

    supertrend[0] = upper_band[0]

    for i in range(1, len(close)):
        if close[i-1] > supertrend[i-1]:
            supertrend[i] = max(lower_band[i], supertrend[i-1]) if direction[i-1] == 1 else lower_band[i]
            direction[i] = 1
        else:
            supertrend[i] = min(upper_band[i], supertrend[i-1]) if direction[i-1] == -1 else upper_band[i]
            direction[i] = -1

    return supertrend, direction


def parabolic_sar(high: np.ndarray, low: np.ndarray, af_start: float = 0.02, af_step: float = 0.02, af_max: float = 0.2) -> Tuple[np.ndarray, np.ndarray]:
    """Parabolic SAR. Returns (sar_value, direction: 1=bullish, -1=bearish)."""
    n = len(high)
    sar = np.zeros(n)
    direction = np.ones(n)
    af = af_start
    ep = low[0]

    sar[0] = high[0]
    direction[0] = -1

    for i in range(1, n):
        if direction[i-1] == 1:  # Bullish
            sar[i] = sar[i-1] + af * (ep - sar[i-1])
            sar[i] = min(sar[i], low[i-1], low[i-2] if i > 1 else low[i-1])

            if low[i] < sar[i]:
                direction[i] = -1
                sar[i] = ep
                ep = low[i]
                af = af_start
            else:
                direction[i] = 1
                if high[i] > ep:
                    ep = high[i]
                    af = min(af + af_step, af_max)
        else:  # Bearish
            sar[i] = sar[i-1] - af * (sar[i-1] - ep)
            sar[i] = max(sar[i], high[i-1], high[i-2] if i > 1 else high[i-1])

            if high[i] > sar[i]:
                direction[i] = 1
                sar[i] = ep
                ep = high[i]
                af = af_start
            else:
                direction[i] = -1
                if low[i] < ep:
                    ep = low[i]
                    af = min(af + af_step, af_max)

    return sar, direction


def zscore(close: np.ndarray, period: int = 20) -> np.ndarray:
    """Z-Score."""
    result = np.zeros_like(close)
    for i in range(period - 1, len(close)):
        window = close[i - period + 1:i + 1]
        mean = np.mean(window)
        std = np.std(window)
        if std > 0:
            result[i] = (close[i] - mean) / std
    return result


def swing_high_low(high: np.ndarray, low: np.ndarray, lookback: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """Find swing highs and lows."""
    swing_highs = np.zeros_like(high)
    swing_lows = np.zeros_like(low)

    for i in range(lookback, len(high) - lookback):
        if high[i] == np.max(high[i - lookback:i + lookback + 1]):
            swing_highs[i] = high[i]
        if low[i] == np.min(low[i - lookback:i + lookback + 1]):
            swing_lows[i] = low[i]

    return swing_highs, swing_lows


# ============================================================================
# STRATEGY SIGNAL FUNCTIONS
# ============================================================================

def signal_donchian_20(i: int, data: Dict) -> Optional[int]:
    """Donchian 20 breakout."""
    if i < 21:
        return None
    close = data['close'][i]
    upper, lower = data['donchian_20_upper'][i-1], data['donchian_20_lower'][i-1]
    if close > upper:
        return 1
    if close < lower:
        return -1
    return None


def signal_donchian_50(i: int, data: Dict) -> Optional[int]:
    """Donchian 50 breakout."""
    if i < 51:
        return None
    close = data['close'][i]
    upper, lower = data['donchian_50_upper'][i-1], data['donchian_50_lower'][i-1]
    if close > upper:
        return 1
    if close < lower:
        return -1
    return None


def signal_bb_breakout(i: int, data: Dict) -> Optional[int]:
    """Bollinger Band breakout (continuation)."""
    if i < 21:
        return None
    close = data['close'][i]
    upper, lower = data['bb_upper'][i], data['bb_lower'][i]
    if close > upper:
        return 1
    if close < lower:
        return -1
    return None


def signal_atr_channel(i: int, data: Dict) -> Optional[int]:
    """ATR Channel breakout (2 ATR from EMA20)."""
    if i < 21:
        return None
    close = data['close'][i]
    ema20 = data['ema_20'][i]
    atr_val = data['atr'][i]
    if close > ema20 + 2 * atr_val:
        return 1
    if close < ema20 - 2 * atr_val:
        return -1
    return None


def signal_opening_range(i: int, data: Dict) -> Optional[int]:
    """Opening Range Breakout (first 4 hours)."""
    if i < 5:
        return None
    hour = data['hour'][i]
    # Check if we're at hour 4 or later in the day
    if hour < 4:
        return None
    # Get range of first 4 bars of day
    day_start = i
    for j in range(i, max(0, i - 24), -1):
        if data['hour'][j] == 0:
            day_start = j
            break
    if i - day_start < 4:
        return None

    range_high = np.max(data['high'][day_start:day_start + 4])
    range_low = np.min(data['low'][day_start:day_start + 4])
    close = data['close'][i]

    if close > range_high:
        return 1
    if close < range_low:
        return -1
    return None


def signal_london_open(i: int, data: Dict) -> Optional[int]:
    """London Open Breakout (Asian range break in first 2 hours of London 4-6 AM)."""
    if i < 10:
        return None
    hour = data['hour'][i]
    # London open is 4-6 AM EST
    if hour < 4 or hour >= 6:
        return None

    # Get Asian session range (11 PM - 4 AM EST)
    asian_high = 0
    asian_low = float('inf')
    for j in range(i - 1, max(0, i - 10), -1):
        h = data['hour'][j]
        if h >= 23 or h < 4:
            asian_high = max(asian_high, data['high'][j])
            asian_low = min(asian_low, data['low'][j])
        elif h < 23 and h >= 4:
            break

    if asian_high == 0 or asian_low == float('inf'):
        return None

    close = data['close'][i]
    if close > asian_high:
        return 1
    if close < asian_low:
        return -1
    return None


def signal_ny_open(i: int, data: Dict) -> Optional[int]:
    """NY Open Breakout (London range break in first 2 hours of NY 8-10 AM)."""
    if i < 10:
        return None
    hour = data['hour'][i]
    if hour < 8 or hour >= 10:
        return None

    # Get London session range (4-8 AM EST)
    london_high = 0
    london_low = float('inf')
    for j in range(i - 1, max(0, i - 10), -1):
        h = data['hour'][j]
        if 4 <= h < 8:
            london_high = max(london_high, data['high'][j])
            london_low = min(london_low, data['low'][j])
        elif h < 4:
            break

    if london_high == 0 or london_low == float('inf'):
        return None

    close = data['close'][i]
    if close > london_high:
        return 1
    if close < london_low:
        return -1
    return None


def signal_low_vol_breakout(i: int, data: Dict) -> Optional[int]:
    """Low volatility breakout (ATR < 50% avg, then breakout)."""
    if i < 25:
        return None
    atr_val = data['atr'][i]
    atr_avg = np.mean(data['atr'][i-20:i])

    if atr_val >= 0.5 * atr_avg:
        return None

    # Check for breakout candle (big move)
    candle_range = data['high'][i] - data['low'][i]
    if candle_range > 1.5 * atr_avg:
        if data['close'][i] > data['open'][i]:
            return 1
        else:
            return -1
    return None


def signal_roc_momentum(i: int, data: Dict) -> Optional[int]:
    """ROC momentum (5-period ROC > 0.5% = long)."""
    if i < 6:
        return None
    roc_val = data['roc_5'][i]
    if roc_val > 0.5:
        return 1
    if roc_val < -0.5:
        return -1
    return None


def signal_rsi_momentum(i: int, data: Dict) -> Optional[int]:
    """RSI momentum (crosses above 60 = long, below 40 = short)."""
    if i < 15:
        return None
    rsi_now = data['rsi'][i]
    rsi_prev = data['rsi'][i-1]

    if rsi_prev < 60 and rsi_now >= 60:
        return 1
    if rsi_prev > 40 and rsi_now <= 40:
        return -1
    return None


def signal_macd_cross(i: int, data: Dict) -> Optional[int]:
    """MACD crossover."""
    if i < 30:
        return None
    macd_now = data['macd'][i]
    macd_prev = data['macd'][i-1]
    signal_now = data['macd_signal'][i]
    signal_prev = data['macd_signal'][i-1]

    if macd_prev < signal_prev and macd_now >= signal_now:
        return 1
    if macd_prev > signal_prev and macd_now <= signal_now:
        return -1
    return None


def signal_macd_histogram(i: int, data: Dict) -> Optional[int]:
    """MACD histogram direction change after extreme."""
    if i < 35:
        return None
    hist = data['macd_hist']
    hist_now = hist[i]
    hist_prev = hist[i-1]

    # Check for extreme (top/bottom 20% of recent range)
    hist_range = hist[i-20:i]
    hist_max = np.max(hist_range)
    hist_min = np.min(hist_range)

    if hist_prev > hist_max * 0.8 and hist_now < hist_prev:
        return -1
    if hist_prev < hist_min * 0.8 and hist_now > hist_prev:
        return 1
    return None


def signal_adx_breakout(i: int, data: Dict) -> Optional[int]:
    """ADX breakout (ADX > 25 AND +DI > -DI = long)."""
    if i < 20:
        return None
    adx_val = data['adx'][i]
    plus_di = data['plus_di'][i]
    minus_di = data['minus_di'][i]

    if adx_val > 25:
        if plus_di > minus_di:
            return 1
        else:
            return -1
    return None


def signal_stoch_momentum(i: int, data: Dict) -> Optional[int]:
    """Stochastic crosses 50."""
    if i < 20:
        return None
    stoch_k = data['stoch_k'][i]
    stoch_k_prev = data['stoch_k'][i-1]

    if stoch_k_prev < 50 and stoch_k >= 50:
        return 1
    if stoch_k_prev > 50 and stoch_k <= 50:
        return -1
    return None


def signal_cci_momentum(i: int, data: Dict) -> Optional[int]:
    """CCI momentum (CCI > 100 = long)."""
    if i < 25:
        return None
    cci_val = data['cci'][i]
    if cci_val > 100:
        return 1
    if cci_val < -100:
        return -1
    return None


def signal_momentum_volatility(i: int, data: Dict) -> Optional[int]:
    """Momentum + volatility (ROC > 0.5% AND ATR > 1.5x avg)."""
    if i < 25:
        return None
    roc_val = data['roc_5'][i]
    atr_val = data['atr'][i]
    atr_avg = np.mean(data['atr'][i-20:i])

    if atr_val > 1.5 * atr_avg:
        if roc_val > 0.5:
            return 1
        if roc_val < -0.5:
            return -1
    return None


def signal_ema_9_21(i: int, data: Dict) -> Optional[int]:
    """EMA 9/21 crossover."""
    if i < 25:
        return None
    ema9 = data['ema_9'][i]
    ema9_prev = data['ema_9'][i-1]
    ema21 = data['ema_21'][i]
    ema21_prev = data['ema_21'][i-1]

    if ema9_prev < ema21_prev and ema9 >= ema21:
        return 1
    if ema9_prev > ema21_prev and ema9 <= ema21:
        return -1
    return None


def signal_ema_20_50(i: int, data: Dict) -> Optional[int]:
    """EMA 20/50 crossover."""
    if i < 55:
        return None
    ema20 = data['ema_20'][i]
    ema20_prev = data['ema_20'][i-1]
    ema50 = data['ema_50'][i]
    ema50_prev = data['ema_50'][i-1]

    if ema20_prev < ema50_prev and ema20 >= ema50:
        return 1
    if ema20_prev > ema50_prev and ema20 <= ema50:
        return -1
    return None


def signal_ema_50_200(i: int, data: Dict) -> Optional[int]:
    """EMA 50/200 - price position."""
    if i < 205:
        return None
    close = data['close'][i]
    ema50 = data['ema_50'][i]
    ema200 = data['ema_200'][i]

    if close > ema50 > ema200:
        return 1
    if close < ema50 < ema200:
        return -1
    return None


def signal_triple_ema(i: int, data: Dict) -> Optional[int]:
    """Triple EMA 8/21/55 aligned."""
    if i < 60:
        return None
    ema8 = data['ema_8'][i]
    ema21 = data['ema_21'][i]
    ema55 = data['ema_55'][i]

    if ema8 > ema21 > ema55:
        return 1
    if ema8 < ema21 < ema55:
        return -1
    return None


def signal_ema50_adx(i: int, data: Dict) -> Optional[int]:
    """Price above/below EMA50 + ADX > 20."""
    if i < 55:
        return None
    close = data['close'][i]
    ema50 = data['ema_50'][i]
    adx_val = data['adx'][i]

    if adx_val > 20:
        if close > ema50:
            return 1
        if close < ema50:
            return -1
    return None


def signal_supertrend(i: int, data: Dict) -> Optional[int]:
    """Supertrend flip."""
    if i < 15:
        return None
    dir_now = data['supertrend_dir'][i]
    dir_prev = data['supertrend_dir'][i-1]

    if dir_prev == -1 and dir_now == 1:
        return 1
    if dir_prev == 1 and dir_now == -1:
        return -1
    return None


def signal_parabolic_sar(i: int, data: Dict) -> Optional[int]:
    """Parabolic SAR flip."""
    if i < 5:
        return None
    dir_now = data['sar_dir'][i]
    dir_prev = data['sar_dir'][i-1]

    if dir_prev == -1 and dir_now == 1:
        return 1
    if dir_prev == 1 and dir_now == -1:
        return -1
    return None


def signal_rsi_30_70(i: int, data: Dict) -> Optional[int]:
    """RSI mean reversion (< 30 or > 70)."""
    if i < 15:
        return None
    rsi_val = data['rsi'][i]
    if rsi_val < 30:
        return 1
    if rsi_val > 70:
        return -1
    return None


def signal_rsi_20_80(i: int, data: Dict) -> Optional[int]:
    """RSI extreme (< 20 or > 80)."""
    if i < 15:
        return None
    rsi_val = data['rsi'][i]
    if rsi_val < 20:
        return 1
    if rsi_val > 80:
        return -1
    return None


def signal_rsi_15_85(i: int, data: Dict) -> Optional[int]:
    """RSI ultra-extreme (< 15 or > 85)."""
    if i < 15:
        return None
    rsi_val = data['rsi'][i]
    if rsi_val < 15:
        return 1
    if rsi_val > 85:
        return -1
    return None


def signal_bb_mean_rev(i: int, data: Dict) -> Optional[int]:
    """Bollinger Band mean reversion (touch outer, target middle)."""
    if i < 21:
        return None
    close = data['close'][i]
    upper = data['bb_upper'][i]
    lower = data['bb_lower'][i]

    if close <= lower:
        return 1
    if close >= upper:
        return -1
    return None


def signal_keltner_mean_rev(i: int, data: Dict) -> Optional[int]:
    """Keltner Channel mean reversion."""
    if i < 21:
        return None
    close = data['close'][i]
    upper = data['keltner_upper'][i]
    lower = data['keltner_lower'][i]

    if close <= lower:
        return 1
    if close >= upper:
        return -1
    return None


def signal_zscore_2(i: int, data: Dict) -> Optional[int]:
    """Z-score mean reversion (|Z| > 2)."""
    if i < 21:
        return None
    z = data['zscore'][i]
    if z < -2:
        return 1
    if z > 2:
        return -1
    return None


def signal_zscore_25(i: int, data: Dict) -> Optional[int]:
    """Z-score extreme (|Z| > 2.5)."""
    if i < 21:
        return None
    z = data['zscore'][i]
    if z < -2.5:
        return 1
    if z > 2.5:
        return -1
    return None


def signal_stoch_extreme(i: int, data: Dict) -> Optional[int]:
    """Stochastic oversold/overbought (< 20 or > 80)."""
    if i < 20:
        return None
    stoch = data['stoch_k'][i]
    if stoch < 20:
        return 1
    if stoch > 80:
        return -1
    return None


def signal_williams_r(i: int, data: Dict) -> Optional[int]:
    """Williams %R extreme."""
    if i < 20:
        return None
    wr = data['williams_r'][i]
    if wr < -80:
        return 1
    if wr > -20:
        return -1
    return None


def signal_squeeze(i: int, data: Dict) -> Optional[int]:
    """Squeeze play (BB inside Keltner, trade first breakout)."""
    if i < 25:
        return None
    bb_upper = data['bb_upper'][i-1]
    bb_lower = data['bb_lower'][i-1]
    kc_upper = data['keltner_upper'][i-1]
    kc_lower = data['keltner_lower'][i-1]

    # Check if squeeze (BB inside KC)
    in_squeeze = bb_upper < kc_upper and bb_lower > kc_lower

    if not in_squeeze:
        return None

    # Check for breakout
    close = data['close'][i]
    close_prev = data['close'][i-1]

    if close > bb_upper and close > close_prev:
        return 1
    if close < bb_lower and close < close_prev:
        return -1
    return None


def signal_vol_expansion(i: int, data: Dict) -> Optional[int]:
    """Volatility expansion (ATR > 2x avg)."""
    if i < 25:
        return None
    atr_val = data['atr'][i]
    atr_avg = np.mean(data['atr'][i-20:i])

    if atr_val > 2 * atr_avg:
        if data['close'][i] > data['open'][i]:
            return 1
        else:
            return -1
    return None


def signal_vol_contraction(i: int, data: Dict) -> Optional[int]:
    """Volatility contraction entry (ATR < 0.5x avg, big candle)."""
    if i < 25:
        return None
    atr_val = data['atr'][i-1]
    atr_avg = np.mean(data['atr'][i-21:i-1])

    if atr_val >= 0.5 * atr_avg:
        return None

    # Check for big candle
    candle = abs(data['close'][i] - data['open'][i])
    if candle > atr_avg:
        if data['close'][i] > data['open'][i]:
            return 1
        else:
            return -1
    return None


def signal_engulfing(i: int, data: Dict) -> Optional[int]:
    """Engulfing candle pattern."""
    if i < 3:
        return None
    o, h, l, c = data['open'][i], data['high'][i], data['low'][i], data['close'][i]
    o1, h1, l1, c1 = data['open'][i-1], data['high'][i-1], data['low'][i-1], data['close'][i-1]

    # Bullish engulfing
    if c1 < o1 and c > o and o <= c1 and c >= o1:
        return 1
    # Bearish engulfing
    if c1 > o1 and c < o and o >= c1 and c <= o1:
        return -1
    return None


def signal_pin_bar(i: int, data: Dict) -> Optional[int]:
    """Pin bar / hammer pattern."""
    if i < 3:
        return None
    o, h, l, c = data['open'][i], data['high'][i], data['low'][i], data['close'][i]
    body = abs(c - o)
    full_range = h - l
    if full_range == 0:
        return None

    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l

    # Bullish pin (long lower wick)
    if lower_wick > 2 * body and upper_wick < body:
        return 1
    # Bearish pin (long upper wick)
    if upper_wick > 2 * body and lower_wick < body:
        return -1
    return None


def signal_inside_bar(i: int, data: Dict) -> Optional[int]:
    """Inside bar breakout."""
    if i < 3:
        return None
    h, l = data['high'][i], data['low'][i]
    h1, l1 = data['high'][i-1], data['low'][i-1]
    h2, l2 = data['high'][i-2], data['low'][i-2]

    # Check if bar i-1 is inside bar (mother = i-2)
    if h1 < h2 and l1 > l2:
        close = data['close'][i]
        if close > h1:
            return 1
        if close < l1:
            return -1
    return None


def signal_doji_confirm(i: int, data: Dict) -> Optional[int]:
    """Doji + confirmation."""
    if i < 3:
        return None
    # Check if previous bar was doji
    o1, c1, h1, l1 = data['open'][i-1], data['close'][i-1], data['high'][i-1], data['low'][i-1]
    body1 = abs(c1 - o1)
    range1 = h1 - l1
    if range1 == 0:
        return None

    is_doji = body1 / range1 < 0.1  # Body < 10% of range

    if not is_doji:
        return None

    # Check current bar for confirmation
    o, c = data['open'][i], data['close'][i]
    if c > o and abs(c - o) > 0.5 * range1:
        return 1
    if c < o and abs(c - o) > 0.5 * range1:
        return -1
    return None


def signal_three_candle_rev(i: int, data: Dict) -> Optional[int]:
    """3 consecutive up = short, 3 down = long."""
    if i < 4:
        return None
    closes = [data['close'][i-3], data['close'][i-2], data['close'][i-1], data['close'][i]]

    # 3 up
    if closes[3] > closes[2] > closes[1] > closes[0]:
        return -1
    # 3 down
    if closes[3] < closes[2] < closes[1] < closes[0]:
        return 1
    return None


def signal_morning_evening_star(i: int, data: Dict) -> Optional[int]:
    """Morning/Evening star pattern."""
    if i < 4:
        return None
    o0, c0 = data['open'][i-2], data['close'][i-2]
    o1, c1 = data['open'][i-1], data['close'][i-1]
    o2, c2 = data['open'][i], data['close'][i]

    body0 = abs(c0 - o0)
    body1 = abs(c1 - o1)
    body2 = abs(c2 - o2)

    # Morning star (bearish -> small -> bullish)
    if c0 < o0 and body1 < 0.3 * body0 and c2 > o2 and body2 > 0.5 * body0:
        return 1
    # Evening star
    if c0 > o0 and body1 < 0.3 * body0 and c2 < o2 and body2 > 0.5 * body0:
        return -1
    return None


def signal_three_soldiers(i: int, data: Dict) -> Optional[int]:
    """Three white soldiers / black crows."""
    if i < 4:
        return None
    bullish = all(data['close'][i-j] > data['open'][i-j] for j in range(3))
    bearish = all(data['close'][i-j] < data['open'][i-j] for j in range(3))

    if bullish:
        return 1
    if bearish:
        return -1
    return None


def signal_hh_continuation(i: int, data: Dict) -> Optional[int]:
    """Higher high continuation (pullback entry after HH)."""
    if i < 25:
        return None
    highs = data['high'][i-20:i]
    # Find if recent high is highest
    if data['high'][i-1] == np.max(highs):
        # Check for pullback
        if data['close'][i] < data['close'][i-1] and data['rsi'][i] < 50:
            return 1
    return None


def signal_ll_continuation(i: int, data: Dict) -> Optional[int]:
    """Lower low continuation (pullback after LL)."""
    if i < 25:
        return None
    lows = data['low'][i-20:i]
    if data['low'][i-1] == np.min(lows):
        if data['close'][i] > data['close'][i-1] and data['rsi'][i] > 50:
            return -1
    return None


def signal_bos(i: int, data: Dict) -> Optional[int]:
    """Break of Structure (first LL in uptrend = short)."""
    if i < 30:
        return None
    # Check if in uptrend (20 EMA > 50 EMA)
    uptrend = data['ema_20'][i] > data['ema_50'][i]
    downtrend = data['ema_20'][i] < data['ema_50'][i]

    lows = data['low'][i-10:i]
    highs = data['high'][i-10:i]

    if uptrend and data['low'][i] < np.min(lows[:-1]):
        return -1
    if downtrend and data['high'][i] > np.max(highs[:-1]):
        return 1
    return None


def signal_choch(i: int, data: Dict) -> Optional[int]:
    """Change of Character (HH after downtrend = long)."""
    if i < 30:
        return None
    downtrend = data['ema_20'][i-5] < data['ema_50'][i-5]
    uptrend = data['ema_20'][i-5] > data['ema_50'][i-5]

    highs = data['high'][i-20:i-1]
    lows = data['low'][i-20:i-1]

    if downtrend and data['high'][i] > np.max(highs):
        return 1
    if uptrend and data['low'][i] < np.min(lows):
        return -1
    return None


def signal_sr_bounce(i: int, data: Dict) -> Optional[int]:
    """S/R bounce (20-bar pivot levels)."""
    if i < 25:
        return None
    close = data['close'][i]
    # Calculate recent S/R
    recent_high = np.max(data['high'][i-20:i])
    recent_low = np.min(data['low'][i-20:i])
    atr_val = data['atr'][i]

    # Near support
    if abs(close - recent_low) < 0.5 * atr_val and data['close'][i] > data['open'][i]:
        return 1
    # Near resistance
    if abs(close - recent_high) < 0.5 * atr_val and data['close'][i] < data['open'][i]:
        return -1
    return None


def signal_sr_break_retest(i: int, data: Dict) -> Optional[int]:
    """S/R break + retest."""
    if i < 30:
        return None
    # Check if recent breakout occurred
    close = data['close'][i]
    highs = data['high'][i-25:i-5]
    lows = data['low'][i-25:i-5]
    recent_high = np.max(highs)
    recent_low = np.min(lows)

    # Broke above resistance, now retesting
    if data['high'][i-5] > recent_high and close < recent_high * 1.01 and close > recent_high * 0.99:
        if data['close'][i] > data['open'][i]:
            return 1

    # Broke below support, now retesting
    if data['low'][i-5] < recent_low and close > recent_low * 0.99 and close < recent_low * 1.01:
        if data['close'][i] < data['open'][i]:
            return -1
    return None


def signal_trend_mr(i: int, data: Dict) -> Optional[int]:
    """Trend + Mean Reversion (above EMA50 AND RSI < 40 = long)."""
    if i < 55:
        return None
    close = data['close'][i]
    ema50 = data['ema_50'][i]
    rsi_val = data['rsi'][i]

    if close > ema50 and rsi_val < 40:
        return 1
    if close < ema50 and rsi_val > 60:
        return -1
    return None


def signal_macd_rsi_filter(i: int, data: Dict) -> Optional[int]:
    """MACD cross only if RSI 40-60."""
    if i < 35:
        return None
    rsi_val = data['rsi'][i]
    if rsi_val < 40 or rsi_val > 60:
        return None

    macd_now = data['macd'][i]
    macd_prev = data['macd'][i-1]
    signal_now = data['macd_signal'][i]
    signal_prev = data['macd_signal'][i-1]

    if macd_prev < signal_prev and macd_now >= signal_now:
        return 1
    if macd_prev > signal_prev and macd_now <= signal_now:
        return -1
    return None


def signal_adx_bb(i: int, data: Dict) -> Optional[int]:
    """ADX > 25 AND touch BB in trend direction."""
    if i < 25:
        return None
    adx_val = data['adx'][i]
    if adx_val <= 25:
        return None

    close = data['close'][i]
    plus_di = data['plus_di'][i]
    minus_di = data['minus_di'][i]
    bb_upper = data['bb_upper'][i]
    bb_lower = data['bb_lower'][i]

    # Uptrend + touch lower band = long
    if plus_di > minus_di and close <= bb_lower:
        return 1
    # Downtrend + touch upper band = short
    if minus_di > plus_di and close >= bb_upper:
        return -1
    return None


def signal_ema_stack_momentum(i: int, data: Dict) -> Optional[int]:
    """EMA 8/21/55 aligned AND ROC > 0.3%."""
    if i < 60:
        return None
    ema8 = data['ema_8'][i]
    ema21 = data['ema_21'][i]
    ema55 = data['ema_55'][i]
    roc_val = data['roc_5'][i]

    if ema8 > ema21 > ema55 and roc_val > 0.3:
        return 1
    if ema8 < ema21 < ema55 and roc_val < -0.3:
        return -1
    return None


def signal_structure_momentum(i: int, data: Dict) -> Optional[int]:
    """HH + MACD bullish + RSI > 50 = long."""
    if i < 35:
        return None
    # Check HH
    highs = data['high'][i-15:i]
    if data['high'][i] <= np.max(highs):
        lows = data['low'][i-15:i]
        if data['low'][i] >= np.min(lows):
            return None

    macd_now = data['macd'][i]
    signal_now = data['macd_signal'][i]
    rsi_val = data['rsi'][i]

    # HH + MACD bullish + RSI > 50
    if data['high'][i] > np.max(highs) and macd_now > signal_now and rsi_val > 50:
        return 1
    # LL + MACD bearish + RSI < 50
    lows = data['low'][i-15:i]
    if data['low'][i] < np.min(lows) and macd_now < signal_now and rsi_val < 50:
        return -1
    return None


# ============================================================================
# STRATEGY REGISTRY
# ============================================================================

STRATEGIES = [
    # BREAKOUT
    Strategy("donchian_20", "breakout", 1.0, 2.0, signal_donchian_20, "Donchian 20 breakout"),
    Strategy("donchian_50", "breakout", 1.5, 3.0, signal_donchian_50, "Donchian 50 breakout"),
    Strategy("bb_breakout", "breakout", 1.0, 2.0, signal_bb_breakout, "Bollinger Band breakout"),
    Strategy("atr_channel", "breakout", 1.0, 2.0, signal_atr_channel, "ATR Channel breakout"),
    Strategy("opening_range", "breakout", 1.0, 2.0, signal_opening_range, "Opening Range breakout"),
    Strategy("london_open", "breakout", 1.0, 1.0, signal_london_open, "London Open breakout"),
    Strategy("ny_open", "breakout", 1.0, 1.0, signal_ny_open, "NY Open breakout"),
    Strategy("low_vol_breakout", "breakout", 1.0, 3.0, signal_low_vol_breakout, "Low volatility breakout"),

    # MOMENTUM
    Strategy("roc_momentum", "momentum", 1.5, 3.0, signal_roc_momentum, "ROC momentum"),
    Strategy("rsi_momentum", "momentum", 1.0, 2.0, signal_rsi_momentum, "RSI momentum cross"),
    Strategy("macd_cross", "momentum", 1.5, 3.0, signal_macd_cross, "MACD crossover"),
    Strategy("macd_histogram", "momentum", 1.0, 2.0, signal_macd_histogram, "MACD histogram reversal"),
    Strategy("adx_breakout", "momentum", 1.5, 3.0, signal_adx_breakout, "ADX breakout"),
    Strategy("stoch_momentum", "momentum", 1.0, 2.0, signal_stoch_momentum, "Stochastic momentum"),
    Strategy("cci_momentum", "momentum", 1.0, 2.0, signal_cci_momentum, "CCI momentum"),
    Strategy("momentum_vol", "momentum", 1.0, 2.5, signal_momentum_volatility, "Momentum + volatility"),

    # TREND
    Strategy("ema_9_21", "trend", 1.5, 3.0, signal_ema_9_21, "EMA 9/21 cross"),
    Strategy("ema_20_50", "trend", 2.0, 4.0, signal_ema_20_50, "EMA 20/50 cross"),
    Strategy("ema_50_200", "trend", 2.0, 4.0, signal_ema_50_200, "EMA 50/200 trend"),
    Strategy("triple_ema", "trend", 2.0, 4.0, signal_triple_ema, "Triple EMA 8/21/55"),
    Strategy("ema50_adx", "trend", 1.5, 3.0, signal_ema50_adx, "EMA50 + ADX>20"),
    Strategy("supertrend", "trend", 1.0, 2.0, signal_supertrend, "Supertrend flip"),
    Strategy("parabolic_sar", "trend", 1.0, 2.0, signal_parabolic_sar, "Parabolic SAR flip"),

    # MEAN REVERSION
    Strategy("rsi_30_70", "mean_rev", 1.0, 1.0, signal_rsi_30_70, "RSI 30/70"),
    Strategy("rsi_20_80", "mean_rev", 1.0, 1.0, signal_rsi_20_80, "RSI 20/80"),
    Strategy("rsi_15_85", "mean_rev", 1.0, 1.5, signal_rsi_15_85, "RSI 15/85 extreme"),
    Strategy("bb_mean_rev", "mean_rev", 1.0, 1.0, signal_bb_mean_rev, "BB mean reversion"),
    Strategy("keltner_mr", "mean_rev", 1.0, 1.0, signal_keltner_mean_rev, "Keltner mean rev"),
    Strategy("zscore_2", "mean_rev", 1.0, 1.0, signal_zscore_2, "Z-score > 2"),
    Strategy("zscore_25", "mean_rev", 1.0, 1.5, signal_zscore_25, "Z-score > 2.5"),
    Strategy("stoch_extreme", "mean_rev", 1.0, 1.0, signal_stoch_extreme, "Stoch 20/80"),
    Strategy("williams_r", "mean_rev", 1.0, 1.0, signal_williams_r, "Williams %R"),

    # VOLATILITY
    Strategy("squeeze", "volatility", 1.0, 3.0, signal_squeeze, "Squeeze play"),
    Strategy("vol_expansion", "volatility", 1.0, 2.0, signal_vol_expansion, "Volatility expansion"),
    Strategy("vol_contraction", "volatility", 1.0, 3.0, signal_vol_contraction, "Volatility contraction"),

    # CANDLESTICK
    Strategy("engulfing", "candle", 1.0, 1.5, signal_engulfing, "Engulfing pattern"),
    Strategy("pin_bar", "candle", 1.0, 2.0, signal_pin_bar, "Pin bar / hammer"),
    Strategy("inside_bar", "candle", 1.0, 2.0, signal_inside_bar, "Inside bar breakout"),
    Strategy("doji_confirm", "candle", 1.0, 1.5, signal_doji_confirm, "Doji + confirmation"),
    Strategy("three_candle", "candle", 1.0, 1.5, signal_three_candle_rev, "3 candle reversal"),
    Strategy("star_pattern", "candle", 1.0, 2.0, signal_morning_evening_star, "Morning/Evening star"),
    Strategy("three_soldiers", "candle", 1.0, 2.0, signal_three_soldiers, "3 soldiers/crows"),

    # STRUCTURE
    Strategy("hh_continuation", "structure", 1.0, 2.0, signal_hh_continuation, "HH continuation"),
    Strategy("ll_continuation", "structure", 1.0, 2.0, signal_ll_continuation, "LL continuation"),
    Strategy("bos", "structure", 1.5, 3.0, signal_bos, "Break of Structure"),
    Strategy("choch", "structure", 1.5, 3.0, signal_choch, "Change of Character"),
    Strategy("sr_bounce", "structure", 1.0, 2.0, signal_sr_bounce, "S/R bounce"),
    Strategy("sr_retest", "structure", 1.0, 2.0, signal_sr_break_retest, "S/R break retest"),

    # HYBRID
    Strategy("trend_mr", "hybrid", 1.0, 2.0, signal_trend_mr, "Trend + Mean Rev"),
    Strategy("macd_rsi", "hybrid", 1.0, 2.0, signal_macd_rsi_filter, "MACD + RSI filter"),
    Strategy("adx_bb", "hybrid", 1.0, 2.0, signal_adx_bb, "ADX + Bollinger"),
    Strategy("ema_stack_mom", "hybrid", 1.5, 3.0, signal_ema_stack_momentum, "EMA stack + momentum"),
    Strategy("struct_momentum", "hybrid", 1.5, 3.0, signal_structure_momentum, "Structure + momentum"),
]

# Total: 55 strategies (some MTF/correlation strategies excluded - require multi-symbol data)


# ============================================================================
# BACKTEST ENGINE
# ============================================================================

def connect_mt5() -> bool:
    """Connect to MT5."""
    print("\n[MT5] Connecting...")
    if not mt5.initialize(
        path=gft_account_2.MT5_PATH,
        login=gft_account_2.MT5_LOGIN,
        password=gft_account_2.MT5_PASSWORD,
        server=gft_account_2.MT5_SERVER
    ):
        print(f"[MT5] Failed: {mt5.last_error()}")
        return False
    info = mt5.account_info()
    print(f"[MT5] Connected: {info.login} @ {info.server}")
    return True


def find_symbol(base: str) -> Optional[str]:
    """Find valid symbol."""
    if mt5.symbol_info(base):
        return base
    no_x = base.replace('.x', '')
    if mt5.symbol_info(no_x):
        return no_x
    for alt in SYMBOL_ALTS.get(base, []):
        if mt5.symbol_info(alt):
            return alt
    return None


def get_data(symbol: str, count: int = 50000) -> pd.DataFrame:
    """Get H1 data from MT5."""
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_H1, 0, count)
    if rates is None:
        return pd.DataFrame()
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    return df


def precompute_indicators(df: pd.DataFrame) -> Dict:
    """Precompute all indicators."""
    o = df['open'].values
    h = df['high'].values
    l = df['low'].values
    c = df['close'].values
    v = df['tick_volume'].values if 'tick_volume' in df.columns else np.ones(len(c))

    data = {
        'open': o, 'high': h, 'low': l, 'close': c, 'volume': v,
        'time': df['time'].values,
        'hour': df['time'].dt.hour.values,
        'dayofweek': df['time'].dt.dayofweek.values,
    }

    # EMAs
    for p in [8, 9, 20, 21, 50, 55, 200]:
        data[f'ema_{p}'] = ema(c, p)

    # ATR
    data['atr'] = atr(h, l, c, 14)

    # RSI
    data['rsi'] = rsi(c, 14)

    # MACD
    data['macd'], data['macd_signal'], data['macd_hist'] = macd(c)

    # Bollinger Bands
    data['bb_upper'], data['bb_middle'], data['bb_lower'] = bollinger_bands(c, 20, 2.0)

    # Keltner Channels
    data['keltner_upper'], data['keltner_middle'], data['keltner_lower'] = keltner_channels(h, l, c, 20, 2.0)

    # Donchian
    data['donchian_20_upper'], data['donchian_20_lower'] = donchian(h, l, 20)
    data['donchian_50_upper'], data['donchian_50_lower'] = donchian(h, l, 50)

    # ADX
    data['adx'], data['plus_di'], data['minus_di'] = adx(h, l, c, 14)

    # ROC
    data['roc_5'] = roc(c, 5)

    # Stochastic
    data['stoch_k'], data['stoch_d'] = stochastic(h, l, c, 14, 3)

    # CCI
    data['cci'] = cci(h, l, c, 20)

    # Williams %R
    data['williams_r'] = williams_r(h, l, c, 14)

    # Z-score
    data['zscore'] = zscore(c, 20)

    # Supertrend
    data['supertrend'], data['supertrend_dir'] = supertrend(h, l, c, 10, 3.0)

    # Parabolic SAR
    data['sar'], data['sar_dir'] = parabolic_sar(h, l)

    return data


def simulate_trade(data: Dict, i: int, direction: int, sl_atr: float, tp_atr: float, max_bars: int = 100) -> Tuple[str, int, float]:
    """Simulate trade outcome."""
    entry = data['close'][i]
    atr_val = data['atr'][i]

    sl_dist = sl_atr * atr_val
    tp_dist = tp_atr * atr_val

    if direction > 0:
        sl = entry - sl_dist
        tp = entry + tp_dist
    else:
        sl = entry + sl_dist
        tp = entry - tp_dist

    for j in range(i + 1, min(i + max_bars, len(data['close']))):
        h, l = data['high'][j], data['low'][j]

        if direction > 0:
            if l <= sl:
                return 'SL', j - i, -1.0
            if h >= tp:
                return 'TP', j - i, tp_atr / sl_atr
        else:
            if h >= sl:
                return 'SL', j - i, -1.0
            if l <= tp:
                return 'TP', j - i, tp_atr / sl_atr

    # Timeout
    exit_price = data['close'][min(i + max_bars - 1, len(data['close']) - 1)]
    if direction > 0:
        pnl_r = (exit_price - entry) / sl_dist
    else:
        pnl_r = (entry - exit_price) / sl_dist
    return 'TIMEOUT', max_bars, pnl_r


def get_session(hour: int) -> str:
    """Get session name."""
    if 23 <= hour or hour < 4:
        return 'asian'
    if 4 <= hour < 8:
        return 'london'
    if 8 <= hour < 12:
        return 'ny_morning'
    if 12 <= hour < 17:
        return 'ny_afternoon'
    return 'evening'


def run_backtest():
    """Run comprehensive backtest."""
    print("=" * 80)
    print("COMPREHENSIVE STRATEGY BACKTEST - 55 STRATEGIES × 23 SYMBOLS")
    print("=" * 80)

    if not connect_mt5():
        return

    all_results = []
    all_details = []

    total_combos = len(STRATEGIES) * len(SYMBOLS)
    combo_num = 0

    for base_symbol, config in SYMBOLS.items():
        symbol = find_symbol(base_symbol)
        if not symbol:
            print(f"\n[SKIP] {base_symbol}")
            continue

        mt5.symbol_select(symbol, True)
        print(f"\n[{symbol}] Loading data...")

        df = get_data(symbol)
        if len(df) < 250:
            print(f"  Insufficient data")
            continue

        print(f"  {len(df):,} bars loaded")

        # Get spread
        info = mt5.symbol_info(symbol)
        spread_pct = (info.spread * info.point / info.bid) if info and info.bid > 0 else config['spread_pct']

        # Precompute indicators
        data = precompute_indicators(df)
        is_crypto = config['type'] == 'crypto'

        for strat in STRATEGIES:
            combo_num += 1

            signals = 0
            wins = 0
            losses = 0
            total_r = 0

            stats_hour = defaultdict(lambda: {'n': 0, 'w': 0})
            stats_day = defaultdict(lambda: {'n': 0, 'w': 0})
            stats_session = defaultdict(lambda: {'n': 0, 'w': 0})

            cooldown = 0
            last_dir = 0

            for i in range(250, len(data['close']) - 100):
                if cooldown > 0:
                    cooldown -= 1
                    continue

                try:
                    sig = strat.signal_func(i, data)
                except:
                    continue

                if sig is None:
                    continue

                # Skip shorts for crypto
                if is_crypto and sig < 0:
                    continue

                # Avoid repeated signals
                if sig == last_dir:
                    continue
                last_dir = sig

                # Simulate
                outcome, bars, pnl_r = simulate_trade(data, i, sig, strat.sl_atr, strat.tp_atr)
                cooldown = bars + 3

                signals += 1
                total_r += pnl_r

                hour = data['hour'][i]
                day = data['dayofweek'][i]
                session = get_session(hour)

                stats_hour[hour]['n'] += 1
                stats_day[day]['n'] += 1
                stats_session[session]['n'] += 1

                if outcome == 'TP':
                    wins += 1
                    stats_hour[hour]['w'] += 1
                    stats_day[day]['w'] += 1
                    stats_session[session]['w'] += 1
                elif outcome == 'SL':
                    losses += 1

                all_details.append({
                    'symbol': symbol,
                    'strategy': strat.name,
                    'category': strat.category,
                    'timestamp': str(data['time'][i]),
                    'direction': sig,
                    'outcome': outcome,
                    'pnl_r': round(pnl_r, 2),
                    'hour': hour,
                    'day': day,
                    'session': session,
                })

            if signals > 0:
                wr = wins / signals * 100
                ev = total_r / signals
                rr = strat.tp_atr / strat.sl_atr
                breakeven = 100 / (1 + rr)

                all_results.append({
                    'symbol': symbol,
                    'type': config['type'],
                    'strategy': strat.name,
                    'category': strat.category,
                    'signals': signals,
                    'wins': wins,
                    'losses': losses,
                    'win_rate': round(wr, 1),
                    'total_r': round(total_r, 1),
                    'ev_per_trade': round(ev, 3),
                    'rr_ratio': rr,
                    'breakeven_wr': round(breakeven, 1),
                    'spread_pct': round(spread_pct * 100, 3),
                    'stats_session': dict(stats_session),
                })

            if combo_num % 100 == 0:
                print(f"  Progress: {combo_num}/{total_combos} ({combo_num/total_combos*100:.0f}%)")

    mt5.shutdown()

    # Save results
    os.makedirs('logs', exist_ok=True)

    # Full details
    if all_details:
        with open('logs/backtest_all_strategies.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=all_details[0].keys())
            w.writeheader()
            w.writerows(all_details)
        print(f"\n[CSV] Full details: logs/backtest_all_strategies.csv")

    # Rankings
    all_results.sort(key=lambda x: x['ev_per_trade'], reverse=True)

    print("\n" + "=" * 80)
    print("ALL RESULTS - RANKED BY EXPECTED VALUE")
    print("=" * 80)

    print(f"\n{'Symbol':<12} {'Strategy':<18} {'Cat':<10} {'Sigs':>6} {'WR%':>7} {'EV':>8} {'TotalR':>8} {'BE%':>6} Status")
    print("-" * 95)

    winners = []
    for r in all_results:
        is_winner = r['ev_per_trade'] > 0.10 and r['signals'] >= 50
        status = "✓ WIN" if is_winner else ""
        if is_winner:
            winners.append(r)

        print(f"{r['symbol']:<12} {r['strategy']:<18} {r['category']:<10} {r['signals']:>6} {r['win_rate']:>6.1f}% {r['ev_per_trade']:>+7.2f}R {r['total_r']:>+7.1f}R {r['breakeven_wr']:>5.1f}% {status}")

    # Save winners
    if winners:
        # Convert stats_session to string for CSV
        winners_csv = []
        for w in winners:
            w_copy = w.copy()
            w_copy['stats_session'] = str(w['stats_session'])
            winners_csv.append(w_copy)

        with open('logs/backtest_winners.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=winners_csv[0].keys())
            writer.writeheader()
            writer.writerows(winners_csv)
        print(f"\n[CSV] Winners: logs/backtest_winners.csv")

    # Summary
    print("\n" + "=" * 80)
    print("WINNERS SUMMARY (EV > +0.10R AND Signals >= 50)")
    print("=" * 80)

    if winners:
        print(f"\n{len(winners)} winning combinations found:\n")

        # Group by strategy
        by_strat = defaultdict(list)
        for w in winners:
            by_strat[w['strategy']].append(w)

        for strat, items in sorted(by_strat.items(), key=lambda x: -len(x[1])):
            print(f"\n{strat} ({len(items)} symbols):")
            for w in sorted(items, key=lambda x: -x['ev_per_trade']):
                print(f"  {w['symbol']:<12} {w['win_rate']:.1f}% WR, {w['ev_per_trade']:+.2f}R EV, {w['signals']} signals")

                # Session breakdown
                for sess, stats in w['stats_session'].items():
                    if stats['n'] >= 10:
                        sess_wr = stats['w'] / stats['n'] * 100
                        print(f"    {sess:<12}: {stats['n']:>4} trades, {sess_wr:.1f}% WR")
    else:
        print("\nNo winning combinations found!")

    # Top 30 details
    print("\n" + "=" * 80)
    print("TOP 30 COMBINATIONS - SESSION BREAKDOWN")
    print("=" * 80)

    for i, r in enumerate(all_results[:30]):
        print(f"\n{i+1}. {r['symbol']} + {r['strategy']}")
        print(f"   {r['signals']} signals | {r['win_rate']:.1f}% WR | {r['ev_per_trade']:+.2f}R EV")
        for sess, stats in r['stats_session'].items():
            if stats['n'] >= 5:
                sess_wr = stats['w'] / stats['n'] * 100
                print(f"   {sess:<12}: {stats['n']:>4} trades, {sess_wr:.1f}% WR")

    print("\n" + "=" * 80)
    print("BACKTEST COMPLETE")
    print("=" * 80)

    return all_results


if __name__ == "__main__":
    run_backtest()
