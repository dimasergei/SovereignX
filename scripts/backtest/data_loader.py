"""
V5 Backtest Data Loader

Load and prepare historical M5 data for backtesting.

CRITICAL: Live production uses M5 as PRIMARY timeframe.
The backtest MUST use M5 to match live system exactly.

Requirements:
1. Load M5 OHLCV data for all V5 symbols (matching live: 500 bars)
2. Data range: 2023-01-01 to 2024-12-31 (2 years)
3. Preprocessing: indicators, session flags, gap handling
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import logging
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config.asset_class_params import get_asset_class, get_params, ASSET_CLASS_PARAMS

logger = logging.getLogger(__name__)


class BacktestDataLoader:
    """Load and prepare historical data for backtesting."""

    # V5 symbols by asset class
    SYMBOLS = {
        'forex_major': ['EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCAD', 'USDCHF'],
        'forex_cross': ['EURJPY', 'GBPJPY', 'CADJPY', 'AUDJPY', 'EURGBP', 'EURCHF'],
        'crypto': ['BTCUSD', 'ETHUSD', 'SOLUSD', 'XRPUSD'],
        'indices': ['US30', 'US500', 'NAS100'],
        'metals': ['XAUUSD', 'XAGUSD'],
    }

    # All symbols flat list
    ALL_SYMBOLS = [s for symbols in SYMBOLS.values() for s in symbols]

    def __init__(self, data_dir: str = "data/m5"):
        """
        Initialize data loader.

        Args:
            data_dir: Directory containing M5 data files (matching live production)
        """
        self.data_dir = Path(data_dir)
        self.cache: Dict[str, pd.DataFrame] = {}

    def load_symbol(self, symbol: str, start_date: str = "2023-01-01",
                    end_date: str = "2024-12-31") -> Optional[pd.DataFrame]:
        """
        Load and preprocess single symbol data.

        Args:
            symbol: Trading symbol
            start_date: Start date string (YYYY-MM-DD)
            end_date: End date string (YYYY-MM-DD)

        Returns:
            DataFrame with OHLCV + indicators or None if not found
        """
        # Try multiple file formats (M5 timeframe to match live production)
        file_patterns = [
            f"{symbol}.csv",
            f"{symbol.lower()}.csv",
            f"{symbol}_M5.csv",
            f"{symbol.lower()}_m5.csv",
            f"{symbol}.parquet",
            f"{symbol.lower()}.parquet",
        ]

        df = None
        for pattern in file_patterns:
            file_path = self.data_dir / pattern
            if file_path.exists():
                try:
                    if pattern.endswith('.parquet'):
                        df = pd.read_parquet(file_path)
                    else:
                        df = pd.read_csv(file_path, parse_dates=['time'])
                    logger.info(f"Loaded {symbol} from {file_path}")
                    break
                except Exception as e:
                    logger.warning(f"Failed to load {file_path}: {e}")
                    continue

        if df is None:
            logger.warning(f"No data file found for {symbol}")
            return None

        # Standardize column names
        df = self._standardize_columns(df)

        # Set time as index
        if 'time' in df.columns:
            df = df.set_index('time')
        elif 'datetime' in df.columns:
            df = df.set_index('datetime')

        # Filter date range
        df = df[start_date:end_date]

        if len(df) == 0:
            logger.warning(f"No data for {symbol} in range {start_date} to {end_date}")
            return None

        # Handle gaps (forward fill max 20 bars = 100 mins on M5, ~1.5 hours)
        df = self._handle_gaps(df, max_gap_bars=20)

        # Remove weekends and major holidays
        df = self._remove_non_trading_days(df)

        # Add technical indicators
        df = self.add_indicators(df, symbol)

        # Add session flags
        df = self._add_session_flags(df, symbol)

        # Cache for reuse
        self.cache[symbol] = df

        return df

    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names to lowercase."""
        column_map = {
            'Time': 'time',
            'DateTime': 'time',
            'datetime': 'time',
            'Open': 'open',
            'High': 'high',
            'Low': 'low',
            'Close': 'close',
            'Volume': 'volume',
            'Spread': 'spread',
        }
        df = df.rename(columns=column_map)
        return df

    def _handle_gaps(self, df: pd.DataFrame, max_gap_bars: int = 20) -> pd.DataFrame:
        """
        Handle gaps in M5 data.

        Forward fill for gaps up to max_gap_bars (20 bars = 100 mins), drop larger gaps.
        M5 timeframe: each bar is 5 minutes.
        """
        if not isinstance(df.index, pd.DatetimeIndex):
            return df

        # Resample to 5-minute intervals and forward fill small gaps
        df = df.resample('5min').ffill(limit=max_gap_bars)

        # Remove rows that are still NaN (gaps too large)
        df = df.dropna(subset=['close'])

        return df

    def _remove_non_trading_days(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove weekends and holidays."""
        if not isinstance(df.index, pd.DatetimeIndex):
            return df

        # Remove weekends (Saturday=5, Sunday=6)
        df = df[df.index.dayofweek < 5]

        return df

    def add_indicators(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """
        Add technical indicators matching V5 config.

        Indicators added:
        - ATR(14)
        - ADX(14) with +DI/-DI
        - RSI (asset-class specific period)
        - EMA(8), EMA(21), EMA(55), EMA(200)
        - Z-score (20-period)
        - Momentum (5-bar)
        """
        df = df.copy()

        # Get asset-class specific params
        params = get_params(symbol)
        rsi_period = params.get('rsi_period', 14)

        # ATR(14)
        df['atr'] = self._calculate_atr(df, period=14)

        # ADX(14) with DI
        df['adx'], df['plus_di'], df['minus_di'] = self._calculate_adx(df, period=14)

        # RSI (asset-class specific)
        df['rsi'] = self._calculate_rsi(df['close'], period=rsi_period)

        # Also add standard RSI(14) for comparison
        if rsi_period != 14:
            df['rsi14'] = self._calculate_rsi(df['close'], period=14)

        # EMAs
        df['ema8'] = df['close'].ewm(span=8, adjust=False).mean()
        df['ema20'] = df['close'].ewm(span=20, adjust=False).mean()
        df['ema21'] = df['close'].ewm(span=21, adjust=False).mean()
        df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()
        df['ema55'] = df['close'].ewm(span=55, adjust=False).mean()
        df['ema200'] = df['close'].ewm(span=200, adjust=False).mean()

        # Z-score (20-period)
        ma20 = df['close'].rolling(20).mean()
        std20 = df['close'].rolling(20).std()
        df['zscore'] = (df['close'] - ma20) / std20

        # 5-bar momentum
        df['momentum_5'] = (df['close'] - df['close'].shift(5)) / df['close'].shift(5) * 100

        # EMA50 slope (10-bar)
        df['ema50_slope'] = (df['ema50'] - df['ema50'].shift(10)) / df['ema50'].shift(10) * 100

        # Reversal candle detection
        df['bullish_reversal'] = (df['close'] > df['close'].shift(1)) & (df['low'] < df['low'].shift(1))
        df['bearish_reversal'] = (df['close'] < df['close'].shift(1)) & (df['high'] > df['high'].shift(1))

        # Range detection (10-bar)
        df['range_high_10'] = df['high'].rolling(10).max()
        df['range_low_10'] = df['low'].rolling(10).min()

        # Volume spike (if volume available)
        if 'volume' in df.columns:
            vol_ma = df['volume'].rolling(20).mean()
            df['volume_spike'] = df['volume'] > (vol_ma * 1.5)
        else:
            df['volume_spike'] = False

        return df

    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Average True Range."""
        high = df['high']
        low = df['low']
        close = df['close']

        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))

        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(period).mean()

        return atr

    def _calculate_adx(self, df: pd.DataFrame, period: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Calculate ADX with +DI and -DI."""
        high = df['high'].values
        low = df['low'].values
        close = df['close'].values

        # True Range
        tr = np.zeros(len(high))
        tr[1:] = np.maximum(
            high[1:] - low[1:],
            np.maximum(
                np.abs(high[1:] - close[:-1]),
                np.abs(low[1:] - close[:-1])
            )
        )

        # Directional Movement
        up_move = np.zeros(len(high))
        down_move = np.zeros(len(high))
        up_move[1:] = high[1:] - high[:-1]
        down_move[1:] = low[:-1] - low[1:]

        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)

        # Wilder smoothing
        atr = self._wilder_smooth(tr, period)
        plus_di = 100 * self._wilder_smooth(plus_dm, period) / np.maximum(atr, 1e-10)
        minus_di = 100 * self._wilder_smooth(minus_dm, period) / np.maximum(atr, 1e-10)

        # ADX
        dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        adx = self._wilder_smooth(dx, period)

        return pd.Series(adx, index=df.index), pd.Series(plus_di, index=df.index), pd.Series(minus_di, index=df.index)

    def _wilder_smooth(self, data: np.ndarray, period: int) -> np.ndarray:
        """Wilder's smoothing method."""
        result = np.zeros_like(data, dtype=float)
        if len(data) < period:
            return result

        result[period - 1] = np.mean(data[:period])

        for i in range(period, len(data)):
            result[i] = (result[i - 1] * (period - 1) + data[i]) / period

        return result

    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI."""
        delta = prices.diff()

        gains = delta.where(delta > 0, 0)
        losses = (-delta).where(delta < 0, 0)

        avg_gain = gains.rolling(period).mean()
        avg_loss = losses.rolling(period).mean()

        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))

        return rsi

    def _add_session_flags(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Add session flags based on asset class."""
        df = df.copy()

        params = get_params(symbol)
        asset_class = get_asset_class(symbol)

        # Initialize session columns
        df['in_primary_session'] = False
        df['in_secondary_session'] = False
        df['in_blackout'] = False
        df['session_type'] = 'outside'

        if not isinstance(df.index, pd.DatetimeIndex):
            return df

        hour = df.index.hour
        minute = df.index.minute
        current_minutes = hour * 60 + minute

        # Primary session
        primary_start = params.get('session_primary_start')
        primary_end = params.get('session_primary_end')
        if primary_start and primary_end:
            start_mins = primary_start[0] * 60 + primary_start[1]
            end_mins = primary_end[0] * 60 + primary_end[1]
            df['in_primary_session'] = (current_minutes >= start_mins) & (current_minutes < end_mins)
            df.loc[df['in_primary_session'], 'session_type'] = 'primary'

        # Secondary session
        secondary_start = params.get('session_secondary_start')
        secondary_end = params.get('session_secondary_end')
        if secondary_start and secondary_end:
            start_mins = secondary_start[0] * 60 + secondary_start[1]
            end_mins = secondary_end[0] * 60 + secondary_end[1]
            df['in_secondary_session'] = (current_minutes >= start_mins) & (current_minutes < end_mins)
            df.loc[df['in_secondary_session'], 'session_type'] = 'secondary'

        # Blackout period
        blackout_start = params.get('session_blackout_start')
        blackout_end = params.get('session_blackout_end')
        if blackout_start and blackout_end:
            start_mins = blackout_start[0] * 60 + blackout_start[1]
            end_mins = blackout_end[0] * 60 + blackout_end[1]

            # Handle overnight blackout
            if start_mins > end_mins:
                df['in_blackout'] = (current_minutes >= start_mins) | (current_minutes < end_mins)
            else:
                df['in_blackout'] = (current_minutes >= start_mins) & (current_minutes < end_mins)
            df.loc[df['in_blackout'], 'session_type'] = 'blackout'

        # Is tradeable (in session and not in blackout)
        df['is_tradeable_session'] = (
            (df['in_primary_session'] | df['in_secondary_session']) &
            ~df['in_blackout']
        )

        # Special case: crypto 24/7 but with confidence penalty
        if asset_class == 'crypto':
            df['is_tradeable_session'] = True
            df['session_confidence_multiplier'] = np.where(
                df['in_primary_session'], 1.0, 0.85  # 85% confidence outside primary
            )
        else:
            df['session_confidence_multiplier'] = 1.0

        return df

    def load_all(self, start_date: str = "2023-01-01",
                 end_date: str = "2024-12-31") -> Dict[str, pd.DataFrame]:
        """
        Load all V5 symbols.

        Returns:
            Dictionary mapping symbol to DataFrame
        """
        data = {}

        for symbol in self.ALL_SYMBOLS:
            df = self.load_symbol(symbol, start_date, end_date)
            if df is not None and len(df) > 0:
                data[symbol] = df
                logger.info(f"Loaded {symbol}: {len(df)} bars")
            else:
                logger.warning(f"Skipping {symbol}: no data")

        logger.info(f"Loaded {len(data)}/{len(self.ALL_SYMBOLS)} symbols")
        return data

    def get_train_test_split(self, df: pd.DataFrame,
                              train_end: str = "2024-06-30") -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split into train and test sets.

        Args:
            df: Full DataFrame
            train_end: End date for training period

        Returns:
            (train_df, test_df) tuple
        """
        train_df = df[:train_end]
        test_df = df[train_end:]

        return train_df, test_df

    def get_all_train_test(self, data: Dict[str, pd.DataFrame],
                           train_end: str = "2024-06-30") -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
        """
        Split all symbols into train and test sets.

        Args:
            data: Dictionary of DataFrames
            train_end: End date for training period

        Returns:
            (train_data, test_data) tuple of dictionaries
        """
        train_data = {}
        test_data = {}

        for symbol, df in data.items():
            train_df, test_df = self.get_train_test_split(df, train_end)
            if len(train_df) > 0:
                train_data[symbol] = train_df
            if len(test_df) > 0:
                test_data[symbol] = test_df

        return train_data, test_data


def load_from_mt5_pickle(pickle_path: str = "mt5_ohlcv_raw.pkl") -> Dict[str, pd.DataFrame]:
    """
    Load data from MT5 pickle file if available.

    Args:
        pickle_path: Path to the pickle file

    Returns:
        Dictionary mapping symbol to DataFrame
    """
    import pickle

    try:
        with open(pickle_path, 'rb') as f:
            data = pickle.load(f)
        logger.info(f"Loaded data from {pickle_path}")
        return data
    except Exception as e:
        logger.warning(f"Could not load from pickle: {e}")
        return {}


if __name__ == "__main__":
    # Test the data loader
    logging.basicConfig(level=logging.INFO)

    # Use M5 data directory (matching live production)
    loader = BacktestDataLoader("data/m5")

    # Try loading EURUSD as a test
    df = loader.load_symbol("EURUSD")
    if df is not None:
        print(f"Loaded EURUSD: {len(df)} M5 bars")
        print(f"Columns: {df.columns.tolist()}")
        print(f"Date range: {df.index.min()} to {df.index.max()}")
        print(f"Timeframe: M5 (5-minute bars) - matching live production")
        print(df.tail())
    else:
        print("No EURUSD M5 data found")
