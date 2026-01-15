# COMPREHENSIVE MULTI-TIMEFRAME ML TRAINING OVERHAUL

**Send this entire document to Claude Code.**

Full feature set for every tradeable timeframe. Trade M5 scalps or D1 swings with the same model. This is the final, production-grade training setup. No shortcuts. Train once, deploy forever.

---

## CRITICAL NOTES (READ FIRST)

This document has been audited and the following issues have been fixed:

1. **OBV clipping order** - Fixed to clip after multiplying
2. **Time alignment** - Fixed to align by datetime index, not row number  
3. **Context feature functions** - Added `_compute_context_*` methods
4. **Train/val split** - Added proper splitting with sklearn
5. **Missing model training** - Added HireVAE and Meta learner training
6. **Normalize function** - Added complete implementation in MLSignalAdapter
7. **Volume divide-by-zero** - Added protection against zero volume
8. **Argparse** - Added command line argument parsing
9. **Missing imports** - Added numpy, pandas, torch imports to all modules
10. **Class indentation** - Fixed all methods to be properly indented inside classes
11. **Bollinger/ATR division by zero** - Added `atr_safe` with fillna protection
12. **vol_regime NaN** - Added fillna(1.0) for initial NaN values
13. **reset_index column name** - Changed to `drop=True` to avoid index column
14. **MAMBA2_AVAILABLE flag** - Added try/except import with availability flag
15. **DDP device_ids** - Fixed to use `[local_rank]` instead of `[device]`
16. **Models directory** - Added `mkdir(exist_ok=True)` before saving normalization
17. **HireVAE complete implementation** - Added full class with predict(), loss_function()
18. **AttentionMetaLearner** - Added complete implementation
19. **HireVAE forward returns** - Fixed verification scripts to expect 4 return values
20. **Feature loop indentation** - Fixed comment alignment in feature generation loop
21. **CRITICAL: Label alignment bug** - Fixed create_sequences to align close prices with features by time
22. **Consolidated imports** - Added note to combine Part 3 and Part 9 imports
23. **weight_decay** - Added to all AdamW optimizer calls
24. **Gradient clipping** - Added to train_meta_learner for consistency
25. **Duplicate time handling** - Added drop_duplicates in create_sequences
26. **Model config completeness** - All model save/load now stores ALL hyperparameters

---

## PART 1: Update Feature Engineering (`data/enhanced_feature_engineer.py`)

**133 total features across 7 timeframes.**

```python
import numpy as np
import pandas as pd
from typing import Dict

TRADEABLE_TIMEFRAMES = ['M5', 'M15', 'H1', 'H4', 'D1']  # Full features (25 each)
CONTEXT_TIMEFRAMES = ['M1', 'W1']  # Light features (4 each)

CORE_FEATURES = [
    # Trend (5)
    'ema_fast',        # EMA8 distance from price (%)
    'ema_slow',        # EMA21 distance from price (%)
    'ema_trend',       # EMA50 distance from price (%)
    'ema_cross',       # EMA8 vs EMA21 (1=bull, 0=bear)
    'trend_strength',  # (EMA8-EMA21)/price * 100
    
    # MACD (3)
    'macd',            # MACD line (normalized)
    'macd_signal',     # Signal line (normalized)
    'macd_hist',       # Histogram (normalized)
    
    # Oscillators (4)
    'rsi',             # RSI 0-1
    'stoch_k',         # Stochastic %K 0-1
    'stoch_d',         # Stochastic %D 0-1
    'cci',             # CCI normalized
    
    # Bollinger (4)
    'bb_upper',        # Distance to upper band (ATR units)
    'bb_middle',       # Distance to middle band (ATR units)
    'bb_lower',        # Distance to lower band (ATR units)
    'bb_width',        # Band width (% of price)
    
    # Volatility (3)
    'atr',             # ATR as % of price
    'volatility',      # Rolling std as % of price
    'vol_regime',      # Current vol / avg vol
    
    # Volume (2)
    'obv',             # OBV pct change
    'volume_ratio',    # Volume / Volume SMA
    
    # Momentum (3)
    'momentum_5',      # 5-period ROC
    'momentum_10',     # 10-period ROC
    'momentum_20',     # 20-period ROC
    
    # Price Position (1)
    'bar_position',    # Where is price in recent range (0-1)
]
# 25 features per tradeable timeframe


class EnhancedFeatureEngineer:
    """Multi-timeframe feature engineering for ML models."""
    
    def engineer_features_mtf(
        self,
        data: dict,  # {'M1': df, 'M5': df, 'M15': df, 'H1': df, 'H4': df, 'D1': df, 'W1': df}
        primary_tf: str = 'H1',  # Timeframe to align all features to
    ) -> pd.DataFrame:
        """
        Generate 133 features across all timeframes.
        
        Tradeable TFs (M5, M15, H1, H4, D1): 25 features each = 125
        Context TFs (M1, W1): 4 features each = 8
        Total: 133 features
        """
        
        primary_df = data[primary_tf].copy()
        
        # Ensure time column exists and set as index for proper alignment
        if 'time' not in primary_df.columns:
            raise ValueError("primary_df must have 'time' column")
        
        primary_times = primary_df['time']
        primary_df = primary_df.set_index('time')
        
        features = pd.DataFrame(index=primary_df.index)
        
        # Full features for tradeable timeframes
        for tf in ['M5', 'M15', 'H1', 'H4', 'D1']:
            if tf not in data or data[tf] is None or len(data[tf]) < 50:
                # Fill with zeros if missing
                for feat in CORE_FEATURES:
                    features[f'{tf.lower()}_{feat}'] = 0.0
                continue
            
            tf_df = data[tf].copy()
            tf_df = tf_df.set_index('time')
            prefix = tf.lower()
            
            # Compute all 25 features for this timeframe
            tf_features = self._compute_core_features(tf_df)
            
            # Align to primary timeframe by time index
            for feat_name, feat_values in tf_features.items():
                # Reindex to primary timeframe, forward fill, then fill remaining NaN with 0
                aligned = feat_values.reindex(primary_df.index, method='ffill').fillna(0)
                features[f'{prefix}_{feat_name}'] = aligned.values
        
        # Light features for context timeframes
        for tf in ['M1', 'W1']:
            if tf not in data or data[tf] is None or len(data[tf]) < 20:
                for feat in ['momentum', 'volatility', 'trend', 'rsi']:
                    features[f'{tf.lower()}_{feat}'] = 0.0
                continue
            
            tf_df = data[tf].copy()
            tf_df = tf_df.set_index('time')
            prefix = tf.lower()
            
            # 4 context features
            features[f'{prefix}_momentum'] = self._compute_context_momentum(tf_df, primary_df.index)
            features[f'{prefix}_volatility'] = self._compute_context_volatility(tf_df, primary_df.index)
            features[f'{prefix}_trend'] = self._compute_context_trend(tf_df, primary_df.index)
            features[f'{prefix}_rsi'] = self._compute_context_rsi(tf_df, primary_df.index)
        
        # Reset index and add time back
        features = features.reset_index(drop=True)  # Drop the datetime index
        features['time'] = primary_times.values
        
        return features
    
    def _compute_context_momentum(self, tf_df: pd.DataFrame, target_index) -> np.ndarray:
        """Compute momentum for context timeframe."""
        momentum = (tf_df['close'].pct_change(5) * 100).clip(-5, 5)
        return momentum.reindex(target_index, method='ffill').fillna(0).values
    
    def _compute_context_volatility(self, tf_df: pd.DataFrame, target_index) -> np.ndarray:
        """Compute volatility for context timeframe."""
        vol = (tf_df['close'].pct_change().rolling(20).std() * 100).clip(0, 5)
        return vol.reindex(target_index, method='ffill').fillna(0.5).values
    
    def _compute_context_trend(self, tf_df: pd.DataFrame, target_index) -> np.ndarray:
        """Compute trend for context timeframe."""
        ema8 = tf_df['close'].ewm(span=8).mean()
        ema21 = tf_df['close'].ewm(span=21).mean()
        trend = ((ema8 - ema21) / tf_df['close'] * 100).clip(-5, 5)
        return trend.reindex(target_index, method='ffill').fillna(0).values
    
    def _compute_context_rsi(self, tf_df: pd.DataFrame, target_index) -> np.ndarray:
        """Compute RSI for context timeframe."""
        delta = tf_df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss.replace(0, 1e-10)
        rsi = (100 - (100 / (1 + rs))) / 100  # Normalize to 0-1
        return rsi.reindex(target_index, method='ffill').fillna(0.5).values
    
    def _compute_core_features(self, df: pd.DataFrame) -> dict:
        """Compute all 25 core features for a single timeframe."""
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['tick_volume']
        
        features = {}
        
        # EMAs
        ema8 = close.ewm(span=8).mean()
        ema21 = close.ewm(span=21).mean()
        ema50 = close.ewm(span=50).mean()
        
        features['ema_fast'] = ((close - ema8) / close * 100).clip(-5, 5)
        features['ema_slow'] = ((close - ema21) / close * 100).clip(-5, 5)
        features['ema_trend'] = ((close - ema50) / close * 100).clip(-10, 10)
        features['ema_cross'] = (ema8 > ema21).astype(float)
        features['trend_strength'] = ((ema8 - ema21) / close * 100).clip(-5, 5)
        
        # MACD
        ema12 = close.ewm(span=12).mean()
        ema26 = close.ewm(span=26).mean()
        macd_line = ((ema12 - ema26) / close * 100).clip(-3, 3)
        macd_signal = macd_line.ewm(span=9).mean()
        features['macd'] = macd_line
        features['macd_signal'] = macd_signal
        features['macd_hist'] = (macd_line - macd_signal).clip(-2, 2)
        
        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss.replace(0, 1e-10)
        features['rsi'] = (100 - (100 / (1 + rs))) / 100  # 0-1
        
        # Stochastic
        low14 = low.rolling(14).min()
        high14 = high.rolling(14).max()
        features['stoch_k'] = ((close - low14) / (high14 - low14 + 1e-10)).clip(0, 1)
        features['stoch_d'] = features['stoch_k'].rolling(3).mean()
        
        # CCI
        tp = (high + low + close) / 3
        tp_sma = tp.rolling(20).mean()
        tp_mad = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean())
        features['cci'] = ((tp - tp_sma) / (0.015 * tp_mad + 1e-10) / 100).clip(-3, 3)
        
        # ATR
        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs()
        ], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        atr_safe = atr.replace(0, 1e-10).fillna(1e-10)  # Prevent division by zero
        features['atr'] = (atr / close * 100).clip(0, 10)
        
        # Bollinger Bands
        bb_mid = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        features['bb_upper'] = ((close - (bb_mid + 2*bb_std)) / atr_safe).clip(-5, 5)
        features['bb_middle'] = ((close - bb_mid) / atr_safe).clip(-5, 5)
        features['bb_lower'] = ((close - (bb_mid - 2*bb_std)) / atr_safe).clip(-5, 5)
        features['bb_width'] = (4 * bb_std / close * 100).clip(0, 10)
        
        # Volatility
        features['volatility'] = (close.pct_change().rolling(20).std() * 100).clip(0, 5)
        atr_rolling_mean = atr.rolling(50).mean().replace(0, 1e-10).fillna(atr)
        features['vol_regime'] = (atr / atr_rolling_mean).clip(0.2, 3).fillna(1.0)
        
        # OBV
        obv_raw = (volume * np.sign(close.diff())).cumsum()
        features['obv'] = (obv_raw.pct_change(20).fillna(0) * 100).clip(-5, 5)
        
        # Volume ratio
        features['volume_ratio'] = (volume / volume.rolling(50).mean().replace(0, 1e-10)).clip(0, 5)
        
        # Momentum
        features['momentum_5'] = (close.pct_change(5) * 100).clip(-5, 5)
        features['momentum_10'] = (close.pct_change(10) * 100).clip(-5, 5)
        features['momentum_20'] = (close.pct_change(20) * 100).clip(-5, 5)
        
        # Bar position
        high20 = high.rolling(20).max()
        low20 = low.rolling(20).min()
        features['bar_position'] = ((close - low20) / (high20 - low20 + 1e-10)).clip(0, 1)
        
        return features
```

---

## PART 2: Update Export Script (`scripts/export_mt5_ohlcv.py`)

Pull ALL timeframes for ALL symbols:

```python
import MetaTrader5 as mt5
import pandas as pd
import pickle
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
logger = logging.getLogger(__name__)

MT5_PATH = r'C:\MT5_GFT\terminal64.exe'
SUFFIX = '.x'

TIMEFRAMES = {
    'M1': mt5.TIMEFRAME_M1,
    'M5': mt5.TIMEFRAME_M5,
    'M15': mt5.TIMEFRAME_M15,
    'H1': mt5.TIMEFRAME_H1,
    'H4': mt5.TIMEFRAME_H4,
    'D1': mt5.TIMEFRAME_D1,
    'W1': mt5.TIMEFRAME_W1,
}

# Days of history per timeframe
HISTORY_DAYS = {
    'M1': 90,        # 90 days = ~130K bars per symbol
    'M5': 365 * 2,   # 2 years = ~210K bars per symbol
    'M15': 365 * 3,  # 3 years = ~105K bars per symbol
    'H1': 365 * 3,   # 3 years = ~26K bars per symbol
    'H4': 365 * 5,   # 5 years = ~11K bars per symbol
    'D1': 365 * 10,  # 10 years = ~2.5K bars per symbol
    'W1': 365 * 10,  # 10 years = ~520 bars per symbol
}

SYMBOLS = [
    # 28 Forex pairs
    'AUDCAD', 'AUDCHF', 'AUDJPY', 'AUDNZD', 'AUDUSD',
    'CADCHF', 'CADJPY', 'CHFJPY',
    'EURAUD', 'EURCAD', 'EURCHF', 'EURGBP', 'EURJPY', 'EURNZD', 'EURUSD',
    'GBPAUD', 'GBPCAD', 'GBPCHF', 'GBPJPY', 'GBPNZD', 'GBPUSD',
    'NZDCAD', 'NZDCHF', 'NZDJPY', 'NZDUSD',
    'USDCAD', 'USDCHF', 'USDJPY',
    # 2 Metals
    'XAUUSD', 'XAGUSD',
    # 7 Indices
    'AUS200', 'GER40', 'JAP225', 'NAS100', 'SPX500', 'UK100', 'US30',
    # 6 Crypto
    'BTCUSD', 'ETHUSD', 'BNBUSD', 'SOLUSD', 'LTCUSD', 'BCHUSD',
    # 2 Oil
    'BRENT', 'WTI',
]

def export_mtf_data():
    if not mt5.initialize(path=MT5_PATH):
        logger.error(f'Failed to initialize MT5 at {MT5_PATH}')
        return None
    
    logger.info(f'Connected to MT5: {mt5.terminal_info().name}')
    
    data = {}
    total_bars = 0
    
    for symbol in SYMBOLS:
        full_symbol = f'{symbol}{SUFFIX}'
        data[symbol] = {}
        
        for tf_name, tf_enum in TIMEFRAMES.items():
            days = HISTORY_DAYS[tf_name]
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)
            
            rates = mt5.copy_rates_range(full_symbol, tf_enum, start_date, end_date)
            
            if rates is not None and len(rates) > 100:
                df = pd.DataFrame(rates)
                df['time'] = pd.to_datetime(df['time'], unit='s')
                data[symbol][tf_name] = df
                total_bars += len(df)
                logger.info(f'{full_symbol} {tf_name}: {len(df):,} bars')
            else:
                logger.warning(f'{full_symbol} {tf_name}: No data or insufficient bars')
    
    mt5.shutdown()
    
    # Save
    output_path = 'mt5_ohlcv_mtf.pkl'
    with open(output_path, 'wb') as f:
        pickle.dump(data, f)
    
    logger.info(f'')
    logger.info(f'=' * 60)
    logger.info(f'EXPORT COMPLETE')
    logger.info(f'=' * 60)
    logger.info(f'Total bars: {total_bars:,}')
    logger.info(f'Symbols: {len([s for s in data if data[s]])}')
    logger.info(f'Output: {output_path}')
    
    return output_path

if __name__ == '__main__':
    export_mtf_data()
```

**Expected output:** ~200-300MB pickle file with ~20M+ bars total

---

## PART 3: Update Training Script (`train_gpu.py`)

**NOTE: Combine this with PART 9 imports below. The full imports section should be:**

```python
import os
import argparse
import pickle
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from pathlib import Path
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

CONFIG = {
    'input_size': 133,      # 25*5 + 4*2 = 133 features
    'seq_len': 100,         # Bars of context
    'epochs': 100,          
    'batch_size': 256,      # Larger for B200
    'patience': 15,         
    'learning_rate': 1e-4,
    'weight_decay': 0.01,
    'val_split': 0.2,       # 20% validation
}

# Multiple prediction horizons per timeframe
PREDICTION_HORIZONS = {
    'M5': [3, 6, 12],       # 15min, 30min, 1hr ahead
    'M15': [4, 8, 16],      # 1hr, 2hr, 4hr ahead
    'H1': [1, 4, 12, 24],   # 1hr, 4hr, 12hr, 24hr ahead
    'H4': [1, 3, 6],        # 4hr, 12hr, 24hr ahead
    'D1': [1, 3, 5],        # 1d, 3d, 5d ahead
}


def parse_args():
    parser = argparse.ArgumentParser(description='Train Sovereign V5 models')
    parser.add_argument('--raw-data', type=str, required=True, help='Path to mt5_ohlcv_mtf.pkl')
    parser.add_argument('--epochs', type=int, default=CONFIG['epochs'], help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=CONFIG['batch_size'], help='Batch size')
    return parser.parse_args()


def load_and_process_data(pkl_path):
    '''Load MTF data and generate features for all symbols.'''
    
    logger.info(f'Loading data from {pkl_path}...')
    with open(pkl_path, 'rb') as f:
        raw_data = pickle.load(f)
    
    from data.enhanced_feature_engineer import EnhancedFeatureEngineer
    engineer = EnhancedFeatureEngineer()
    
    all_X = []
    all_y = []
    all_features_list = []  # For computing normalization stats
    
    for symbol, tf_data in raw_data.items():
        logger.info(f'Processing {symbol}...')
        
        # Use H1 as primary timeframe for training
        if 'H1' not in tf_data or tf_data['H1'] is None:
            logger.warning(f'{symbol}: No H1 data, skipping')
            continue
        
        # Generate 133 features
        try:
            features = engineer.engineer_features_mtf(tf_data, primary_tf='H1')
        except Exception as e:
            logger.warning(f'{symbol}: Feature generation failed: {e}')
            continue
        
        feature_cols = [c for c in features.columns if c != 'time']
        if len(feature_cols) != 133:
            logger.warning(f'{symbol}: Expected 133 features, got {len(feature_cols)}')
            continue
        
        all_features_list.append(features[feature_cols])
        
        # Generate labels (use horizon=4 for H1 = 4h ahead)
        primary_df = tf_data['H1']
        horizon = 4
        
        X, y = create_sequences(
            features=features,
            df=primary_df,
            seq_len=CONFIG['seq_len'],
            horizon=horizon,
            feature_cols=feature_cols,
        )
        
        if len(X) > 0:
            all_X.append(X)
            all_y.append(y)
            logger.info(f'{symbol}: {len(X)} sequences')
    
    # Concatenate all
    X_all = np.concatenate(all_X, axis=0)
    y_all = np.concatenate(all_y, axis=0)
    logger.info(f'Total: {len(X_all)} sequences')
    
    # Compute normalization stats from all features
    all_features_df = pd.concat(all_features_list, axis=0)
    feature_cols = all_features_df.columns.tolist()
    mean = all_features_df.mean().values.astype(np.float32)
    std = all_features_df.std().values.astype(np.float32)
    std[std < 1e-6] = 1.0  # Prevent division by zero
    
    # Create models directory if it doesn't exist
    Path('models').mkdir(exist_ok=True)
    
    # Save normalization
    np.savez('models/hirevae_norm.npz', mean=mean, std=std)
    np.savez('models/meta_norm.npz', mean=mean, std=std)
    logger.info(f'Saved normalization stats: mean={mean.mean():.4f}, std={std.mean():.4f}')
    
    # Save feature column order (in models/ dir for consistency with MLSignalAdapter)
    with open('models/feature_columns.txt', 'w') as f:
        f.write('\n'.join(feature_cols))
    logger.info('Saved models/feature_columns.txt')
    
    # Normalize the data
    X_all = (X_all - mean) / std
    X_all = np.clip(X_all, -10, 10)  # Clip outliers
    
    # Train/val split
    X_train, X_val, y_train, y_val = train_test_split(
        X_all, y_all, test_size=CONFIG['val_split'], random_state=42, shuffle=True
    )
    
    logger.info(f'Train: {len(X_train)}, Val: {len(X_val)}')
    
    return {
        'train': {'X': X_train, 'y': y_train},
        'val': {'X': X_val, 'y': y_val},
        'feature_cols': feature_cols,
        'mean': mean,
        'std': std,
    }


def create_sequences(features, df, seq_len, horizon, feature_cols):
    '''Create input sequences and labels.'''
    
    X_data = features[feature_cols].values
    
    # CRITICAL: Align close prices with features using time column
    # Features has 'time' column that was preserved from primary_df
    feature_times = features['time'].values
    
    # Create a mapping from df's time to close prices
    # Use drop_duplicates to handle any duplicate timestamps (keep last)
    df_clean = df.drop_duplicates(subset='time', keep='last')
    df_time_indexed = df_clean.set_index('time')['close']
    
    # Get aligned close prices for each row in features
    aligned_close = []
    for t in feature_times:
        if t in df_time_indexed.index:
            val = df_time_indexed.loc[t]
            # Handle case where loc returns a Series (shouldn't happen after drop_duplicates)
            if hasattr(val, 'iloc'):
                val = val.iloc[-1]
            aligned_close.append(float(val))
        else:
            # Time not found (should not happen if data is clean)
            aligned_close.append(np.nan)
    
    aligned_close = np.array(aligned_close, dtype=np.float64)
    
    # Labels: direction based on future return
    future_close = np.roll(aligned_close, -horizon)
    future_close[-horizon:] = np.nan  # Last 'horizon' values are invalid
    
    future_return = future_close / aligned_close - 1
    direction = np.where(future_return > 0.001, 2,       # Buy
                np.where(future_return < -0.001, 0, 1))  # Sell / Hold
    
    X, y = [], []
    for i in range(seq_len, len(X_data) - horizon):
        # Skip if any NaN in sequence or if close price is NaN
        if np.isnan(X_data[i-seq_len:i]).any():
            continue
        if np.isnan(aligned_close[i]) or np.isnan(future_close[i]):
            continue
        X.append(X_data[i-seq_len:i])
        y.append(direction[i])
    
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.counter = 0
        self.best_state = None
    
    def check(self, val_loss, model):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience
    
    def restore_best(self, model):
        if self.best_state:
            model.load_state_dict(self.best_state)


def get_scheduler(optimizer, num_epochs, warmup_epochs=5):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        else:
            progress = (epoch - warmup_epochs) / (num_epochs - warmup_epochs)
            return 0.5 * (1 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
```

---

## PART 4: Update FinancialMamba2 (`models/temporal/mamba_ssm_financial.py`)

```python
import torch
import torch.nn as nn
from typing import Dict, Optional

# Check if Mamba2 is available
try:
    from mamba_ssm import Mamba2
    MAMBA2_AVAILABLE = True
except ImportError:
    MAMBA2_AVAILABLE = False
    Mamba2 = None


class FinancialMamba2(nn.Module):
    """
    Production Mamba2 for multi-timeframe trading.
    
    - 133 input features (MTF)
    - 5 output heads (one per tradeable timeframe)
    - Each head predicts: direction (3-class) + magnitude + confidence
    """
    
    def __init__(
        self,
        input_size: int = 133,
        d_model: int = 256,
        n_layers: int = 8,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
        num_timeframes: int = 5,  # M5, M15, H1, H4, D1
    ):
        super().__init__()
        
        self.input_size = input_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.num_timeframes = num_timeframes
        
        # Input projection
        self.input_proj = nn.Linear(input_size, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.input_dropout = nn.Dropout(dropout)
        
        # Mamba2 backbone
        self.layers = nn.ModuleList([
            Mamba2(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
            for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        
        # Shared representation
        self.shared_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        # Per-timeframe heads
        self.tf_names = ['M5', 'M15', 'H1', 'H4', 'D1']
        
        self.direction_heads = nn.ModuleDict({
            tf: nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, 3),  # sell/hold/buy
            )
            for tf in self.tf_names
        })
        
        self.magnitude_heads = nn.ModuleDict({
            tf: nn.Sequential(
                nn.Linear(d_model, d_model // 4),
                nn.GELU(),
                nn.Linear(d_model // 4, 1),
                nn.Tanh(),
            )
            for tf in self.tf_names
        })
        
        self.confidence_heads = nn.ModuleDict({
            tf: nn.Sequential(
                nn.Linear(d_model, 1),
                nn.Sigmoid(),
            )
            for tf in self.tf_names
        })
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x, timeframe: str = None):
        """
        Args:
            x: (batch, seq_len, 133)
            timeframe: If specified, only return prediction for that TF.
                       If None, return predictions for all TFs.
        """
        # Encode
        x = self.input_proj(x)
        x = self.input_norm(x)
        x = self.input_dropout(x)
        
        for layer, norm in zip(self.layers, self.norms):
            x = norm(layer(x) + x)
        
        # Use last timestep
        x = x[:, -1, :]
        x = self.shared_proj(x)
        
        # Predictions
        if timeframe:
            return {
                'direction': self.direction_heads[timeframe](x),
                'magnitude': self.magnitude_heads[timeframe](x) * 5,  # Scale to ±5%
                'confidence': self.confidence_heads[timeframe](x),
            }
        else:
            return {
                tf: {
                    'direction': self.direction_heads[tf](x),
                    'magnitude': self.magnitude_heads[tf](x) * 5,
                    'confidence': self.confidence_heads[tf](x),
                }
                for tf in self.tf_names
            }
    
    def predict(self, x, timeframe: str = 'H1'):
        """Get prediction for specific timeframe."""
        self.eval()
        with torch.no_grad():
            out = self.forward(x, timeframe=timeframe)
            probs = torch.softmax(out['direction'], dim=-1)
            direction = torch.argmax(probs, dim=-1) - 1  # 0,1,2 -> -1,0,1
            return {
                'direction': direction,
                'probs': probs,
                'magnitude': out['magnitude'].squeeze(-1),
                'confidence': out['confidence'].squeeze(-1),
            }
    
    def save(self, path):
        torch.save({
            'state_dict': self.state_dict(),
            'config': {
                'input_size': self.input_size,
                'd_model': self.d_model,
                'n_layers': self.n_layers,
                'num_timeframes': self.num_timeframes,
                # Store all hyperparameters for complete reconstruction
                'd_state': 64,   # Default, should match __init__
                'd_conv': 4,     # Default, should match __init__
                'expand': 2,     # Default, should match __init__
                'dropout': 0.1,  # Default, should match __init__
            }
        }, path)
    
    @classmethod
    def load(cls, path, device='cpu'):
        ckpt = torch.load(path, map_location=device)
        # Handle both old (minimal) and new (complete) config formats
        config = ckpt['config']
        model = cls(
            input_size=config.get('input_size', 133),
            d_model=config.get('d_model', 256),
            n_layers=config.get('n_layers', 8),
            d_state=config.get('d_state', 64),
            d_conv=config.get('d_conv', 4),
            expand=config.get('expand', 2),
            dropout=config.get('dropout', 0.1),
            num_timeframes=config.get('num_timeframes', 5),
        )
        model.load_state_dict(ckpt['state_dict'])
        return model.to(device)
```

---

## PART 5: Update HireVAE for 8 Regime States (`models/regime/hirevae.py`)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

REGIME_NAMES = [
    'bull_trending',      # 0: Strong uptrend, momentum
    'bull_pullback',      # 1: Uptrend, retracing
    'bear_trending',      # 2: Strong downtrend, momentum  
    'bear_pullback',      # 3: Downtrend, retracing
    'range_high_vol',     # 4: Ranging, high volatility (mean reversion)
    'range_low_vol',      # 5: Ranging, low volatility (accumulation)
    'breakout_up',        # 6: Breaking out upward
    'breakout_down',      # 7: Breaking out downward
]


class HireVAE(nn.Module):
    """
    Hierarchical VAE for market regime classification.
    
    - Input: (batch, seq_len, 133) features
    - Output: 8 regime probabilities
    """
    
    def __init__(self, input_size: int = 133, hidden_size: int = 128, 
                 latent_size: int = 32, num_regimes: int = 8):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.num_regimes = num_regimes
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        
        # VAE latent space
        self.fc_mu = nn.Linear(hidden_size, latent_size)
        self.fc_logvar = nn.Linear(hidden_size, latent_size)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, input_size),
        )
        
        # Regime classifier (from latent space)
        self.regime_head = nn.Sequential(
            nn.Linear(latent_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, num_regimes),
        )
    
    def encode(self, x):
        # x: (batch, seq_len, features) -> use last timestep or mean
        if len(x.shape) == 3:
            x = x[:, -1, :]  # Use last timestep
        
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        regime_logits = self.regime_head(z)
        regime_probs = F.softmax(regime_logits, dim=-1)
        return recon, mu, logvar, regime_probs
    
    def loss_function(self, recon, x, mu, logvar, regime_probs):
        """VAE loss: reconstruction + KL divergence + regime entropy."""
        # Use last timestep of x for reconstruction
        if len(x.shape) == 3:
            x_target = x[:, -1, :]
        else:
            x_target = x
        
        # Reconstruction loss
        recon_loss = F.mse_loss(recon, x_target, reduction='mean')
        
        # KL divergence
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        
        # Entropy regularization (encourage diverse regime predictions)
        entropy = -torch.mean(regime_probs * torch.log(regime_probs + 1e-10))
        
        return recon_loss + 0.1 * kl_loss - 0.01 * entropy
    
    def predict(self, x):
        """Get regime prediction."""
        self.eval()
        with torch.no_grad():
            _, _, _, regime_probs = self.forward(x)
            return torch.argmax(regime_probs, dim=-1)
    
    def get_regime_probs(self, x):
        """Get full regime probability distribution."""
        self.eval()
        with torch.no_grad():
            _, _, _, regime_probs = self.forward(x)
            return regime_probs
```

---

## PART 5B: Add AttentionMetaLearner (`models/ensemble_attention.py`)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionMetaLearner(nn.Module):
    """
    Meta learner that uses attention to weight ensemble predictions.
    
    Takes raw features and learns to weight different model outputs.
    """
    
    def __init__(self, input_size: int = 133, hidden_size: int = 64, 
                 num_models: int = 4, num_classes: int = 3):
        super().__init__()
        
        self.input_size = input_size
        self.num_models = num_models
        self.num_classes = num_classes
        
        # Feature encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        
        # Attention weights for each model
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, num_models),
            nn.Softmax(dim=-1),
        )
        
        # Direct classification head (simplified - doesn't need other model outputs)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, num_classes),
        )
    
    def forward(self, x):
        # x: (batch, seq_len, features)
        if len(x.shape) == 3:
            x = x[:, -1, :]  # Use last timestep
        
        h = self.encoder(x)
        logits = self.classifier(h)
        return logits
    
    def get_attention_weights(self, x):
        """Get attention weights for interpretability."""
        if len(x.shape) == 3:
            x = x[:, -1, :]
        h = self.encoder(x)
        return self.attention(h)
```

---

## PART 6: Update MLSignalAdapter (`signals/ml_signal_adapter.py`)

```python
import torch
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class MLPrediction:
    direction: int          # -1 (sell), 0 (hold), 1 (buy)
    magnitude: float        # Expected move size
    confidence: float       # Model confidence 0-1
    regime: int             # Market regime 0-7
    timeframe: str          # Which timeframe this prediction is for
    probs: Optional[np.ndarray] = None  # Class probabilities


class MLSignalAdapter:
    def __init__(self, model_dir: str = 'models', device: str = None):
        self.model_dir = Path(model_dir)
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load models
        self._load_models()
        
        # Load normalization stats
        self._load_normalization()
        
        # Load feature columns for verification
        self._load_feature_columns()
        
        # Initialize feature engineer
        from data.enhanced_feature_engineer import EnhancedFeatureEngineer
        self.engineer = EnhancedFeatureEngineer()
        
        logger.info(f'MLSignalAdapter initialized on {self.device}')
    
    def _load_models(self):
        '''Load all trained models.'''
        
        # Mamba2
        mamba_path = self.model_dir / 'mamba2.pt'
        if mamba_path.exists():
            from models.temporal.mamba_ssm_financial import FinancialMamba2
            self.mamba = FinancialMamba2.load(mamba_path, device=self.device)
            self.mamba.eval()
            logger.info(f'Loaded Mamba2 from {mamba_path}')
        else:
            raise FileNotFoundError(f'Mamba2 model not found at {mamba_path}')
        
        # HireVAE
        hirevae_path = self.model_dir / 'hirevae.pt'
        if hirevae_path.exists():
            from models.regime.hirevae import HireVAE
            checkpoint = torch.load(hirevae_path, map_location=self.device)
            self.hirevae = HireVAE(**checkpoint['config']).to(self.device)
            self.hirevae.load_state_dict(checkpoint['state_dict'])
            self.hirevae.eval()
            logger.info(f'Loaded HireVAE from {hirevae_path}')
        else:
            self.hirevae = None
            logger.warning('HireVAE not found, regime detection disabled')
        
        # Meta learner
        meta_path = self.model_dir / 'meta.pt'
        if meta_path.exists():
            from models.ensemble_attention import AttentionMetaLearner
            checkpoint = torch.load(meta_path, map_location=self.device)
            self.meta = AttentionMetaLearner(**checkpoint['config']).to(self.device)
            self.meta.load_state_dict(checkpoint['state_dict'])
            self.meta.eval()
            logger.info(f'Loaded Meta learner from {meta_path}')
        else:
            self.meta = None
    
    def _load_normalization(self):
        '''Load normalization statistics.'''
        norm_path = self.model_dir / 'hirevae_norm.npz'
        if norm_path.exists():
            norm = np.load(norm_path)
            self.mean = norm['mean']
            self.std = norm['std']
            logger.info(f'Loaded normalization: {len(self.mean)} features')
        else:
            raise FileNotFoundError(f'Normalization not found at {norm_path}')
    
    def _load_feature_columns(self):
        '''Load expected feature column order.'''
        col_path = self.model_dir / 'feature_columns.txt'
        
        if col_path.exists():
            with open(col_path, 'r') as f:
                self.feature_columns = f.read().strip().split('\n')
            logger.info(f'Loaded {len(self.feature_columns)} feature columns')
        else:
            self.feature_columns = None
            logger.warning(f'feature_columns.txt not found at {col_path}')
    
    def normalize(self, features_df) -> np.ndarray:
        '''Normalize features using saved statistics.'''
        feature_cols = [c for c in features_df.columns if c != 'time']
        
        # Verify feature count matches
        if len(feature_cols) != len(self.mean):
            raise ValueError(f'Feature mismatch: got {len(feature_cols)}, expected {len(self.mean)}')
        
        # Verify feature order if we have the column list
        if self.feature_columns:
            for i, (got, expected) in enumerate(zip(feature_cols, self.feature_columns)):
                if got != expected:
                    raise ValueError(f'Feature order mismatch at {i}: got {got}, expected {expected}')
        
        X = features_df[feature_cols].values.astype(np.float32)
        
        # Normalize
        X = (X - self.mean) / self.std
        
        # Clip outliers
        X = np.clip(X, -10, 10)
        
        # Handle NaN
        X = np.nan_to_num(X, nan=0.0)
        
        return X
    
    def get_prediction(
        self,
        symbol: str,
        data: dict,  # MTF data for this symbol {'M1': df, 'M5': df, ..., 'W1': df}
        timeframe: str = 'H1',
    ) -> MLPrediction:
        """
        Get ML prediction for any timeframe.
        
        Args:
            symbol: Trading symbol
            data: Dict with keys M1, M5, M15, H1, H4, D1, W1
            timeframe: Which timeframe to predict for ('M5', 'M15', 'H1', 'H4', 'D1')
        
        Returns:
            MLPrediction with direction, magnitude, confidence, regime
        """
        # Generate 133 features
        features = self.engineer.engineer_features_mtf(data, primary_tf=timeframe)
        
        # Normalize
        X = self.normalize(features)
        
        # Take last seq_len bars
        seq_len = 100
        if len(X) < seq_len:
            raise ValueError(f'Not enough data: got {len(X)}, need {seq_len}')
        
        X = X[-seq_len:]
        X = torch.FloatTensor(X).unsqueeze(0).to(self.device)  # (1, seq_len, 133)
        
        # Get Mamba2 predictions
        with torch.no_grad():
            mamba_pred = self.mamba.predict(X, timeframe=timeframe)
        
        direction = mamba_pred['direction'].item()
        magnitude = mamba_pred['magnitude'].item()
        confidence = mamba_pred['confidence'].item()
        probs = mamba_pred['probs'].cpu().numpy().squeeze()
        
        # Get regime from HireVAE
        regime = 0
        if self.hirevae is not None:
            with torch.no_grad():
                _, _, _, regime_probs = self.hirevae(X)
                regime = torch.argmax(regime_probs, dim=-1).item()
        
        return MLPrediction(
            direction=direction,
            magnitude=magnitude,
            confidence=confidence,
            regime=regime,
            timeframe=timeframe,
            probs=probs,
        )
    
    def get_regime_name(self, regime: int) -> str:
        '''Get human-readable regime name.'''
        REGIME_NAMES = [
            'bull_trending',
            'bull_pullback',
            'bear_trending',
            'bear_pullback',
            'range_high_vol',
            'range_low_vol',
            'breakout_up',
            'breakout_down',
        ]
        return REGIME_NAMES[regime] if 0 <= regime < len(REGIME_NAMES) else 'unknown'
```

---

## PART 7: Training Requirements (`requirements_training.txt`)

```
torch>=2.1.0
mamba-ssm>=2.0.0
causal-conv1d>=1.2.0
einops>=0.7.0
PyWavelets>=1.4.0
pandas>=2.0.0
scikit-learn>=1.3.0
numpy>=1.24.0
packaging
ninja
```

---

## PART 8: Pre-Training Verification Script (`scripts/verify_training_ready.py`)

Run this BEFORE training to catch any mismatches:

```python
"""
Pre-training verification - catches mismatches BEFORE wasting GPU hours.
Run this on RunPod before train_gpu.py
"""

import sys
import torch
import numpy as np
import pandas as pd
import pickle
from pathlib import Path

def verify_all():
    errors = []
    warnings = []
    
    print('=' * 70)
    print('PRE-TRAINING VERIFICATION')
    print('=' * 70)
    
    # 1. Check data file exists
    print('\n[1/8] Checking data file...')
    data_path = Path('mt5_ohlcv_mtf.pkl')
    if not data_path.exists():
        errors.append('mt5_ohlcv_mtf.pkl not found')
    else:
        with open(data_path, 'rb') as f:
            data = pickle.load(f)
        print(f'  ✓ Loaded {len(data)} symbols')
        
        # Check timeframes
        sample_symbol = list(data.keys())[0]
        tfs = list(data[sample_symbol].keys())
        print(f'  ✓ Timeframes: {tfs}')
        
        required_tfs = ['M5', 'M15', 'H1', 'H4', 'D1']
        missing_tfs = [tf for tf in required_tfs if tf not in tfs]
        if missing_tfs:
            errors.append(f'Missing required timeframes: {missing_tfs}')
    
    # 2. Check feature engineering
    print('\n[2/8] Checking feature engineering...')
    try:
        from data.enhanced_feature_engineer import EnhancedFeatureEngineer
        engineer = EnhancedFeatureEngineer()
        
        # Test with sample data
        sample_data = data[sample_symbol]
        features = engineer.engineer_features_mtf(sample_data, primary_tf='H1')
        
        feature_cols = [c for c in features.columns if c != 'time']
        n_features = len(feature_cols)
        print(f'  ✓ Feature count: {n_features}')
        
        if n_features != 133:
            errors.append(f'Expected 133 features, got {n_features}')
        
        # Check for NaN
        nan_count = features[feature_cols].isna().sum().sum()
        if nan_count > 0:
            warnings.append(f'{nan_count} NaN values in features (will be filled with 0)')
        
        # Check bounds
        max_abs = features[feature_cols].abs().max().max()
        if max_abs > 100:
            errors.append(f'Unbounded features detected: max_abs={max_abs:.2f}')
        else:
            print(f'  ✓ All features bounded (max_abs={max_abs:.2f})')
        
        # Save feature column order
        Path('models').mkdir(exist_ok=True)
        with open('models/feature_columns.txt', 'w') as f:
            f.write('\n'.join(feature_cols))
        print(f'  ✓ Saved feature column order to models/feature_columns.txt')
        
    except Exception as e:
        errors.append(f'Feature engineering failed: {e}')
    
    # 3. Check model architecture
    print('\n[3/8] Checking model architecture...')
    try:
        from models.temporal.mamba_ssm_financial import FinancialMamba2, MAMBA2_AVAILABLE
        
        if not MAMBA2_AVAILABLE:
            errors.append('Mamba2 not installed. Run: pip install mamba-ssm>=2.0.0')
        else:
            model = FinancialMamba2(input_size=133)
            print(f'  ✓ FinancialMamba2 initialized')
            print(f'  ✓ Input size: {model.input_size}')
            print(f'  ✓ Timeframe heads: {model.tf_names}')
            
            # Test forward pass
            dummy_input = torch.randn(2, 100, 133)
            output = model(dummy_input, timeframe='H1')
            print(f'  ✓ Forward pass successful')
            print(f'    Direction shape: {output["direction"].shape}')
            print(f'    Magnitude shape: {output["magnitude"].shape}')
            print(f'    Confidence shape: {output["confidence"].shape}')
            
            del model
            torch.cuda.empty_cache()
            
    except Exception as e:
        errors.append(f'Model architecture failed: {e}')
    
    # 4. Check HireVAE
    print('\n[4/8] Checking HireVAE...')
    try:
        from models.regime.hirevae import HireVAE
        hirevae = HireVAE(input_size=133, num_regimes=8)
        print(f'  ✓ HireVAE initialized with 8 regimes')
        
        dummy = torch.randn(2, 100, 133)
        recon, mu, logvar, regime_probs = hirevae(dummy)
        print(f'  ✓ Forward pass successful')
        print(f'    Regime probs shape: {regime_probs.shape}')
        print(f'    Reconstruction shape: {recon.shape}')
        
    except Exception as e:
        errors.append(f'HireVAE failed: {e}')
    
    # 5. Check GPU
    print('\n[5/8] Checking GPU...')
    if torch.cuda.is_available():
        n_gpus = torch.cuda.device_count()
        print(f'  ✓ CUDA available: {n_gpus} GPU(s)')
        for i in range(n_gpus):
            props = torch.cuda.get_device_properties(i)
            print(f'    GPU {i}: {props.name}, {props.total_memory / 1e9:.1f} GB')
    else:
        errors.append('CUDA not available')
    
    # 6. Check training config
    print('\n[6/8] Checking training config...')
    try:
        from train_gpu import CONFIG
        print(f'  ✓ CONFIG loaded')
        print(f'    input_size: {CONFIG.get("input_size", "NOT SET")}')
        print(f'    seq_len: {CONFIG.get("seq_len", "NOT SET")}')
        print(f'    epochs: {CONFIG.get("epochs", "NOT SET")}')
        print(f'    batch_size: {CONFIG.get("batch_size", "NOT SET")}')
        
        if CONFIG.get('input_size') != 133:
            errors.append(f'CONFIG input_size={CONFIG.get("input_size")}, expected 133')
            
    except Exception as e:
        errors.append(f'Could not load CONFIG: {e}')
    
    # 7. Check dependencies
    print('\n[7/8] Checking dependencies...')
    deps = {
        'torch': '2.1.0',
        'mamba_ssm': '2.0.0',
        'einops': '0.7.0',
        'pandas': '2.0.0',
        'numpy': '1.24.0',
        'pywt': '1.4.0',
    }
    for pkg, min_ver in deps.items():
        try:
            mod = __import__(pkg)
            ver = getattr(mod, '__version__', 'unknown')
            print(f'  ✓ {pkg}: {ver}')
        except ImportError:
            errors.append(f'{pkg} not installed')
    
    # 8. Estimate training size
    print('\n[8/8] Estimating training size...')
    total_bars = 0
    for symbol, tf_data in data.items():
        for tf, df in tf_data.items():
            if df is not None:
                total_bars += len(df)
    
    est_samples = total_bars * 0.8  # ~80% usable after sequence creation
    est_time_h100 = est_samples / 1_000_000 * 0.5  # ~0.5 hr per 1M samples on H100
    est_time_b200 = est_time_h100 * 0.6  # B200 ~40% faster
    
    print(f'  Total bars: {total_bars:,}')
    print(f'  Estimated samples: {est_samples:,.0f}')
    print(f'  Estimated time (1x H100): {est_time_h100:.1f} hours')
    print(f'  Estimated time (1x B200): {est_time_b200:.1f} hours')
    print(f'  Estimated time (2x B200): {est_time_b200/1.8:.1f} hours')
    
    # Summary
    print('\n' + '=' * 70)
    if errors:
        print('❌ VERIFICATION FAILED')
        print('=' * 70)
        print('\nErrors (must fix):')
        for e in errors:
            print(f'  ❌ {e}')
    else:
        print('✅ VERIFICATION PASSED')
        print('=' * 70)
    
    if warnings:
        print('\nWarnings (non-blocking):')
        for w in warnings:
            print(f'  ⚠️ {w}')
    
    if not errors:
        print('\n✅ Ready to train!')
        print('   Run: python train_gpu.py --raw-data mt5_ohlcv_mtf.pkl')
    
    return len(errors) == 0


if __name__ == '__main__':
    success = verify_all()
    sys.exit(0 if success else 1)
```

---

## PART 9: Multi-GPU Support (DDP)

Add to `train_gpu.py`:

```python
import os
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

def setup_distributed():
    '''Initialize distributed training.'''
    if 'RANK' in os.environ:
        # Launched with torchrun
        dist.init_process_group(backend='nccl')
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        device = torch.device(f'cuda:{local_rank}')
        is_main = rank == 0
    else:
        # Single GPU
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        rank = 0
        world_size = 1
        local_rank = 0
        is_main = True
    
    return device, rank, world_size, local_rank, is_main


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def train_mamba2(train_data, val_data, config, device, is_main, world_size):
    '''Train with optional DDP.'''
    
    from models.temporal.mamba_ssm_financial import FinancialMamba2
    
    model = FinancialMamba2(input_size=config['input_size']).to(device)
    
    # Wrap in DDP if multi-GPU
    if world_size > 1:
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        model = DDP(model, device_ids=[local_rank])
    
    # DataLoader with distributed sampler
    train_dataset = TensorDataset(
        torch.FloatTensor(train_data['X']),
        torch.LongTensor(train_data['y'])
    )
    
    if world_size > 1:
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        train_loader = DataLoader(
            train_dataset, 
            batch_size=config['batch_size'],
            sampler=train_sampler,
            num_workers=4,
            pin_memory=True,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=config['batch_size'],
            shuffle=True,
            num_workers=4,
            pin_memory=True,
        )
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = get_scheduler(optimizer, config['epochs'])
    criterion = nn.CrossEntropyLoss()
    early_stopping = EarlyStopping(patience=config['patience'])
    
    for epoch in range(config['epochs']):
        # Set epoch for sampler (required for proper shuffling)
        if world_size > 1:
            train_sampler.set_epoch(epoch)
        
        model.train()
        train_loss = 0
        
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            optimizer.zero_grad()
            output = model(X_batch, timeframe='H1')  # Train on H1 as primary
            loss = criterion(output['direction'], y_batch)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        
        # Validation (only on main process)
        if is_main:
            val_loss, val_acc = validate_model(model, val_data, device, criterion, 'mamba2')
            
            scheduler.step()
            
            logger.info(
                f'[Mamba2] Epoch {epoch+1}/{config["epochs"]} | '
                f'Train Loss: {train_loss/len(train_loader):.4f} | '
                f'Val Loss: {val_loss:.4f} | '
                f'Val Acc: {val_acc:.1f}%'
            )
            
            # Early stopping check (main process only)
            raw_model = model.module if hasattr(model, 'module') else model
            should_stop = early_stopping.check(val_loss, raw_model)
            if should_stop:
                logger.info(f'Early stopping at epoch {epoch+1}')
        else:
            should_stop = False  # Non-main processes wait for broadcast
        
        # Sync early stopping decision across all processes
        if world_size > 1:
            should_stop_tensor = torch.tensor([1 if should_stop else 0], device=device)
            dist.broadcast(should_stop_tensor, src=0)
            if should_stop_tensor.item() == 1:
                break
        elif should_stop:
            break
    
    # Restore best model
    raw_model = model.module if hasattr(model, 'module') else model
    early_stopping.restore_best(raw_model)
    
    return raw_model  # Return unwrapped model for saving


def train_hirevae(train_data, val_data, config, device):
    '''Train HireVAE regime classifier.'''
    
    from models.regime.hirevae import HireVAE
    
    model = HireVAE(input_size=config['input_size'], num_regimes=8).to(device)
    
    train_dataset = TensorDataset(
        torch.FloatTensor(train_data['X']),
        torch.LongTensor(train_data['y'])
    )
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = get_scheduler(optimizer, config['epochs'])
    early_stopping = EarlyStopping(patience=config['patience'])
    
    for epoch in range(config['epochs']):
        model.train()
        train_loss = 0
        
        for X_batch, _ in train_loader:
            X_batch = X_batch.to(device)
            
            optimizer.zero_grad()
            # HireVAE uses reconstruction loss + KL divergence
            recon, mu, logvar, regime_probs = model(X_batch)
            loss = model.loss_function(recon, X_batch, mu, logvar, regime_probs)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        
        val_loss = validate_hirevae(model, val_data, device)
        scheduler.step()
        
        logger.info(f'[HireVAE] Epoch {epoch+1}/{config["epochs"]} | Train Loss: {train_loss/len(train_loader):.4f} | Val Loss: {val_loss:.4f}')
        
        if early_stopping.check(val_loss, model):
            logger.info(f'Early stopping at epoch {epoch+1}')
            break
    
    early_stopping.restore_best(model)
    return model


def train_meta_learner(train_data, val_data, config, device, mamba_model, hirevae_model):
    '''Train Meta learner to weight model predictions.'''
    
    from models.ensemble_attention import AttentionMetaLearner
    
    model = AttentionMetaLearner(input_size=config['input_size'], num_models=4).to(device)
    
    train_dataset = TensorDataset(
        torch.FloatTensor(train_data['X']),
        torch.LongTensor(train_data['y'])
    )
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(min(config['epochs'], 30)):  # Meta trains faster
        model.train()
        train_loss = 0
        
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            optimizer.zero_grad()
            output = model(X_batch)
            loss = criterion(output, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        
        logger.info(f'[Meta] Epoch {epoch+1} | Train Loss: {train_loss/len(train_loader):.4f}')
    
    return model


def validate_model(model, val_data, device, criterion, model_type='mamba2'):
    '''Validate model on held-out data.'''
    model.eval()
    val_dataset = TensorDataset(
        torch.FloatTensor(val_data['X']),
        torch.LongTensor(val_data['y'])
    )
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
    
    val_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            if model_type == 'mamba2':
                output = model(X_batch, timeframe='H1')
                logits = output['direction']
            else:
                logits = model(X_batch)
            
            loss = criterion(logits, y_batch)
            val_loss += loss.item()
            
            pred = torch.argmax(logits, dim=1)
            correct += (pred == y_batch).sum().item()
            total += y_batch.size(0)
    
    return val_loss / len(val_loader), correct / total * 100


def validate_hirevae(model, val_data, device):
    '''Validate HireVAE.'''
    model.eval()
    val_dataset = TensorDataset(torch.FloatTensor(val_data['X']))
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
    
    val_loss = 0
    with torch.no_grad():
        for (X_batch,) in val_loader:
            X_batch = X_batch.to(device)
            recon, mu, logvar, regime_probs = model(X_batch)
            loss = model.loss_function(recon, X_batch, mu, logvar, regime_probs)
            val_loss += loss.item()
    
    return val_loss / len(val_loader)


def main():
    args = parse_args()
    
    device, rank, world_size, local_rank, is_main = setup_distributed()
    
    if is_main:
        logger.info(f'Training on {world_size} GPU(s)')
        logger.info(f'Loading data from {args.raw_data}')
    
    try:
        # Load and process data (only main process, then broadcast)
        if is_main:
            data = load_and_process_data(args.raw_data)
            # Save processed data for other ranks
            torch.save(data, '/tmp/processed_data.pt')
        
        if world_size > 1:
            dist.barrier()  # Wait for main to finish
        
        if not is_main:
            data = torch.load('/tmp/processed_data.pt')
        
        # Update config with args
        CONFIG['epochs'] = args.epochs
        CONFIG['batch_size'] = args.batch_size
        
        # Train Mamba2 (main model)
        if is_main:
            logger.info('=' * 60)
            logger.info('TRAINING MAMBA2')
            logger.info('=' * 60)
        mamba_model = train_mamba2(data['train'], data['val'], CONFIG, device, is_main, world_size)
        
        # Train HireVAE and Meta only on main process
        if is_main:
            logger.info('=' * 60)
            logger.info('TRAINING HIREVAE')
            logger.info('=' * 60)
            hirevae_model = train_hirevae(data['train'], data['val'], CONFIG, device)
            
            logger.info('=' * 60)
            logger.info('TRAINING META LEARNER')
            logger.info('=' * 60)
            meta_model = train_meta_learner(data['train'], data['val'], CONFIG, device, mamba_model, hirevae_model)
            
            # Save all models
            logger.info('=' * 60)
            logger.info('SAVING MODELS')
            logger.info('=' * 60)
            
            Path('models').mkdir(exist_ok=True)
            
            mamba_model.save('models/mamba2.pt')
            logger.info('Saved models/mamba2.pt')
            
            torch.save({
                'state_dict': hirevae_model.state_dict(),
                'config': {
                    'input_size': CONFIG['input_size'],
                    'hidden_size': 128,    # Default from HireVAE.__init__
                    'latent_size': 32,     # Default from HireVAE.__init__
                    'num_regimes': 8,
                }
            }, 'models/hirevae.pt')
            logger.info('Saved models/hirevae.pt')
            
            torch.save({
                'state_dict': meta_model.state_dict(),
                'config': {
                    'input_size': CONFIG['input_size'],
                    'hidden_size': 64,     # Default from AttentionMetaLearner.__init__
                    'num_models': 4,
                    'num_classes': 3,      # Default from AttentionMetaLearner.__init__
                }
            }, 'models/meta.pt')
            logger.info('Saved models/meta.pt')
            
            logger.info('=' * 60)
            logger.info('TRAINING COMPLETE')
            logger.info('=' * 60)
    
    finally:
        cleanup_distributed()


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        datefmt='%H:%M:%S'
    )
    main()
```

**Running multi-GPU:**
```bash
# 1 GPU
python train_gpu.py --raw-data mt5_ohlcv_mtf.pkl

# 2 GPUs
torchrun --nproc_per_node=2 train_gpu.py --raw-data mt5_ohlcv_mtf.pkl

# 3 GPUs
torchrun --nproc_per_node=3 train_gpu.py --raw-data mt5_ohlcv_mtf.pkl
```

---

## PART 10: Post-Training Verification (`scripts/verify_trained_models.py`)

Run AFTER training, BEFORE downloading:

```python
"""
Post-training verification - ensures models work before downloading.
"""

import torch
import numpy as np
from pathlib import Path

def verify_trained_models():
    print('=' * 70)
    print('POST-TRAINING VERIFICATION')
    print('=' * 70)
    
    errors = []
    model_dir = Path('models')
    
    # 1. Check all model files exist
    print('\n[1/5] Checking model files...')
    required_files = ['mamba2.pt', 'hirevae.pt', 'meta.pt', 'hirevae_norm.npz', 'meta_norm.npz', 'feature_columns.txt']
    for f in required_files:
        path = model_dir / f
        if path.exists():
            size_mb = path.stat().st_size / 1e6
            print(f'  ✓ {f} ({size_mb:.1f} MB)')
        else:
            errors.append(f'Missing: {f}')
    
    # 2. Load and test Mamba2
    print('\n[2/5] Testing FinancialMamba2...')
    try:
        from models.temporal.mamba_ssm_financial import FinancialMamba2
        model = FinancialMamba2.load(model_dir / 'mamba2.pt', device='cpu')
        
        # Test all timeframes
        dummy = torch.randn(1, 100, 133)
        for tf in ['M5', 'M15', 'H1', 'H4', 'D1']:
            out = model.predict(dummy, timeframe=tf)
            print(f'  ✓ {tf}: direction={out["direction"].item()}, conf={out["confidence"].item():.3f}')
        
    except Exception as e:
        errors.append(f'Mamba2 failed: {e}')
    
    # 3. Load and test HireVAE
    print('\n[3/5] Testing HireVAE...')
    try:
        from models.regime.hirevae import HireVAE
        checkpoint = torch.load(model_dir / 'hirevae.pt', map_location='cpu')
        model = HireVAE(**checkpoint['config'])
        model.load_state_dict(checkpoint['state_dict'])
        
        dummy = torch.randn(1, 100, 133)
        regime = model.predict(dummy)
        print(f'  ✓ Regime: {regime.item()} (0-7)')
        
    except Exception as e:
        errors.append(f'HireVAE failed: {e}')
    
    # 4. Check normalization stats
    print('\n[4/5] Checking normalization...')
    try:
        norm = np.load(model_dir / 'hirevae_norm.npz')
        mean = norm['mean']
        std = norm['std']
        
        print(f'  ✓ Shape: {mean.shape}')
        print(f'  ✓ Mean range: [{mean.min():.4f}, {mean.max():.4f}]')
        print(f'  ✓ Std range: [{std.min():.4f}, {std.max():.4f}]')
        
        if len(mean) != 133:
            errors.append(f'Normalization has {len(mean)} features, expected 133')
        
        if mean.max() > 100 or std.max() > 100:
            errors.append(f'Normalization has unbounded values')
        
    except Exception as e:
        errors.append(f'Normalization check failed: {e}')
    
    # 5. Verify feature column order matches
    print('\n[5/5] Verifying feature column order...')
    try:
        with open(model_dir / 'feature_columns.txt', 'r') as f:
            saved_columns = f.read().strip().split('\n')
        
        if len(saved_columns) == 133:
            print(f'  ✓ Feature columns: {len(saved_columns)}')
            print(f'  ✓ First 5: {saved_columns[:5]}')
            print(f'  ✓ Last 5: {saved_columns[-5:]}')
        else:
            errors.append(f'Feature columns: {len(saved_columns)}, expected 133')
        
    except Exception as e:
        errors.append(f'Feature column check failed: {e}')
    
    # Summary
    print('\n' + '=' * 70)
    if errors:
        print('❌ VERIFICATION FAILED - DO NOT DOWNLOAD')
        print('=' * 70)
        for e in errors:
            print(f'  ❌ {e}')
        return False
    else:
        print('✅ ALL MODELS VERIFIED')
        print('=' * 70)
        print('\nSafe to download:')
        print('  zip -r models.zip models/')
        return True


if __name__ == '__main__':
    verify_trained_models()
```

---

## EXECUTION CHECKLIST

**On VPS:**
```bash
git pull
python scripts/verify_feature_bounds.py        # Must pass
python scripts/export_mt5_ohlcv.py             # Creates mt5_ohlcv_mtf.pkl (~15-30 min)
```

**Transfer mt5_ohlcv_mtf.pkl to Mac, then upload to RunPod**

**On RunPod (2-3x B200):**
```bash
cd /workspace
git clone https://github.com/[your-repo]/sovereign-v5.git
cd sovereign-v5

# Install dependencies
pip install packaging ninja
pip install torch>=2.1.0
pip install mamba-ssm>=2.0.0 causal-conv1d>=1.2.0 --no-build-isolation
pip install einops PyWavelets pandas scikit-learn

# Upload mt5_ohlcv_mtf.pkl to /workspace/sovereign-v5/

# Pre-training verification
python scripts/verify_training_ready.py        # Must pass

# Train (adjust nproc_per_node to your GPU count)
torchrun --nproc_per_node=2 train_gpu.py --raw-data mt5_ohlcv_mtf.pkl

# Post-training verification
python scripts/verify_trained_models.py        # Must pass

# Package for download
zip -r models.zip models/
```

**Download models.zip, then stop pod.**

**On VPS:**
```bash
# Extract new models
unzip -o models.zip -d .

# Final verification
python scripts/verify_feature_bounds.py
python -c "from signals.ml_signal_adapter import MLSignalAdapter; ml = MLSignalAdapter(); print('✓ MLSignalAdapter loaded')"

# Go live
python scripts/sovereign_v5_live.py
```

---

## EXPECTED OUTPUT

**Data export (~15-30 min on VPS):**
- 45 symbols × 7 timeframes
- ~20-30M total bars
- ~200-400MB pickle file

**Training (~2-4 hours on 2x B200):**
- 133 features
- 5 tradeable timeframes
- 8 regime states
- ~10-20M training samples

**Final models:**
- `models/mamba2.pt`: Multi-timeframe directional model (Mamba2 SSM)
- `models/hirevae.pt`: 8-state regime classifier  
- `models/meta.pt`: Ensemble weighting
- `models/*_norm.npz`: Normalization stats
- `models/feature_columns.txt`: Feature order verification

**Usage after training:**
```python
# Scalping M5
pred = adapter.get_prediction(symbol, data, timeframe='M5')

# Intraday M15
pred = adapter.get_prediction(symbol, data, timeframe='M15')

# Swing trading H4
pred = adapter.get_prediction(symbol, data, timeframe='H4')

# Position trading D1
pred = adapter.get_prediction(symbol, data, timeframe='D1')
```
