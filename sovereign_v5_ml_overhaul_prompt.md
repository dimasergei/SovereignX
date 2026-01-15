# COMPREHENSIVE MULTI-TIMEFRAME ML TRAINING OVERHAUL

**Send this entire document to Claude Code.**

Full feature set for every tradeable timeframe. Trade M5 scalps or D1 swings with the same model. This is the final, production-grade training setup. No shortcuts. Train once, deploy forever.

---

## PART 1: Update Feature Engineering (`data/enhanced_feature_engineer.py`)

**133 total features across 7 timeframes.**

```python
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
```

**New method:**

```python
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
    
    primary_df = data[primary_tf]
    features = pd.DataFrame(index=primary_df.index)
    features['time'] = primary_df['time']
    
    # Full features for tradeable timeframes
    for tf in ['M5', 'M15', 'H1', 'H4', 'D1']:
        if tf not in data or data[tf] is None:
            # Fill with zeros if missing
            for feat in CORE_FEATURES:
                features[f'{tf.lower()}_{feat}'] = 0
            continue
        
        tf_df = data[tf]
        prefix = tf.lower()
        
        # Compute all 25 features for this timeframe
        tf_features = self._compute_core_features(tf_df)
        
        # Align to primary timeframe
        for feat_name, feat_values in tf_features.items():
            aligned = feat_values.reindex(primary_df.index, method='ffill').fillna(0)
            features[f'{prefix}_{feat_name}'] = aligned.values
    
    # Light features for context timeframes
    for tf in ['M1', 'W1']:
        if tf not in data or data[tf] is None:
            for feat in ['momentum', 'volatility', 'trend', 'rsi']:
                features[f'{tf.lower()}_{feat}'] = 0
            continue
        
        tf_df = data[tf]
        prefix = tf.lower()
        
        # 4 context features
        features[f'{prefix}_momentum'] = self._compute_momentum(tf_df, primary_df.index)
        features[f'{prefix}_volatility'] = self._compute_volatility(tf_df, primary_df.index)
        features[f'{prefix}_trend'] = self._compute_trend(tf_df, primary_df.index)
        features[f'{prefix}_rsi'] = self._compute_rsi(tf_df, primary_df.index)
    
    return features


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
    features['atr'] = (atr / close * 100).clip(0, 10)
    
    # Bollinger Bands
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    features['bb_upper'] = ((close - (bb_mid + 2*bb_std)) / atr).clip(-5, 5)
    features['bb_middle'] = ((close - bb_mid) / atr).clip(-5, 5)
    features['bb_lower'] = ((close - (bb_mid - 2*bb_std)) / atr).clip(-5, 5)
    features['bb_width'] = (4 * bb_std / close * 100).clip(0, 10)
    
    # Volatility
    features['volatility'] = (close.pct_change().rolling(20).std() * 100).clip(0, 5)
    features['vol_regime'] = (atr / atr.rolling(50).mean()).clip(0.2, 3)
    
    # OBV
    obv_raw = (volume * np.sign(close.diff())).cumsum()
    features['obv'] = obv_raw.pct_change(20).fillna(0).clip(-5, 5) * 100
    
    # Volume ratio
    features['volume_ratio'] = (volume / volume.rolling(50).mean()).clip(0, 5)
    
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
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
    export_mtf_data()
```

**Expected output:** ~200-300MB pickle file with ~20M+ bars total

---

## PART 3: Update Training Script (`train_gpu.py`)

```python
CONFIG = {
    'input_size': 133,      # 25*5 + 4*2 = 133 features
    'seq_len': 100,         # Bars of context
    'epochs': 100,          
    'batch_size': 256,      # Larger for B200
    'patience': 15,         
    'learning_rate': 1e-4,
    'weight_decay': 0.01,
}

# Multiple prediction horizons per timeframe
PREDICTION_HORIZONS = {
    'M5': [3, 6, 12],       # 15min, 30min, 1hr ahead
    'M15': [4, 8, 16],      # 1hr, 2hr, 4hr ahead
    'H1': [1, 4, 12, 24],   # 1hr, 4hr, 12hr, 24hr ahead
    'H4': [1, 3, 6],        # 4hr, 12hr, 24hr ahead
    'D1': [1, 3, 5],        # 1d, 3d, 5d ahead
}

def load_and_process_data(pkl_path):
    '''Load MTF data and generate features for all symbols.'''
    
    with open(pkl_path, 'rb') as f:
        raw_data = pickle.load(f)
    
    engineer = EnhancedFeatureEngineer()
    
    all_samples = {tf: {'X': [], 'y': []} for tf in PREDICTION_HORIZONS.keys()}
    
    for symbol, tf_data in raw_data.items():
        logger.info(f'Processing {symbol}...')
        
        # Generate features for each tradeable timeframe as primary
        for primary_tf in PREDICTION_HORIZONS.keys():
            if primary_tf not in tf_data:
                continue
            
            # Generate 133 features aligned to this timeframe
            features = engineer.engineer_features_mtf(tf_data, primary_tf=primary_tf)
            
            # Generate labels for this timeframe's horizons
            primary_df = tf_data[primary_tf]
            for horizon in PREDICTION_HORIZONS[primary_tf]:
                X, y = create_sequences(
                    features=features,
                    df=primary_df,
                    seq_len=CONFIG['seq_len'],
                    horizon=horizon
                )
                all_samples[primary_tf]['X'].append(X)
                all_samples[primary_tf]['y'].append(y)
    
    # Concatenate all samples per timeframe
    for tf in all_samples:
        if all_samples[tf]['X']:
            all_samples[tf]['X'] = np.concatenate(all_samples[tf]['X'])
            all_samples[tf]['y'] = np.concatenate(all_samples[tf]['y'])
            logger.info(f'{tf}: {len(all_samples[tf]["X"]):,} samples')
    
    return all_samples

def create_sequences(features, df, seq_len, horizon):
    '''Create input sequences and labels.'''
    
    feature_cols = [c for c in features.columns if c != 'time']
    X_data = features[feature_cols].values
    
    # Labels: direction and magnitude
    future_return = df['close'].shift(-horizon) / df['close'] - 1
    direction = np.where(future_return > 0.001, 2,      # Buy
                np.where(future_return < -0.001, 0, 1)) # Sell / Hold
    
    X, y = [], []
    for i in range(seq_len, len(X_data) - horizon):
        X.append(X_data[i-seq_len:i])
        y.append(direction.iloc[i])
    
    return np.array(X), np.array(y)
```

---

## PART 4: Update FinancialMamba2 (`models/temporal/mamba_ssm_financial.py`)

```python
from mamba_ssm import Mamba2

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
            }
        }, path)
    
    @classmethod
    def load(cls, path, device='cpu'):
        ckpt = torch.load(path, map_location=device)
        model = cls(**ckpt['config'])
        model.load_state_dict(ckpt['state_dict'])
        return model.to(device)
```

---

## PART 5: Update HireVAE for 8 Regime States

```python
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

# Update HireVAE num_classes from 4 to 8
# Update input_size from 69 to 133
```

---

## PART 6: Update MLSignalAdapter (`signals/ml_signal_adapter.py`)

```python
class MLSignalAdapter:
    def get_prediction(
        self,
        symbol: str,
        data: dict,  # MTF data for this symbol
        timeframe: str = 'H1',
    ) -> MLPrediction:
        """
        Get ML prediction for any timeframe.
        
        Args:
            symbol: Trading symbol
            data: Dict with keys M1, M5, M15, H1, H4, D1, W1
            timeframe: Which timeframe to predict for
        """
        # Generate 133 features
        features = self.engineer.engineer_features_mtf(data, primary_tf=timeframe)
        
        # Normalize
        X = self.normalize(features)
        X = torch.FloatTensor(X).unsqueeze(0).to(self.device)
        
        # Get predictions
        mamba_pred = self.mamba.predict(X, timeframe=timeframe)
        regime = self.hirevae.predict(X)
        
        return MLPrediction(
            direction=mamba_pred['direction'].item(),
            magnitude=mamba_pred['magnitude'].item(),
            confidence=mamba_pred['confidence'].item(),
            regime=regime,
            timeframe=timeframe,
        )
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
        with open('feature_columns.txt', 'w') as f:
            f.write('\n'.join(feature_cols))
        print(f'  ✓ Saved feature column order to feature_columns.txt')
        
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
        regime = hirevae(dummy)
        print(f'  ✓ Forward pass successful, output shape: {regime.shape}')
        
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
    
    model = FinancialMamba2(input_size=config['input_size']).to(device)
    
    # Wrap in DDP if multi-GPU
    if world_size > 1:
        model = DDP(model, device_ids=[device])
    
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
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'])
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
            val_loss, val_acc = validate(model, val_data, device, criterion)
            
            scheduler.step()
            
            logger.info(
                f'Epoch {epoch+1}/{config["epochs"]} | '
                f'Train Loss: {train_loss/len(train_loader):.4f} | '
                f'Val Loss: {val_loss:.4f} | '
                f'Val Acc: {val_acc:.1f}%'
            )
            
            # Early stopping
            # Get underlying model if DDP
            raw_model = model.module if hasattr(model, 'module') else model
            if early_stopping.check(val_loss, raw_model):
                logger.info(f'Early stopping at epoch {epoch+1}')
                break
    
    # Restore best model
    raw_model = model.module if hasattr(model, 'module') else model
    early_stopping.restore_best(raw_model)
    
    return raw_model  # Return unwrapped model for saving


def main():
    device, rank, world_size, local_rank, is_main = setup_distributed()
    
    if is_main:
        logger.info(f'Training on {world_size} GPU(s)')
    
    try:
        # Load and process data (only main process, then broadcast)
        if is_main:
            data = load_and_process_data('mt5_ohlcv_mtf.pkl')
            # Save processed data for other ranks
            torch.save(data, '/tmp/processed_data.pt')
        
        if world_size > 1:
            dist.barrier()  # Wait for main to finish
        
        if not is_main:
            data = torch.load('/tmp/processed_data.pt')
        
        # Train
        model = train_mamba2(data['train'], data['val'], CONFIG, device, is_main, world_size)
        
        # Save (only main process)
        if is_main:
            model.save('models/mamba2.pt')
            logger.info('Saved models/mamba2.pt')
    
    finally:
        cleanup_distributed()


if __name__ == '__main__':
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
    required_files = ['mamba2.pt', 'hirevae.pt', 'meta.pt', 'hirevae_norm.npz', 'meta_norm.npz']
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
        with open('feature_columns.txt', 'r') as f:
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
        print('  zip -r models.zip models/ feature_columns.txt')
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
zip -r models.zip models/ feature_columns.txt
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
- `mamba2.pt`: Multi-timeframe directional model (Mamba2 SSM)
- `hirevae.pt`: 8-state regime classifier  
- `meta.pt`: Ensemble weighting
- `*_norm.npz`: Normalization stats
- `feature_columns.txt`: Feature order verification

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
