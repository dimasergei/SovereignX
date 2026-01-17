#!/usr/bin/env python3
"""
Sovereign V5 ML Model Training Pipeline

Trains all ML models for signal generation:
- HMM Regime Detection
- HireVAE (Hierarchical Regime-Switch VAE) - cutting-edge replacement for HMM
- LSTM with Attention
- Temporal Transformer
- PPO Reinforcement Learning
- Mamba (Selective State Space Model) - cutting-edge O(n) architecture
- Decision Transformer (offline RL) - frames trading as sequence modeling
- Ensemble Meta-Learner

Usage:
    python scripts/train_models.py --all                    # Train all models
    python scripts/train_models.py --model hmm              # Train HMM only
    python scripts/train_models.py --model hirevae          # Train HireVAE only
    python scripts/train_models.py --model mamba            # Train Mamba only
    python scripts/train_models.py --model dt               # Train Decision Transformer only
    python scripts/train_models.py --symbols XAUUSD,EURUSD  # Specific symbols
    python scripts/train_models.py --years 2 --timeframe H1 # Custom data range
    python scripts/train_models.py --dry-run                # Validate setup only
"""

import argparse
import sys
import os
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import joblib
from typing import List, Dict, Optional, Tuple, Any
import logging
import warnings

warnings.filterwarnings('ignore')

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s'
)
logger = logging.getLogger('MLTrainer')

# ============================================================================
# CONFIGURATION
# ============================================================================

TRAINING_CONFIG = {
    'symbols': ['XAUUSD', 'EURUSD', 'NAS100', 'BTCUSD'],
    'timeframe': 'H1',
    'years_of_data': 2,
    'train_test_split': 0.8,
    'validation_split': 0.1,

    # HMM Config
    'hmm': {
        'n_regimes': 4,
        'n_iter': 100,
        'covariance_type': 'diag',  # 'diag' is more numerically stable than 'full'
    },

    # LSTM Config
    'lstm': {
        'sequence_length': 50,
        'epochs': 50,
        'batch_size': 32,
        'validation_split': 0.2,
        'early_stopping_patience': 10,
    },

    # Transformer Config
    'transformer': {
        'sequence_length': 50,
        'epochs': 50,
        'batch_size': 32,
        'validation_split': 0.2,
        'early_stopping_patience': 10,
    },

    # PPO Config (simplified for initial training)
    'ppo': {
        'total_timesteps': 50000,
        'learning_rate': 3e-4,
        'gamma': 0.99,
        'clip_range': 0.2,
    },

    # Mamba Config (cutting-edge SSM - replaces LSTM/Transformer)
    'mamba': {
        'sequence_length': 50,
        'd_model': 128,
        'd_state': 16,
        'd_conv': 4,
        'expand': 2,
        'num_layers': 4,
        'epochs': 50,
        'batch_size': 64,
        'learning_rate': 1e-4,
        'weight_decay': 0.01,
    },

    # HireVAE Config (cutting-edge VAE - replaces HMM for regime detection)
    'hirevae': {
        'hidden_size': 128,
        'latent_size': 32,
        'num_regimes': 4,
        'epochs': 100,
        'batch_size': 256,
        'learning_rate': 1e-3,
        'weight_decay': 0.01,
    },

    # Decision Transformer Config (offline RL - complements PPO)
    'dt': {
        'd_model': 128,
        'n_heads': 4,
        'n_layers': 4,
        'context_length': 20,
        'epochs': 50,
        'batch_size': 64,
        'learning_rate': 1e-4,
        'weight_decay': 0.01,
    },

    # Ensemble Config
    'ensemble': {
        'min_confidence': 0.5,
        'agreement_threshold': 0.6,
    },

    # Attention Meta-Learner Config (learns to weight model predictions)
    'meta': {
        'market_dim': 80,
        'num_models': 4,
        'num_regimes': 4,
        'd_model': 64,
        'n_heads': 4,
        'epochs': 50,
        'batch_size': 64,
        'learning_rate': 1e-4,
        'weight_decay': 0.01,
        'model_names': ['hirevae', 'mamba', 'dt', 'ppo'],
    },

    # Self-Supervised Pre-training Config (Masked Autoencoder)
    'pretrain': {
        'sequence_length': 50,
        'patch_size': 5,
        'd_model': 128,
        'encoder_layers': 4,
        'decoder_layers': 2,
        'n_heads': 4,
        'mask_ratio': 0.25,
        'epochs': 100,
        'batch_size': 64,
        'learning_rate': 1e-4,
        'weight_decay': 0.05,
        'warmup_epochs': 10,
    },
}

MODEL_SAVE_PATH = PROJECT_ROOT / 'storage' / 'models'
CACHE_PATH = PROJECT_ROOT / 'data' / 'training_cache'

# ============================================================================
# IMPORTS - Check availability
# ============================================================================

def check_dependencies() -> Dict[str, bool]:
    """Check which ML libraries are available."""
    deps = {}

    try:
        from hmmlearn import hmm
        deps['hmm'] = True
    except ImportError:
        deps['hmm'] = False
        logger.warning("hmmlearn not installed - HMM training disabled")

    try:
        import tensorflow as tf
        deps['tensorflow'] = True
    except ImportError:
        deps['tensorflow'] = False
        logger.warning("TensorFlow not installed - LSTM/Transformer training disabled")

    try:
        import torch
        deps['torch'] = True
    except ImportError:
        deps['torch'] = False
        logger.warning("PyTorch not installed - PPO training disabled")

    try:
        from einops import rearrange
        deps['einops'] = True
    except ImportError:
        deps['einops'] = False
        logger.warning("einops not installed - Mamba training disabled. Install with: pip install einops")

    return deps

AVAILABLE_DEPS = check_dependencies()

# ============================================================================
# DATA LOADING
# ============================================================================

def generate_synthetic_data(
    symbols: List[str],
    bars_per_symbol: int = 5000
) -> Dict[str, pd.DataFrame]:
    """
    Generate synthetic OHLCV data for training when MT5 is not available.

    Uses geometric Brownian motion with regime switching for realistic price dynamics.
    """
    logger.info("Generating synthetic training data...")

    data = {}

    for symbol in symbols:
        np.random.seed(hash(symbol) % 2**32)

        # Base parameters by symbol type
        if 'USD' in symbol and symbol.startswith(('XAU', 'XAG')):
            # Metals
            base_price = 2000 if 'XAU' in symbol else 25
            volatility = 0.015
        elif any(c in symbol for c in ['BTC', 'ETH', 'LTC', 'SOL', 'BCH', 'BNB']):
            # Crypto
            base_price = 45000 if 'BTC' in symbol else (2500 if 'ETH' in symbol else 100)
            volatility = 0.025
        elif any(idx in symbol for idx in ['NAS', 'SPX', 'UK', 'US30']):
            # Indices
            base_price = 15000
            volatility = 0.012
        else:
            # Forex
            base_price = 1.10
            volatility = 0.008

        # Generate price series with regime switching
        prices = [base_price]
        regime = 0  # 0=trending up, 1=trending down, 2=ranging

        for i in range(bars_per_symbol - 1):
            # Regime switching
            if np.random.random() < 0.02:
                regime = np.random.randint(0, 3)

            # Drift based on regime
            if regime == 0:
                drift = 0.0002
            elif regime == 1:
                drift = -0.0002
            else:
                drift = 0

            # Random return
            ret = drift + volatility * np.random.randn()
            prices.append(prices[-1] * (1 + ret))

        prices = np.array(prices)

        # Generate OHLCV
        dates = pd.date_range(
            end=datetime.now(),
            periods=bars_per_symbol,
            freq='1h'
        )

        # Create realistic OHLC from close
        noise = volatility * 0.3
        df = pd.DataFrame({
            'time': dates,
            'open': prices * (1 + noise * np.random.randn(len(prices))),
            'high': prices * (1 + abs(noise * np.random.randn(len(prices)))),
            'low': prices * (1 - abs(noise * np.random.randn(len(prices)))),
            'close': prices,
            'volume': np.random.randint(1000, 10000, len(prices)).astype(float)
        })

        # Ensure high >= close >= low
        df['high'] = df[['open', 'high', 'close']].max(axis=1)
        df['low'] = df[['open', 'low', 'close']].min(axis=1)

        data[symbol] = df
        logger.info(f"  {symbol}: {len(df)} bars generated")

    return data


def fetch_mt5_data(
    symbols: List[str],
    timeframe: str = 'H1',
    bars_per_symbol: int = 5000
) -> Optional[Dict[str, pd.DataFrame]]:
    """
    Fetch real OHLCV data from MetaTrader 5.

    Uses GFT MT5 instance which requires .x suffix for symbols.

    Args:
        symbols: List of base symbols (e.g., ['XAUUSD', 'EURUSD'])
        timeframe: MT5 timeframe string (H1, M15, D1, etc.)
        bars_per_symbol: Number of bars to fetch per symbol

    Returns:
        Dict mapping symbol to DataFrame, or None if MT5 unavailable
    """
    try:
        import MetaTrader5 as mt5
    except ImportError:
        logger.warning("MetaTrader5 package not installed")
        return None

    # Initialize MT5
    if not mt5.initialize():
        logger.warning(f"MT5 initialization failed: {mt5.last_error()}")
        return None

    logger.info("Connected to MT5, fetching real market data...")

    # Map timeframe string to MT5 constant
    timeframe_map = {
        'M1': mt5.TIMEFRAME_M1,
        'M5': mt5.TIMEFRAME_M5,
        'M15': mt5.TIMEFRAME_M15,
        'M30': mt5.TIMEFRAME_M30,
        'H1': mt5.TIMEFRAME_H1,
        'H4': mt5.TIMEFRAME_H4,
        'D1': mt5.TIMEFRAME_D1,
        'W1': mt5.TIMEFRAME_W1,
        'MN1': mt5.TIMEFRAME_MN1,
    }

    mt5_timeframe = timeframe_map.get(timeframe, mt5.TIMEFRAME_H1)

    data = {}

    for symbol in symbols:
        # Add .x suffix for GFT MT5 instance
        mt5_symbol = f"{symbol}.x"

        # Ensure symbol is selected
        if not mt5.symbol_select(mt5_symbol, True):
            logger.warning(f"  {mt5_symbol}: Failed to select symbol, skipping")
            continue

        # Fetch OHLCV data
        rates = mt5.copy_rates_from_pos(mt5_symbol, mt5_timeframe, 0, bars_per_symbol)

        if rates is None or len(rates) == 0:
            logger.warning(f"  {mt5_symbol}: No data returned, skipping")
            continue

        # Convert to DataFrame
        df = pd.DataFrame(rates)

        # MT5 returns: time, open, high, low, close, tick_volume, spread, real_volume
        # Rename to match expected format
        df = df.rename(columns={
            'tick_volume': 'volume'
        })

        # Convert time from unix timestamp to datetime
        df['time'] = pd.to_datetime(df['time'], unit='s')

        # Keep only required columns
        df = df[['time', 'open', 'high', 'low', 'close', 'volume']]

        # Store with base symbol name (without .x suffix)
        data[symbol] = df
        logger.info(f"  {symbol}: {len(df)} bars fetched from MT5")

    mt5.shutdown()

    if not data:
        logger.warning("No data fetched from MT5 for any symbol")
        return None

    return data


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add technical features for model training."""
    df = df.copy()

    # Returns
    df['returns'] = df['close'].pct_change()
    df['log_returns'] = np.log(df['close'] / df['close'].shift(1))

    # Volatility
    df['volatility_20'] = df['returns'].rolling(20).std()
    df['volatility_50'] = df['returns'].rolling(50).std()

    # Moving averages
    df['sma_10'] = df['close'].rolling(10).mean()
    df['sma_20'] = df['close'].rolling(20).mean()
    df['sma_50'] = df['close'].rolling(50).mean()
    df['ema_10'] = df['close'].ewm(span=10).mean()
    df['ema_20'] = df['close'].ewm(span=20).mean()

    # Price relative to MAs
    df['close_sma20_ratio'] = df['close'] / df['sma_20']
    df['close_sma50_ratio'] = df['close'] / df['sma_50']
    df['sma20_sma50_ratio'] = df['sma_20'] / df['sma_50']

    # RSI
    delta = df['close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    df['rsi'] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = df['close'].ewm(span=12).mean()
    ema26 = df['close'].ewm(span=26).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']

    # ATR
    high_low = df['high'] - df['low']
    high_close = abs(df['high'] - df['close'].shift(1))
    low_close = abs(df['low'] - df['close'].shift(1))
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr'] = tr.rolling(14).mean()
    df['atr_pct'] = df['atr'] / df['close']

    # Bollinger Bands
    df['bb_middle'] = df['close'].rolling(20).mean()
    bb_std = df['close'].rolling(20).std()
    df['bb_upper'] = df['bb_middle'] + 2 * bb_std
    df['bb_lower'] = df['bb_middle'] - 2 * bb_std
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
    df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)

    # Momentum
    df['momentum_10'] = df['close'] / df['close'].shift(10) - 1
    df['momentum_20'] = df['close'] / df['close'].shift(20) - 1

    # Volume features
    df['volume_sma'] = df['volume'].rolling(20).mean()
    df['volume_ratio'] = df['volume'] / (df['volume_sma'] + 1)

    # Target: future return (next bar direction)
    df['future_return'] = df['close'].shift(-1) / df['close'] - 1
    df['future_direction'] = np.sign(df['future_return'])

    # Drop NaN rows
    df = df.dropna()

    return df


def clean_data(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Remove NaN and infinity values from training data."""
    original_len = len(df)

    # Replace inf with NaN
    df = df.replace([np.inf, -np.inf], np.nan)

    # Drop rows with NaN
    df = df.dropna()

    dropped = original_len - len(df)
    if dropped > 0:
        logger.info(f"    {symbol}: Dropped {dropped} rows with NaN/inf ({dropped/original_len*100:.1f}%)")

    return df


def prepare_sequences(
    df: pd.DataFrame,
    sequence_length: int = 50,
    feature_cols: List[str] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert DataFrame to sequences for LSTM/Transformer."""

    if feature_cols is None:
        # Default feature columns
        feature_cols = [
            'returns', 'log_returns', 'volatility_20', 'volatility_50',
            'close_sma20_ratio', 'close_sma50_ratio', 'sma20_sma50_ratio',
            'rsi', 'macd', 'macd_signal', 'macd_hist',
            'atr_pct', 'bb_width', 'bb_position',
            'momentum_10', 'momentum_20', 'volume_ratio'
        ]

    # Filter to available columns
    feature_cols = [c for c in feature_cols if c in df.columns]

    features = df[feature_cols].values
    targets = df['future_direction'].values

    # Normalize features
    mean = np.nanmean(features, axis=0)
    std = np.nanstd(features, axis=0) + 1e-8
    features = (features - mean) / std

    # Replace any remaining NaN/Inf
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    # Create sequences
    X, y = [], []
    for i in range(sequence_length, len(features) - 1):
        X.append(features[i-sequence_length:i])
        y.append(targets[i])

    return np.array(X), np.array(y)


def train_test_split_temporal(
    data: Dict[str, pd.DataFrame],
    train_ratio: float = 0.8
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    """Split data temporally (no lookahead bias)."""

    train_data = {}
    test_data = {}

    for symbol, df in data.items():
        split_idx = int(len(df) * train_ratio)
        train_data[symbol] = df.iloc[:split_idx].copy()
        test_data[symbol] = df.iloc[split_idx:].copy()
        logger.info(f"  {symbol}: {len(train_data[symbol])} train, {len(test_data[symbol])} test")

    return train_data, test_data


# ============================================================================
# MODEL TRAINING
# ============================================================================

def train_hmm(data: Dict[str, pd.DataFrame], config: dict) -> Any:
    """Train HMM regime detection model."""

    if not AVAILABLE_DEPS.get('hmm', False):
        logger.error("hmmlearn not available, skipping HMM training")
        return None

    logger.info("=" * 60)
    logger.info("Training HMM Regime Model")
    logger.info("=" * 60)

    from models.regime.hmm import HMMRegimeModel

    model = HMMRegimeModel(
        n_regimes=config['n_regimes'],
        n_iter=config['n_iter'],
        covariance_type=config['covariance_type']
    )

    # Combine all symbols for regime training
    observations = []
    for symbol, df in data.items():
        if 'returns' not in df.columns:
            df = add_features(df)

        returns = df['returns'].dropna().values
        volatility = df['volatility_20'].dropna().values

        min_len = min(len(returns), len(volatility))
        if min_len > 100:
            obs = np.column_stack([returns[-min_len:], volatility[-min_len:]])
            observations.append(obs)
            logger.info(f"  {symbol}: {min_len} observations")

    if not observations:
        logger.error("No valid observations for HMM training")
        return None

    combined = np.vstack(observations)

    # Clean observations - remove inf and nan values
    original_len = len(combined)
    combined = np.where(np.isinf(combined), np.nan, combined)
    mask = ~np.isnan(combined).any(axis=1)
    combined = combined[mask]
    logger.info(f"Cleaned observations: {original_len} -> {len(combined)} ({original_len - len(combined)} removed)")

    # Standardize observations to prevent overflow in HMM Gaussian calculations
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    combined = scaler.fit_transform(combined)

    # Clip extreme values (beyond 5 std devs)
    combined = np.clip(combined, -5, 5)

    logger.info(f"Standardized observations: mean={combined.mean():.4f}, std={combined.std():.4f}")
    logger.info(f"Training on {len(combined)} total observations")

    try:
        model.fit(combined)

        # Save
        save_path = MODEL_SAVE_PATH / 'hmm' / 'hmm_regime.joblib'
        model.save(str(save_path))
        logger.info(f"Saved HMM model to {save_path}")

        return model
    except Exception as e:
        logger.error(f"HMM training failed: {e}")
        return None


def train_lstm(data: Dict[str, pd.DataFrame], config: dict) -> Any:
    """Train LSTM with attention model."""

    if not AVAILABLE_DEPS.get('tensorflow', False):
        logger.error("TensorFlow not available, skipping LSTM training")
        return None

    logger.info("=" * 60)
    logger.info("Training LSTM Attention Model")
    logger.info("=" * 60)

    from models.temporal.lstm_attention import LSTMAttentionModel

    # Prepare sequences from all symbols
    X_all, y_all = [], []
    for symbol, df in data.items():
        if 'returns' not in df.columns:
            df = add_features(df)

        X, y = prepare_sequences(df, config['sequence_length'])
        if len(X) > 0:
            X_all.append(X)
            y_all.append(y)
            logger.info(f"  {symbol}: {len(X)} sequences")

    if not X_all:
        logger.error("No valid sequences for LSTM training")
        return None

    X_combined = np.vstack(X_all)
    y_combined = np.concatenate(y_all)

    # Shuffle
    indices = np.random.permutation(len(X_combined))
    X_combined = X_combined[indices]
    y_combined = y_combined[indices]

    logger.info(f"Total training samples: {len(X_combined)}")
    logger.info(f"Feature shape: {X_combined.shape}")

    # Initialize model
    input_shape = (X_combined.shape[1], X_combined.shape[2])

    try:
        model = LSTMAttentionModel(input_shape=input_shape)

        # Prepare targets (direction as classification: -1, 0, +1)
        # Convert to 3-class one-hot or regression
        y_train = y_combined.reshape(-1, 1)

        # Add dummy magnitude and confidence columns if needed
        y_train_full = np.hstack([
            y_train,  # direction
            np.abs(y_combined.reshape(-1, 1)) * 0.01,  # magnitude proxy
            np.ones((len(y_combined), 1)) * 0.5  # confidence proxy
        ])

        model.fit(
            X_combined, y_train_full,
            epochs=config['epochs'],
            batch_size=config['batch_size'],
            validation_split=config['validation_split'],
            early_stopping_patience=config['early_stopping_patience']
        )

        # Save
        save_path = MODEL_SAVE_PATH / 'lstm' / 'lstm_attention.joblib'
        model.save(str(save_path))
        logger.info(f"Saved LSTM model to {save_path}")

        return model
    except Exception as e:
        logger.error(f"LSTM training failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def train_transformer(data: Dict[str, pd.DataFrame], config: dict) -> Any:
    """Train Transformer model."""

    if not AVAILABLE_DEPS.get('tensorflow', False):
        logger.error("TensorFlow not available, skipping Transformer training")
        return None

    logger.info("=" * 60)
    logger.info("Training Temporal Transformer Model")
    logger.info("=" * 60)

    from models.temporal.transformer import TemporalTransformer

    # Same sequence preparation as LSTM
    X_all, y_all = [], []
    for symbol, df in data.items():
        if 'returns' not in df.columns:
            df = add_features(df)

        X, y = prepare_sequences(df, config['sequence_length'])
        if len(X) > 0:
            X_all.append(X)
            y_all.append(y)
            logger.info(f"  {symbol}: {len(X)} sequences")

    if not X_all:
        logger.error("No valid sequences for Transformer training")
        return None

    X_combined = np.vstack(X_all)
    y_combined = np.concatenate(y_all)

    indices = np.random.permutation(len(X_combined))
    X_combined = X_combined[indices]
    y_combined = y_combined[indices]

    logger.info(f"Total training samples: {len(X_combined)}")

    input_shape = (X_combined.shape[1], X_combined.shape[2])

    try:
        model = TemporalTransformer(input_shape=input_shape)

        y_train_full = np.hstack([
            y_combined.reshape(-1, 1),
            np.abs(y_combined.reshape(-1, 1)) * 0.01,
            np.ones((len(y_combined), 1)) * 0.5
        ])

        model.fit(
            X_combined, y_train_full,
            epochs=config['epochs'],
            batch_size=config['batch_size'],
            validation_split=config['validation_split'],
            early_stopping_patience=config['early_stopping_patience']
        )

        save_path = MODEL_SAVE_PATH / 'transformer' / 'transformer.joblib'
        model.save(str(save_path))
        logger.info(f"Saved Transformer model to {save_path}")

        return model
    except Exception as e:
        logger.error(f"Transformer training failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def train_ppo(data: Dict[str, pd.DataFrame], config: dict) -> Any:
    """Train PPO reinforcement learning model using stable-baselines3."""

    if not AVAILABLE_DEPS.get('torch', False):
        logger.error("PyTorch not available, skipping PPO training")
        return None

    logger.info("=" * 60)
    logger.info("Training PPO Agent")
    logger.info("=" * 60)

    # Check for stable-baselines3
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv
        SB3_AVAILABLE = True
    except ImportError:
        logger.error("stable-baselines3 not installed. Install with: pip install stable-baselines3")
        return None

    # Import our trading environment
    from models.reinforcement.trading_env import DiscreteTradingEnv

    # Combine all symbol data for training
    combined_df = None
    for symbol, df in data.items():
        if combined_df is None:
            combined_df = df.copy()
        else:
            # Use the longest dataset
            if len(df) > len(combined_df):
                combined_df = df.copy()

    if combined_df is None or len(combined_df) < 100:
        logger.error("Insufficient data for PPO training")
        return None

    logger.info(f"Training on {len(combined_df)} bars of data")

    # Create environment
    def make_env():
        return DiscreteTradingEnv(
            df=combined_df,
            window_size=50,
            transaction_cost=0.0001
        )

    env = DummyVecEnv([make_env])

    # Create PPO model
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=config.get('learning_rate', 3e-4),
        gamma=config.get('gamma', 0.99),
        clip_range=config.get('clip_range', 0.2),
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        verbose=1
    )

    # Train
    total_timesteps = config.get('total_timesteps', 100000)
    logger.info(f"Training PPO for {total_timesteps} timesteps...")

    try:
        model.learn(total_timesteps=total_timesteps, progress_bar=True)
    except Exception as e:
        logger.error(f"PPO training failed: {e}")
        return None

    # Save model
    save_path = MODEL_SAVE_PATH / 'ppo'
    save_path.mkdir(parents=True, exist_ok=True)
    model_path = save_path / 'ppo_trader.zip'
    model.save(str(model_path))
    logger.info(f"Saved PPO model to {model_path}")

    # Also save as joblib for consistency with other models
    joblib_path = save_path / 'ppo_trader.joblib'
    joblib.dump({'model_path': str(model_path), 'type': 'stable_baselines3_ppo'}, joblib_path)

    # Evaluate final performance
    env_eval = make_env()
    obs, _ = env_eval.reset()
    total_reward = 0
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, info = env_eval.step(action)
        total_reward += reward

    logger.info(f"Final evaluation - Total PnL: {info['total_pnl']:.4f}, "
                f"Trades: {info['total_trades']}")

    return model


def train_mamba(data: Dict[str, pd.DataFrame], config: dict) -> Any:
    """
    Train FinancialMamba model (Selective State Space Model).

    This is the cutting-edge architecture from 2024 that replaces
    both LSTM and Transformer with O(n) linear complexity.
    """

    if not AVAILABLE_DEPS.get('torch', False):
        logger.error("PyTorch not available, skipping Mamba training")
        return None

    if not AVAILABLE_DEPS.get('einops', False):
        logger.error("einops not available, skipping Mamba training. Install with: pip install einops")
        return None

    logger.info("=" * 60)
    logger.info("Training FinancialMamba (Selective State Space Model)")
    logger.info("=" * 60)
    logger.info("This is the cutting-edge architecture replacing LSTM/Transformer")

    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
        from models.temporal.mamba_financial import FinancialMamba
    except ImportError as e:
        logger.error(f"Failed to import Mamba dependencies: {e}")
        return None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Prepare sequences
    seq_len = config.get('sequence_length', 50)
    X_list, y_list = [], []

    for symbol, df in data.items():
        if len(df) < seq_len + 1:
            continue

        # Get feature columns (exclude OHLCV and time)
        exclude = ['open', 'high', 'low', 'close', 'volume', 'tick_volume', 'time', 'spread', 'real_volume']
        feature_cols = [c for c in df.columns if c not in exclude]

        if not feature_cols:
            logger.warning(f"No features for {symbol}, skipping")
            continue

        features = df[feature_cols].values
        prices = df['close'].values

        # Create sequences
        for i in range(seq_len, len(df)):
            X_list.append(features[i-seq_len:i])

            # Target: direction classification (0=sell, 1=hold, 2=buy)
            future_return = (prices[i] - prices[i-1]) / prices[i-1] if i < len(prices) else 0
            if future_return > 0.0005:  # >0.05% = buy
                y_list.append(2)
            elif future_return < -0.0005:  # <-0.05% = sell
                y_list.append(0)
            else:
                y_list.append(1)  # hold

    if not X_list:
        logger.error("No sequences created for Mamba training")
        return None

    X = np.array(X_list)
    y = np.array(y_list)

    # Handle NaN/Inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # Train/test split (temporal)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    logger.info(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    logger.info(f"Input size: {X_train.shape[2]} features, Sequence length: {X_train.shape[1]}")
    logger.info(f"Class distribution - Sell: {(y_train==0).sum()}, Hold: {(y_train==1).sum()}, Buy: {(y_train==2).sum()}")

    # Create model
    model = FinancialMamba(
        input_size=X_train.shape[2],
        d_model=config.get('d_model', 128),
        d_state=config.get('d_state', 16),
        d_conv=config.get('d_conv', 4),
        expand=config.get('expand', 2),
        num_layers=config.get('num_layers', 4),
        seq_len=seq_len,
        num_classes=3,
        dropout=0.1,
    ).to(device)

    # Data loaders
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.LongTensor(y_train)
    )
    test_dataset = TensorDataset(
        torch.FloatTensor(X_test),
        torch.LongTensor(y_test)
    )

    batch_size = config.get('batch_size', 64)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Training setup
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.get('learning_rate', 1e-4),
        weight_decay=config.get('weight_decay', 0.01)
    )
    epochs = config.get('epochs', 50)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    # Training loop
    best_val_acc = 0
    best_model_state = None

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            logits, _ = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            correct += (predicted == y_batch).sum().item()
            total += y_batch.size(0)

        scheduler.step()

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits, _ = model(X_batch)
                _, predicted = torch.max(logits, 1)
                val_correct += (predicted == y_batch).sum().item()
                val_total += y_batch.size(0)

        val_acc = val_correct / val_total if val_total > 0 else 0
        train_acc = correct / total if total > 0 else 0

        if (epoch + 1) % 10 == 0 or epoch == 0:
            logger.info(f"Epoch {epoch+1}/{epochs}: Loss={total_loss/len(train_loader):.4f}, "
                       f"Train Acc={train_acc:.2%}, Val Acc={val_acc:.2%}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()

    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # Save model
    save_path = MODEL_SAVE_PATH / 'mamba'
    save_path.mkdir(parents=True, exist_ok=True)
    model_path = save_path / 'financial_mamba.pt'
    model.save(str(model_path))

    logger.info(f"Best validation accuracy: {best_val_acc:.2%}")
    logger.info(f"Saved FinancialMamba to {model_path}")

    return model


def prepare_flat_features(data: Dict[str, pd.DataFrame]) -> np.ndarray:
    """Prepare flat feature array from data dict (for HireVAE)."""
    all_features = []
    for symbol, df in data.items():
        feature_cols = [c for c in df.columns if c not in
                       ['open', 'high', 'low', 'close', 'volume', 'tick_volume', 'time', 'spread', 'real_volume',
                        'future_return', 'future_direction']]
        if feature_cols:
            features = df[feature_cols].values
            # Remove NaN/Inf rows
            features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
            mask = ~np.isnan(features).any(axis=1) & ~np.isinf(features).any(axis=1)
            features = features[mask]
            if len(features) > 0:
                all_features.append(features)

    return np.vstack(all_features) if all_features else np.array([])


def train_hirevae(data: Dict[str, pd.DataFrame], config: dict) -> Any:
    """
    Train HireVAE (Hierarchical Regime-Switch VAE) model.

    This is the cutting-edge replacement for HMM that:
    - Learns non-linear regime boundaries
    - Adapts online to new market conditions
    - Provides uncertainty estimates
    """

    if not AVAILABLE_DEPS.get('torch', False):
        logger.error("PyTorch not available, skipping HireVAE training")
        return None

    logger.info("=" * 60)
    logger.info("Training HireVAE (Hierarchical Regime-Switch VAE)")
    logger.info("=" * 60)
    logger.info("This is the cutting-edge replacement for HMM regime detection")

    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from models.regime.hirevae import HireVAE
    except ImportError as e:
        logger.error(f"Failed to import HireVAE dependencies: {e}")
        return None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Prepare flat features (not sequences - VAE works on single observations)
    X_all = prepare_flat_features(data)

    if len(X_all) == 0:
        logger.error("No valid features for HireVAE training")
        return None

    # Train/test split (temporal)
    split_idx = int(len(X_all) * 0.8)
    X_train = X_all[:split_idx]
    X_test = X_all[split_idx:]

    # Normalize
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    logger.info(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    logger.info(f"Feature dimensions: {X_train.shape[1]}")

    # Create model
    model = HireVAE(
        input_size=X_train.shape[1],
        hidden_size=config.get('hidden_size', 128),
        latent_size=config.get('latent_size', 32),
        num_regimes=config.get('num_regimes', 4),
    ).to(device)

    # Data loaders
    train_dataset = TensorDataset(torch.FloatTensor(X_train))
    test_dataset = TensorDataset(torch.FloatTensor(X_test))

    batch_size = config.get('batch_size', 256)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.get('learning_rate', 1e-3),
        weight_decay=config.get('weight_decay', 0.01)
    )
    epochs = config.get('epochs', 100)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Training loop
    best_val_loss = float('inf')
    best_model_state = None

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        total_recon = 0
        total_kl = 0

        for (batch,) in train_loader:
            batch = batch.to(device)

            outputs = model(batch)
            # KL warmup: gradually increase beta from 0 to 1 over first 20 epochs
            beta = min(1.0, epoch / 20)
            losses = model.loss(batch, outputs, beta=beta)

            optimizer.zero_grad()
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += losses['total'].item()
            total_recon += losses['recon'].item()
            total_kl += losses['kl'].item()

        scheduler.step()

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for (batch,) in test_loader:
                batch = batch.to(device)
                outputs = model(batch)
                losses = model.loss(batch, outputs, beta=1.0)
                val_loss += losses['total'].item()

        val_loss /= len(test_loader)

        if (epoch + 1) % 20 == 0 or epoch == 0:
            logger.info(f"Epoch {epoch+1}/{epochs}: Loss={total_loss/len(train_loader):.4f}, "
                       f"Recon={total_recon/len(train_loader):.4f}, "
                       f"KL={total_kl/len(train_loader):.4f}, Val Loss={val_loss:.4f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()

    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # Analyze regime distribution on test set
    model.eval()
    with torch.no_grad():
        test_tensor = torch.FloatTensor(X_test).to(device)
        outputs = model(test_tensor)
        regimes = outputs['regime'].cpu().numpy()

        logger.info("\nRegime Distribution on Test Set:")
        for i, name in enumerate(model.regime_names):
            count = (regimes == i).sum()
            pct = count / len(regimes) * 100
            logger.info(f"  {name}: {count} samples ({pct:.1f}%)")

    # Save model
    save_path = MODEL_SAVE_PATH / 'regime'
    save_path.mkdir(parents=True, exist_ok=True)
    model_path = save_path / 'hirevae.pt'
    model.save(str(model_path))

    # Save normalization params
    norm_path = save_path / 'hirevae_norm.npz'
    np.savez(norm_path, mean=mean, std=std)

    logger.info(f"Best validation loss: {best_val_loss:.4f}")
    logger.info(f"Saved HireVAE to {model_path}")
    logger.info(f"Saved normalization params to {norm_path}")

    return model


def prepare_trajectories(data: Dict[str, pd.DataFrame], config: dict) -> Tuple[np.ndarray, ...]:
    """
    Prepare trajectory data from historical trades for Decision Transformer.

    Returns:
        states, actions, rewards, dones as numpy arrays
    """
    all_states = []
    all_actions = []
    all_rewards = []
    all_dones = []

    for symbol, df in data.items():
        feature_cols = [c for c in df.columns if c not in
                       ['open', 'high', 'low', 'close', 'volume', 'tick_volume', 'time', 'spread',
                        'real_volume', 'future_return', 'future_direction']]

        if not feature_cols:
            continue

        states = df[feature_cols].values

        # Generate pseudo-actions and rewards from price movement
        returns = df['close'].pct_change().values

        # Action: 0=sell if return < -0.001, 2=buy if return > 0.001, else 1=hold
        actions = np.ones(len(returns), dtype=np.int64)
        actions[returns < -0.001] = 0  # Sell
        actions[returns > 0.001] = 2   # Buy

        # Reward: return * action_direction
        rewards = np.zeros(len(returns))
        rewards[actions == 2] = returns[actions == 2]   # Long positions
        rewards[actions == 0] = -returns[actions == 0]  # Short positions

        # Dones: end of each day (simplified: every 24 bars for H1)
        dones = np.zeros(len(returns), dtype=bool)
        dones[::24] = True
        dones[-1] = True

        # Remove NaN
        valid = ~np.isnan(states).any(axis=1) & ~np.isnan(rewards)

        all_states.append(states[valid])
        all_actions.append(actions[valid])
        all_rewards.append(rewards[valid])
        all_dones.append(dones[valid])

    if not all_states:
        return np.array([]), np.array([]), np.array([]), np.array([])

    return (
        np.vstack(all_states),
        np.concatenate(all_actions),
        np.concatenate(all_rewards),
        np.concatenate(all_dones),
    )


def compute_returns_to_go(rewards: np.ndarray, dones: np.ndarray, gamma: float = 0.99) -> np.ndarray:
    """Compute discounted return-to-go for each timestep."""
    rtg = np.zeros_like(rewards)
    running = 0

    for i in reversed(range(len(rewards))):
        if dones[i]:
            running = 0
        running = rewards[i] + gamma * running
        rtg[i] = running

    return rtg


def create_dt_sequences(
    states: np.ndarray,
    actions: np.ndarray,
    rtg: np.ndarray,
    dones: np.ndarray,
    context_len: int,
) -> Tuple[np.ndarray, ...]:
    """Create training sequences for Decision Transformer."""
    X_states, X_actions, X_rtg, X_ts, y_actions = [], [], [], [], []

    for i in range(context_len, len(states)):
        # Check no episode boundary in context
        if np.any(dones[i-context_len:i-1]):
            continue

        X_states.append(states[i-context_len:i])
        X_actions.append(actions[i-context_len:i])
        X_rtg.append(rtg[i-context_len:i, np.newaxis])
        X_ts.append(np.arange(context_len))
        y_actions.append(actions[i-1])  # Target is last action in sequence

    if not X_states:
        return tuple([np.array([]) for _ in range(5)])

    return (
        np.array(X_states),
        np.array(X_actions),
        np.array(X_rtg),
        np.array(X_ts),
        np.array(y_actions),
    )


def train_decision_transformer(data: Dict[str, pd.DataFrame], config: dict) -> Any:
    """
    Train Decision Transformer on trading trajectories.

    This is an offline RL method that frames trading as sequence modeling:
    - Given a sequence of (return-to-go, state, action) tuples
    - Predict actions that achieve the target return
    """

    if not AVAILABLE_DEPS.get('torch', False):
        logger.error("PyTorch not available, skipping Decision Transformer training")
        return None

    logger.info("=" * 60)
    logger.info("Training Decision Transformer (Offline RL)")
    logger.info("=" * 60)
    logger.info("Frames RL as sequence modeling - predicts actions for target returns")

    try:
        import torch
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, TensorDataset
        from models.reinforcement.decision_transformer import DecisionTransformer
    except ImportError as e:
        logger.error(f"Failed to import Decision Transformer dependencies: {e}")
        return None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Prepare trajectory data
    states, actions, rewards, dones = prepare_trajectories(data, config)

    if len(states) == 0:
        logger.error("No valid trajectories for Decision Transformer training")
        return None

    logger.info(f"Trajectories: {len(states)} steps, {dones.sum()} episodes")

    # Compute returns-to-go
    returns_to_go = compute_returns_to_go(rewards, dones, gamma=0.99)

    # Normalize returns-to-go
    rtg_mean = returns_to_go.mean()
    rtg_std = returns_to_go.std() + 1e-8
    returns_to_go = (returns_to_go - rtg_mean) / rtg_std

    # Create sequences
    context_len = config.get('context_length', 20)
    X_states, X_actions, X_rtg, X_timesteps, y_actions = create_dt_sequences(
        states, actions, returns_to_go, dones, context_len
    )

    if len(X_states) == 0:
        logger.error("No valid sequences created for Decision Transformer training")
        return None

    logger.info(f"Training sequences: {len(X_states)}, Context length: {context_len}")
    logger.info(f"State dim: {states.shape[1]}")
    logger.info(f"Action distribution - Sell: {(y_actions==0).sum()}, Hold: {(y_actions==1).sum()}, Buy: {(y_actions==2).sum()}")

    # Create model
    state_dim = states.shape[1]
    model = DecisionTransformer(
        state_dim=state_dim,
        action_dim=3,
        d_model=config.get('d_model', 128),
        n_heads=config.get('n_heads', 4),
        n_layers=config.get('n_layers', 4),
        max_length=context_len,
        dropout=0.1,
    ).to(device)

    # Data loader
    dataset = TensorDataset(
        torch.FloatTensor(X_states),
        torch.LongTensor(X_actions),
        torch.FloatTensor(X_rtg),
        torch.LongTensor(X_timesteps),
        torch.LongTensor(y_actions),
    )
    batch_size = config.get('batch_size', 64)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.get('learning_rate', 1e-4),
        weight_decay=config.get('weight_decay', 0.01)
    )
    epochs = config.get('epochs', 50)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Training loop
    best_loss = float('inf')
    best_model_state = None

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for states_b, actions_b, rtg_b, ts_b, targets in loader:
            states_b = states_b.to(device)
            actions_b = actions_b.to(device)
            rtg_b = rtg_b.to(device)
            ts_b = ts_b.to(device)
            targets = targets.to(device)

            logits = model(states_b, actions_b, rtg_b, ts_b)

            # Loss on last timestep action prediction
            loss = F.cross_entropy(logits[:, -1, :], targets)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

            # Accuracy
            _, predicted = torch.max(logits[:, -1, :], 1)
            correct += (predicted == targets).sum().item()
            total += targets.size(0)

        scheduler.step()
        avg_loss = total_loss / len(loader)
        accuracy = correct / total if total > 0 else 0

        if (epoch + 1) % 10 == 0 or epoch == 0:
            logger.info(f"Epoch {epoch+1}/{epochs}: Loss={avg_loss:.4f}, Accuracy={accuracy:.2%}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_model_state = model.state_dict().copy()

    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # Save model
    save_path = MODEL_SAVE_PATH / 'decision_transformer'
    save_path.mkdir(parents=True, exist_ok=True)
    model_path = save_path / 'dt_trader.pt'
    model.save(str(model_path))

    # Save RTG normalization params
    norm_path = save_path / 'dt_rtg_norm.npz'
    np.savez(norm_path, mean=rtg_mean, std=rtg_std)

    logger.info(f"Best training loss: {best_loss:.4f}")
    logger.info(f"Saved Decision Transformer to {model_path}")
    logger.info(f"Saved RTG normalization params to {norm_path}")

    return model


def simulate_model_predictions(
    data: Dict[str, pd.DataFrame],
    num_models: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate model predictions for meta-learner training.

    In production, these would come from actual model outputs.
    For training, we generate synthetic predictions based on future returns.

    Returns:
        market_features, model_predictions, regimes, target_directions
    """
    all_features = []
    all_predictions = []
    all_regimes = []
    all_targets = []

    for symbol, df in data.items():
        feature_cols = [c for c in df.columns if c not in
                       ['open', 'high', 'low', 'close', 'volume', 'tick_volume', 'time', 'spread',
                        'real_volume', 'future_return', 'future_direction']]

        if not feature_cols:
            continue

        features = df[feature_cols].values
        returns = df['close'].pct_change().values

        # Skip if too small
        if len(features) < 100:
            continue

        for i in range(50, len(features) - 1):
            # Market features at time t
            market = features[i]

            # Future return for target
            future_ret = returns[i + 1] if i + 1 < len(returns) else 0
            if np.isnan(future_ret):
                continue

            target_dir = 1.0 if future_ret > 0.0005 else (-1.0 if future_ret < -0.0005 else 0.0)

            # Simulate model predictions with varying accuracy
            # Each model has different strengths/weaknesses
            preds = []
            for m in range(num_models):
                # Base prediction influenced by true direction with noise
                accuracy = 0.5 + 0.1 * (m % 3)  # Models have 50-70% accuracy
                noise = np.random.randn() * 0.3

                if np.random.rand() < accuracy:
                    direction = target_dir + noise
                else:
                    direction = -target_dir + noise

                direction = np.clip(direction, -1, 1)
                confidence = 0.3 + 0.4 * np.random.rand()

                preds.append([direction, confidence])

            # Simulate regime (0-3) based on volatility
            volatility = np.abs(returns[max(0, i-20):i]).mean() if i > 20 else 0.01
            regime = int(min(3, volatility / 0.005))

            all_features.append(market)
            all_predictions.append(preds)
            all_regimes.append(regime)
            all_targets.append(target_dir)

    if not all_features:
        return np.array([]), np.array([]), np.array([]), np.array([])

    return (
        np.array(all_features),
        np.array(all_predictions),
        np.array(all_regimes),
        np.array(all_targets),
    )


def train_attention_meta_learner(data: Dict[str, pd.DataFrame], config: dict) -> Any:
    """
    Train Attention-Based Meta-Learner that combines model predictions.

    The meta-learner uses cross-attention between market state and model
    predictions to dynamically weight which models to trust in different
    market conditions.
    """

    if not AVAILABLE_DEPS.get('torch', False):
        logger.error("PyTorch not available, skipping Meta-Learner training")
        return None

    logger.info("=" * 60)
    logger.info("Training Attention Meta-Learner")
    logger.info("=" * 60)
    logger.info("Learns to dynamically weight model predictions by market context")

    try:
        import torch
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, TensorDataset
        from models.ensemble_attention import AttentionMetaLearner
    except ImportError as e:
        logger.error(f"Failed to import Meta-Learner dependencies: {e}")
        return None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Simulate model predictions for training
    num_models = config.get('num_models', 4)
    market_features, model_predictions, regimes, target_directions = simulate_model_predictions(
        data, num_models
    )

    if len(market_features) == 0:
        logger.error("No valid data for Meta-Learner training")
        return None

    # Normalize market features
    market_mean = market_features.mean(axis=0)
    market_std = market_features.std(axis=0) + 1e-8
    market_features = (market_features - market_mean) / market_std

    # Handle NaN/Inf
    market_features = np.nan_to_num(market_features, nan=0.0, posinf=0.0, neginf=0.0)

    # Train/test split
    split_idx = int(len(market_features) * 0.8)
    train_market = market_features[:split_idx]
    train_preds = model_predictions[:split_idx]
    train_regimes = regimes[:split_idx]
    train_targets = target_directions[:split_idx]

    test_market = market_features[split_idx:]
    test_preds = model_predictions[split_idx:]
    test_regimes = regimes[split_idx:]
    test_targets = target_directions[split_idx:]

    logger.info(f"Training samples: {len(train_market)}, Test samples: {len(test_market)}")
    logger.info(f"Market dim: {train_market.shape[1]}, Num models: {num_models}")

    # Create model
    model = AttentionMetaLearner(
        market_dim=train_market.shape[1],
        num_models=num_models,
        num_regimes=config.get('num_regimes', 4),
        d_model=config.get('d_model', 64),
        n_heads=config.get('n_heads', 4),
        dropout=0.1,
        model_names=config.get('model_names', ['hirevae', 'mamba', 'dt', 'ppo']),
    ).to(device)

    # Data loader
    train_dataset = TensorDataset(
        torch.FloatTensor(train_market),
        torch.FloatTensor(train_preds),
        torch.LongTensor(train_regimes),
        torch.FloatTensor(train_targets),
    )
    test_dataset = TensorDataset(
        torch.FloatTensor(test_market),
        torch.FloatTensor(test_preds),
        torch.LongTensor(test_regimes),
        torch.FloatTensor(test_targets),
    )

    batch_size = config.get('batch_size', 64)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.get('learning_rate', 1e-4),
        weight_decay=config.get('weight_decay', 0.01)
    )
    epochs = config.get('epochs', 50)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Training loop
    best_val_loss = float('inf')
    best_model_state = None

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for market_b, preds_b, regime_b, target_b in train_loader:
            market_b = market_b.to(device)
            preds_b = preds_b.to(device)
            regime_b = regime_b.to(device)
            target_b = target_b.to(device)

            outputs = model(market_b, preds_b, regime_b)
            losses = model.loss(outputs, target_b)

            optimizer.zero_grad()
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += losses['total'].item()

            # Accuracy: direction match
            pred_dir = torch.sign(outputs['direction'])
            true_dir = torch.sign(target_b)
            correct += (pred_dir == true_dir).sum().item()
            total += target_b.size(0)

        scheduler.step()

        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for market_b, preds_b, regime_b, target_b in test_loader:
                market_b = market_b.to(device)
                preds_b = preds_b.to(device)
                regime_b = regime_b.to(device)
                target_b = target_b.to(device)

                outputs = model(market_b, preds_b, regime_b)
                losses = model.loss(outputs, target_b)
                val_loss += losses['total'].item()

                pred_dir = torch.sign(outputs['direction'])
                true_dir = torch.sign(target_b)
                val_correct += (pred_dir == true_dir).sum().item()
                val_total += target_b.size(0)

        avg_val_loss = val_loss / len(test_loader)
        train_acc = correct / total if total > 0 else 0
        val_acc = val_correct / val_total if val_total > 0 else 0

        if (epoch + 1) % 10 == 0 or epoch == 0:
            logger.info(f"Epoch {epoch+1}/{epochs}: Loss={total_loss/len(train_loader):.4f}, "
                       f"Train Acc={train_acc:.2%}, Val Acc={val_acc:.2%}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = model.state_dict().copy()

    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # Log learned model weights
    logger.info("\nLearned Model Bias Weights:")
    for name, weight in model.get_model_weights().items():
        logger.info(f"  {name}: {weight:.3f}")

    # Save model
    save_path = MODEL_SAVE_PATH / 'meta_learner'
    save_path.mkdir(parents=True, exist_ok=True)
    model_path = save_path / 'attention_meta.pt'
    model.save(str(model_path))

    # Save normalization params
    norm_path = save_path / 'meta_norm.npz'
    np.savez(norm_path, mean=market_mean, std=market_std)

    logger.info(f"Best validation loss: {best_val_loss:.4f}")
    logger.info(f"Saved AttentionMetaLearner to {model_path}")
    logger.info(f"Saved normalization params to {norm_path}")

    return model


def prepare_pretrain_sequences(data: Dict[str, pd.DataFrame], config: dict) -> np.ndarray:
    """
    Prepare sequences for self-supervised pre-training (no labels needed).

    Creates overlapping sequences from all symbols for MAE pre-training.
    """
    seq_len = config.get('sequence_length', 50)
    all_sequences = []

    for symbol, df in data.items():
        feature_cols = [c for c in df.columns if c not in
                       ['open', 'high', 'low', 'close', 'volume', 'tick_volume', 'time', 'spread',
                        'real_volume', 'future_return', 'future_direction']]

        if not feature_cols:
            continue

        features = df[feature_cols].values

        # Remove rows with NaN
        valid_mask = ~np.isnan(features).any(axis=1)
        features = features[valid_mask]

        if len(features) < seq_len:
            continue

        # Create overlapping sequences (stride = seq_len // 2)
        stride = max(1, seq_len // 2)
        for i in range(0, len(features) - seq_len, stride):
            seq = features[i:i + seq_len]
            if len(seq) == seq_len:
                all_sequences.append(seq)

    if not all_sequences:
        return np.array([])

    sequences = np.array(all_sequences)

    # Normalize across all sequences
    mean = sequences.mean(axis=(0, 1), keepdims=True)
    std = sequences.std(axis=(0, 1), keepdims=True) + 1e-8
    sequences = (sequences - mean) / std

    # Handle any remaining NaN/Inf
    sequences = np.nan_to_num(sequences, nan=0.0, posinf=0.0, neginf=0.0)

    return sequences


def train_pretrain(data: Dict[str, pd.DataFrame], config: dict) -> Any:
    """
    Self-supervised pre-training with Masked Autoencoder.

    Pre-trains an encoder on unlabeled market data using a masked
    reconstruction objective. The pre-trained encoder can then be
    transferred to downstream models like Mamba for improved performance.
    """

    if not AVAILABLE_DEPS.get('torch', False):
        logger.error("PyTorch not available, skipping pre-training")
        return None

    logger.info("=" * 60)
    logger.info("Self-Supervised Pre-training (Masked Autoencoder)")
    logger.info("=" * 60)
    logger.info("Learning robust market representations without labels")

    try:
        import torch
        from models.pretraining.masked_autoencoder import pretrain_mae
    except ImportError as e:
        logger.error(f"Failed to import pre-training dependencies: {e}")
        return None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Prepare sequences
    sequences = prepare_pretrain_sequences(data, config)

    if len(sequences) == 0:
        logger.error("No sequences prepared for pre-training")
        return None

    logger.info(f"Prepared {len(sequences)} sequences for pre-training")
    logger.info(f"Sequence shape: {sequences.shape[1]} timesteps x {sequences.shape[2]} features")

    # Pre-train
    save_path = MODEL_SAVE_PATH / 'pretrained' / 'mae_encoder.pt'

    model = pretrain_mae(
        data=sequences,
        epochs=config.get('epochs', 100),
        batch_size=config.get('batch_size', 64),
        learning_rate=config.get('learning_rate', 1e-4),
        weight_decay=config.get('weight_decay', 0.05),
        mask_ratio=config.get('mask_ratio', 0.25),
        d_model=config.get('d_model', 128),
        encoder_layers=config.get('encoder_layers', 4),
        decoder_layers=config.get('decoder_layers', 2),
        n_heads=config.get('n_heads', 4),
        warmup_epochs=config.get('warmup_epochs', 10),
        save_path=str(save_path),
    )

    logger.info("\nPre-training complete!")
    logger.info(f"Encoder weights saved to {save_path}")
    logger.info("Use PretrainedEncoderAdapter to transfer weights to Mamba or other models:")
    logger.info("  from models.pretraining import PretrainedEncoderAdapter")
    logger.info("  adapter = PretrainedEncoderAdapter('storage/models/pretrained/mae_encoder.pt')")
    logger.info("  adapter.transfer_to_model(your_model)")

    return model


def create_ensemble(
    hmm_model: Any,
    lstm_model: Any,
    transformer_model: Any,
    ppo_model: Any,
    config: dict
) -> Any:
    """Create and save ensemble meta-learner."""

    logger.info("=" * 60)
    logger.info("Creating Ensemble Meta-Learner")
    logger.info("=" * 60)

    from models.ensemble import EnsembleMetaLearner

    models = {}

    if hmm_model is not None:
        models['hmm'] = hmm_model
        logger.info("  Added HMM model to ensemble")

    if lstm_model is not None:
        models['lstm'] = lstm_model
        logger.info("  Added LSTM model to ensemble")

    if transformer_model is not None:
        models['transformer'] = transformer_model
        logger.info("  Added Transformer model to ensemble")

    if ppo_model is not None:
        models['ppo'] = ppo_model
        logger.info("  Added PPO model to ensemble")

    if not models:
        logger.error("No models available for ensemble")
        return None

    ensemble = EnsembleMetaLearner(
        models=models,
        min_confidence=config['min_confidence'],
        agreement_threshold=config['agreement_threshold']
    )

    # Save ensemble config (models are saved separately)
    save_path = MODEL_SAVE_PATH / 'ensemble' / 'ensemble_config.joblib'
    ensemble_config = {
        'model_names': list(models.keys()),
        'min_confidence': config['min_confidence'],
        'agreement_threshold': config['agreement_threshold'],
        'created_at': datetime.now().isoformat()
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(ensemble_config, save_path)
    logger.info(f"Saved ensemble config to {save_path}")

    return ensemble


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate_model(
    model: Any,
    test_data: Dict[str, pd.DataFrame],
    model_name: str
) -> Dict[str, float]:
    """Evaluate a trained model on test data."""

    logger.info(f"\nEvaluating {model_name}...")

    results = {}

    for symbol, df in test_data.items():
        if 'returns' not in df.columns:
            df = add_features(df)

        try:
            if model_name == 'hmm':
                # HMM predicts regimes, not directions
                returns = df['returns'].dropna().values
                volatility = df['volatility_20'].dropna().values
                min_len = min(len(returns), len(volatility))
                obs = np.column_stack([returns[-min_len:], volatility[-min_len:]])

                pred = model.predict(obs)
                # Check if regime prediction is useful
                results[symbol] = {'regime_prediction': 'available'}

            else:
                # LSTM/Transformer predict directions
                X, y_true = prepare_sequences(df, 50)
                if len(X) == 0:
                    continue

                correct = 0
                total = 0

                for i in range(len(X)):
                    try:
                        pred = model.predict(X[i:i+1])
                        pred_dir = np.sign(pred.direction) if hasattr(pred, 'direction') else 0
                        if pred_dir == y_true[i]:
                            correct += 1
                        total += 1
                    except:
                        pass

                if total > 0:
                    accuracy = correct / total
                    results[symbol] = {'accuracy': accuracy}
                    logger.info(f"  {symbol}: {accuracy:.2%} accuracy ({correct}/{total})")

        except Exception as e:
            logger.warning(f"  {symbol}: Evaluation failed - {e}")

    return results


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def run_training_pipeline(args):
    """Execute complete training pipeline."""

    logger.info("=" * 60)
    logger.info("SOVEREIGN V5 ML TRAINING PIPELINE")
    logger.info(f"Started at: {datetime.now()}")
    logger.info("=" * 60)

    config = TRAINING_CONFIG.copy()

    # Override from args
    if args.symbols:
        config['symbols'] = [s.strip() for s in args.symbols.split(',')]
    if args.timeframe:
        config['timeframe'] = args.timeframe
    if args.years:
        config['years_of_data'] = args.years

    logger.info(f"\nConfiguration:")
    logger.info(f"  Symbols: {config['symbols']}")
    logger.info(f"  Timeframe: {config['timeframe']}")
    logger.info(f"  Years of data: {config['years_of_data']}")
    logger.info(f"  Model to train: {args.model}")

    # Step 1: Load/Generate Data
    logger.info("\n[1/5] Loading Training Data...")

    # Calculate bars needed based on years of data
    # Assuming H1 timeframe: ~24 bars/day * 365 days * years
    bars_needed = int(24 * 365 * config['years_of_data'])

    # Try to fetch real MT5 data first, fall back to synthetic
    data = fetch_mt5_data(
        symbols=config['symbols'],
        timeframe=config['timeframe'],
        bars_per_symbol=bars_needed
    )

    if data is None:
        logger.info("MT5 data unavailable, using synthetic data for training")
        data = generate_synthetic_data(config['symbols'], bars_needed)
    else:
        logger.info(f"Successfully loaded real MT5 data for {len(data)} symbols")

    if not data:
        logger.error("No data loaded. Exiting.")
        return

    # Step 2: Add features
    logger.info("\n[2/5] Engineering Features...")
    for symbol in data:
        data[symbol] = add_features(data[symbol])
        data[symbol] = clean_data(data[symbol], symbol)
        logger.info(f"  {symbol}: {data[symbol].shape[1]} features, {len(data[symbol])} rows")

    # Step 3: Split
    logger.info("\n[3/5] Splitting Train/Test...")
    train_data, test_data = train_test_split_temporal(data, config['train_test_split'])

    # Step 4: Train models
    hmm_model, lstm_model, transformer_model, ppo_model = None, None, None, None

    if args.model in ['all', 'hmm']:
        logger.info("\n[4a/5] Training HMM...")
        hmm_model = train_hmm(train_data, config['hmm'])

    if args.model in ['all', 'lstm']:
        logger.info("\n[4b/5] Training LSTM...")
        lstm_model = train_lstm(train_data, config['lstm'])

    if args.model in ['all', 'transformer']:
        logger.info("\n[4c/5] Training Transformer...")
        transformer_model = train_transformer(train_data, config['transformer'])

    if args.model in ['all', 'ppo']:
        logger.info("\n[4d/5] Training PPO...")
        ppo_model = train_ppo(train_data, config['ppo'])

    mamba_model = None
    if args.model in ['all', 'mamba']:
        logger.info("\n[4e/5] Training Mamba (Selective State Space Model)...")
        mamba_model = train_mamba(train_data, config['mamba'])

    hirevae_model = None
    if args.model in ['all', 'hirevae']:
        logger.info("\n[4f/5] Training HireVAE (replaces HMM)...")
        hirevae_model = train_hirevae(train_data, config['hirevae'])

    dt_model = None
    if args.model in ['all', 'dt']:
        logger.info("\n[4g/5] Training Decision Transformer (offline RL)...")
        dt_model = train_decision_transformer(train_data, config['dt'])

    meta_model = None
    if args.model in ['all', 'meta']:
        logger.info("\n[4h/5] Training Attention Meta-Learner...")
        meta_model = train_attention_meta_learner(train_data, config['meta'])

    pretrain_model = None
    if args.model in ['all', 'pretrain']:
        logger.info("\n[4i/5] Self-Supervised Pre-training (MAE)...")
        pretrain_model = train_pretrain(train_data, config['pretrain'])

    # Step 5: Create ensemble
    if args.model == 'all':
        logger.info("\n[5/5] Creating Ensemble...")
        ensemble = create_ensemble(
            hmm_model, lstm_model, transformer_model, ppo_model,
            config['ensemble']
        )

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)

    # List saved models
    saved_models = list(MODEL_SAVE_PATH.rglob("*.joblib"))
    logger.info(f"\nSaved models ({len(saved_models)}):")
    for path in saved_models:
        size = path.stat().st_size / 1024
        logger.info(f"  {path.relative_to(MODEL_SAVE_PATH)}: {size:.1f} KB")

    # Evaluate on test set
    if args.model == 'all' and not args.dry_run:
        logger.info("\n" + "=" * 60)
        logger.info("TEST SET EVALUATION")
        logger.info("=" * 60)

        if hmm_model:
            evaluate_model(hmm_model, test_data, 'hmm')
        if lstm_model:
            evaluate_model(lstm_model, test_data, 'lstm')
        if transformer_model:
            evaluate_model(transformer_model, test_data, 'transformer')


def validate_setup():
    """Validate training setup without actually training."""

    logger.info("=" * 60)
    logger.info("DRY RUN - Validating Setup")
    logger.info("=" * 60)

    # Check directories
    logger.info("\nDirectories:")
    for name in ['hmm', 'lstm', 'transformer', 'ppo', 'mamba', 'regime', 'decision_transformer', 'meta_learner', 'pretrained', 'ensemble']:
        path = MODEL_SAVE_PATH / name
        exists = path.exists()
        logger.info(f"  {name}: {'✓' if exists else '✗'} {path}")

    # Check dependencies
    logger.info("\nDependencies:")
    for name, available in AVAILABLE_DEPS.items():
        logger.info(f"  {name}: {'✓' if available else '✗'}")

    # Check model imports
    logger.info("\nModel Imports:")

    try:
        from models.regime.hmm import HMMRegimeModel
        logger.info("  HMMRegimeModel: ✓")
    except Exception as e:
        logger.info(f"  HMMRegimeModel: ✗ ({e})")

    try:
        from models.temporal.lstm_attention import LSTMAttentionModel
        logger.info("  LSTMAttentionModel: ✓")
    except Exception as e:
        logger.info(f"  LSTMAttentionModel: ✗ ({e})")

    try:
        from models.temporal.transformer import TemporalTransformer
        logger.info("  TemporalTransformer: ✓")
    except Exception as e:
        logger.info(f"  TemporalTransformer: ✗ ({e})")

    try:
        from models.ensemble import EnsembleMetaLearner
        logger.info("  EnsembleMetaLearner: ✓")
    except Exception as e:
        logger.info(f"  EnsembleMetaLearner: ✗ ({e})")

    try:
        from models.temporal.mamba_financial import FinancialMamba
        logger.info("  FinancialMamba: ✓")
    except Exception as e:
        logger.info(f"  FinancialMamba: ✗ ({e})")

    try:
        from models.regime.hirevae import HireVAE
        logger.info("  HireVAE: ✓")
    except Exception as e:
        logger.info(f"  HireVAE: ✗ ({e})")

    try:
        from models.reinforcement.decision_transformer import DecisionTransformer
        logger.info("  DecisionTransformer: ✓")
    except Exception as e:
        logger.info(f"  DecisionTransformer: ✗ ({e})")

    try:
        from models.ensemble_attention import AttentionMetaLearner
        logger.info("  AttentionMetaLearner: ✓")
    except Exception as e:
        logger.info(f"  AttentionMetaLearner: ✗ ({e})")

    try:
        from models.pretraining.masked_autoencoder import MaskedAutoencoder
        logger.info("  MaskedAutoencoder: ✓")
    except Exception as e:
        logger.info(f"  MaskedAutoencoder: ✗ ({e})")

    # Generate small test data
    logger.info("\nTest Data Generation:")
    try:
        data = generate_synthetic_data(['XAUUSD'], 100)
        data['XAUUSD'] = add_features(data['XAUUSD'])
        logger.info(f"  Synthetic data: ✓ ({data['XAUUSD'].shape})")
    except Exception as e:
        logger.info(f"  Synthetic data: ✗ ({e})")

    logger.info("\n✓ Setup validation complete")


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train Sovereign V5 ML Models',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/train_models.py --all                     # Train all models
    python scripts/train_models.py --model hmm               # Train HMM only
    python scripts/train_models.py --model lstm --epochs 100 # Train LSTM with custom epochs
    python scripts/train_models.py --dry-run                 # Validate setup
    python scripts/train_models.py --symbols XAUUSD,BTCUSD   # Custom symbols
        """
    )

    parser.add_argument(
        '--model', type=str, default='all',
        choices=['all', 'hmm', 'hirevae', 'lstm', 'transformer', 'ppo', 'mamba', 'dt', 'meta', 'pretrain', 'ensemble'],
        help='Which model to train (default: all)'
    )
    parser.add_argument(
        '--symbols', type=str, default=None,
        help='Comma-separated symbols (e.g., XAUUSD,EURUSD)'
    )
    parser.add_argument(
        '--timeframe', type=str, default=None,
        help='Timeframe (e.g., H1, H4, D1)'
    )
    parser.add_argument(
        '--years', type=int, default=None,
        help='Years of historical data'
    )
    parser.add_argument(
        '--dry-run', action='store_true',
        help='Validate setup without training'
    )
    parser.add_argument(
        '--epochs', type=int, default=None,
        help='Override epochs for deep learning models'
    )

    args = parser.parse_args()

    # Override epochs if specified
    if args.epochs:
        TRAINING_CONFIG['lstm']['epochs'] = args.epochs
        TRAINING_CONFIG['transformer']['epochs'] = args.epochs
        TRAINING_CONFIG['mamba']['epochs'] = args.epochs
        TRAINING_CONFIG['hirevae']['epochs'] = args.epochs
        TRAINING_CONFIG['dt']['epochs'] = args.epochs
        TRAINING_CONFIG['meta']['epochs'] = args.epochs
        TRAINING_CONFIG['pretrain']['epochs'] = args.epochs

    if args.dry_run:
        validate_setup()
    else:
        run_training_pipeline(args)
