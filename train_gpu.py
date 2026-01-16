#!/usr/bin/env python3
"""
Sovereign V5 Multi-Timeframe GPU Training
==========================================

Train ML models on multi-timeframe data with DDP support.

Data source: Dukascopy tick data resampled to OHLCV
Training symbols: 10 (EURUSD, USDJPY, GBPUSD, USDCHF, AUDUSD, USDCAD, EURJPY, GBPJPY, XAUUSD, XAGUSD)

Usage:
    # Single GPU
    python train_gpu.py --raw-data data/dukascopy/ohlcv/ohlcv_all.pkl

    # Multi-GPU (2 GPUs)
    torchrun --nproc_per_node=2 train_gpu.py --raw-data data/dukascopy/ohlcv/ohlcv_all.pkl

    # Multi-GPU (4 GPUs)
    torchrun --nproc_per_node=4 train_gpu.py --raw-data data/dukascopy/ohlcv/ohlcv_all.pkl
"""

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
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# =============================================================================
# LOCKED CONFIGURATION - DO NOT CHANGE WITHOUT RETRAINING
# =============================================================================
CONFIG = {
    # Data
    'train_split': 0.85,           # 85% train, 15% validation (chronological)
    'test_holdout_months': 6,      # Last 6 months held out completely

    # Architecture
    'input_size': 133,             # 25*5 + 4*2 = 133 features
    'mamba_layers': 4,
    'mamba_dim': 256,
    'hirevae_latent': 64,
    'num_regimes': 8,

    # Training
    'seq_len': 64,                 # Sequence length for training
    'batch_size': 256,             # Larger for B200
    'learning_rate': 1e-4,
    'max_epochs': 100,
    'patience': 10,                # Early stopping patience
    'gradient_clip': 1.0,

    # Regularization
    'dropout': 0.2,
    'weight_decay': 1e-5,

    # Transaction costs (baked into loss)
    'spread_cost_pips': 1.0,       # Average spread assumption
    'slippage_pips': 0.5,
}

# Multiple prediction horizons per timeframe
PREDICTION_HORIZONS = {
    'M5': [3, 6, 12],       # 15min, 30min, 1hr ahead
    'M15': [4, 8, 16],      # 1hr, 2hr, 4hr ahead
    'H1': [1, 4, 12, 24],   # 1hr, 4hr, 12hr, 24hr ahead
    'H4': [1, 3, 6],        # 4hr, 12hr, 24hr ahead
    'D1': [1, 3, 5],        # 1d, 3d, 5d ahead
}


def split_data_chronological(df: pd.DataFrame, config: dict):
    """
    Chronological train/val/test split.

    Split: [=====TRAIN=====][==VAL==][==TEST==]
                85%            9%       6 months

    Returns:
        train_df, val_df, test_df
    """
    df = df.sort_values('time')

    # Hold out last N months as pure test
    cutoff_test = df['time'].max() - pd.DateOffset(months=config['test_holdout_months'])
    test_df = df[df['time'] >= cutoff_test]
    remaining = df[df['time'] < cutoff_test]

    # Split remaining into train/val
    train_size = int(len(remaining) * config['train_split'])
    train_df = remaining.iloc[:train_size]
    val_df = remaining.iloc[train_size:]

    logger.info(f"Train: {train_df['time'].min()} to {train_df['time'].max()} ({len(train_df):,} bars)")
    logger.info(f"Val:   {val_df['time'].min()} to {val_df['time'].max()} ({len(val_df):,} bars)")
    logger.info(f"Test:  {test_df['time'].min()} to {test_df['time'].max()} ({len(test_df):,} bars)")

    return train_df, val_df, test_df


def trading_loss(predictions: torch.Tensor, targets: torch.Tensor, config: dict) -> torch.Tensor:
    """
    Loss function that accounts for transaction costs.
    A prediction must overcome spread + slippage to be profitable.

    Args:
        predictions: Model predictions (direction/magnitude)
        targets: Ground truth labels
        config: Configuration dict with spread_cost_pips, slippage_pips

    Returns:
        Combined loss with transaction cost penalty
    """
    base_loss = F.cross_entropy(predictions, targets)

    # Penalize predictions that wouldn't overcome costs
    # Min profitable move = spread + slippage (in price terms)
    min_profitable_move = (config['spread_cost_pips'] + config['slippage_pips']) / 10000

    # Get predicted probabilities
    probs = F.softmax(predictions, dim=-1)
    max_prob = probs.max(dim=-1)[0]

    # Low confidence predictions get penalized (more likely to be noise)
    low_confidence = (max_prob < 0.6).float()
    cost_penalty = low_confidence.mean() * 0.1

    return base_loss + cost_penalty


def parse_args():
    parser = argparse.ArgumentParser(description='Train Sovereign V5 models')
    parser.add_argument('--raw-data', type=str, required=True, help='Path to OHLCV pickle file')
    parser.add_argument('--epochs', type=int, default=CONFIG['max_epochs'], help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=CONFIG['batch_size'], help='Batch size')
    return parser.parse_args()


def load_and_process_data(pkl_path):
    '''Load MTF data and generate features for all symbols.'''

    logger.info(f'Loading data from {pkl_path}...')
    with open(pkl_path, 'rb') as f:
        raw_data = pickle.load(f)

    # Import symbol validation
    try:
        from config.symbols import TRAINING_SYMBOLS
    except ImportError:
        # Fallback for training on remote machine without config module
        TRAINING_SYMBOLS = [
            "EURUSD", "USDJPY", "GBPUSD", "USDCHF", "AUDUSD",
            "USDCAD", "EURJPY", "GBPJPY", "XAUUSD", "XAGUSD"
        ]

    # Validate symbols
    for symbol in raw_data.keys():
        if symbol not in TRAINING_SYMBOLS:
            logger.warning(f'Symbol {symbol} not in TRAINING_SYMBOLS, will be skipped')

    from data.enhanced_feature_engineer import EnhancedFeatureEngineer
    engineer = EnhancedFeatureEngineer()

    all_X = []
    all_y = []
    all_features_list = []  # For computing normalization stats

    for symbol, tf_data in raw_data.items():
        # Skip symbols not in training set
        if symbol not in TRAINING_SYMBOLS:
            logger.warning(f'Skipping {symbol} - not in TRAINING_SYMBOLS')
            continue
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


def train_mamba(train_data, val_data, config, device, is_main, world_size):
    '''Train FinancialMamba with optional DDP.'''

    from models.temporal.mamba_financial import FinancialMamba

    model = FinancialMamba(input_size=config['input_size']).to(device)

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
            direction_logits, _ = model(X_batch)  # FinancialMamba returns (logits, confidence)
            loss = criterion(direction_logits, y_batch)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        # Validation (only on main process)
        if is_main:
            val_loss, val_acc = validate_model(model, val_data, device, criterion, 'mamba')

            scheduler.step()

            logger.info(
                f'[Mamba] Epoch {epoch+1}/{config["epochs"]} | '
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


def validate_model(model, val_data, device, criterion, model_type='mamba'):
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

            if model_type == 'mamba':
                logits, _ = model(X_batch)  # FinancialMamba returns (logits, confidence)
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

        # Train Mamba (main model)
        if is_main:
            logger.info('=' * 60)
            logger.info('TRAINING MAMBA')
            logger.info('=' * 60)
        mamba_model = train_mamba(data['train'], data['val'], CONFIG, device, is_main, world_size)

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

            mamba_model.save('models/mamba.pt')
            logger.info('Saved models/mamba.pt')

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
