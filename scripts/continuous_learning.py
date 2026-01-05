#!/usr/bin/env python3
"""
Continuous Learning Hook for Sovereign V5.

This script:
1. Collects new trade data daily from logs/trades/
2. Triggers retraining when 1000+ new samples accumulated
3. Saves new model checkpoints with timestamps
4. Keeps last 3 model versions for rollback

Usage:
    # Run daily via cron or scheduler
    python scripts/continuous_learning.py

    # Or run as daemon
    python scripts/continuous_learning.py --daemon --interval 3600
"""

import os
import sys
import json
import time
import shutil
import logging
import argparse
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
import pickle

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger('ContinuousLearning')

# Configuration
LOGS_DIR = PROJECT_ROOT / 'logs' / 'trades'
MODELS_DIR = PROJECT_ROOT / 'models'
CHECKPOINTS_DIR = PROJECT_ROOT / 'models' / 'checkpoints'
STATE_FILE = PROJECT_ROOT / 'storage' / 'continuous_learning_state.json'

# Training thresholds
MIN_NEW_SAMPLES = 1000  # Minimum samples to trigger retraining
MAX_CHECKPOINT_VERSIONS = 3  # Keep last N versions for rollback


@dataclass
class LearningState:
    """Persistent state for continuous learning."""
    last_collection_time: str = ""
    total_samples_collected: int = 0
    samples_since_last_train: int = 0
    last_training_time: str = ""
    training_count: int = 0
    current_model_version: str = ""
    available_checkpoints: List[str] = None

    def __post_init__(self):
        if self.available_checkpoints is None:
            self.available_checkpoints = []


class TradeDataCollector:
    """Collects and processes trade data from logs."""

    def __init__(self, logs_dir: Path):
        self.logs_dir = logs_dir
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def collect_new_trades(self, since: Optional[datetime] = None) -> pd.DataFrame:
        """
        Collect new trade data from log files.

        Args:
            since: Only collect trades after this time

        Returns:
            DataFrame with trade features and outcomes
        """
        all_trades = []

        # Look for trade log files
        log_patterns = ['*.json', '*.csv', '*.pkl']

        for pattern in log_patterns:
            for log_file in self.logs_dir.glob(pattern):
                try:
                    trades = self._read_log_file(log_file, since)
                    if trades:
                        all_trades.extend(trades)
                except Exception as e:
                    logger.warning(f"Failed to read {log_file}: {e}")

        if not all_trades:
            logger.info("No new trades found")
            return pd.DataFrame()

        df = pd.DataFrame(all_trades)
        logger.info(f"Collected {len(df)} trades from logs")

        return df

    def _read_log_file(
        self,
        file_path: Path,
        since: Optional[datetime]
    ) -> List[Dict]:
        """Read trades from a single log file."""
        trades = []

        if file_path.suffix == '.json':
            with open(file_path, 'r') as f:
                data = json.load(f)
                if isinstance(data, list):
                    trades = data
                elif isinstance(data, dict) and 'trades' in data:
                    trades = data['trades']

        elif file_path.suffix == '.csv':
            df = pd.read_csv(file_path)
            trades = df.to_dict('records')

        elif file_path.suffix == '.pkl':
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
                if isinstance(data, pd.DataFrame):
                    trades = data.to_dict('records')
                elif isinstance(data, list):
                    trades = data

        # Filter by time if specified
        if since and trades:
            filtered = []
            for trade in trades:
                trade_time = trade.get('timestamp') or trade.get('close_time') or trade.get('time')
                if trade_time:
                    try:
                        if isinstance(trade_time, str):
                            trade_dt = datetime.fromisoformat(trade_time.replace('Z', '+00:00'))
                        else:
                            trade_dt = trade_time
                        if trade_dt > since:
                            filtered.append(trade)
                    except:
                        filtered.append(trade)  # Include if can't parse time
                else:
                    filtered.append(trade)
            trades = filtered

        return trades


class FeatureExtractor:
    """Extracts ML features from trade data."""

    def __init__(self, feature_dim: int = 52):
        self.feature_dim = feature_dim

    def extract_features(self, trades_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract features and labels from trade data.

        Args:
            trades_df: DataFrame with trade records

        Returns:
            Tuple of (features, labels)
        """
        if trades_df.empty:
            return np.array([]), np.array([])

        features = []
        labels = []

        for _, trade in trades_df.iterrows():
            # Extract feature vector
            feat = self._extract_trade_features(trade)
            if feat is not None:
                features.append(feat)

                # Extract label (outcome)
                label = self._extract_label(trade)
                labels.append(label)

        if not features:
            return np.array([]), np.array([])

        X = np.array(features, dtype=np.float32)
        y = np.array(labels, dtype=np.float32)

        # Ensure correct feature dimension
        if X.shape[1] != self.feature_dim:
            # Pad or truncate
            if X.shape[1] < self.feature_dim:
                pad = np.zeros((X.shape[0], self.feature_dim - X.shape[1]))
                X = np.concatenate([X, pad], axis=1)
            else:
                X = X[:, :self.feature_dim]

        return X, y

    def _extract_trade_features(self, trade: pd.Series) -> Optional[np.ndarray]:
        """Extract feature vector from single trade."""
        try:
            features = []

            # Market features at entry
            if 'entry_features' in trade and trade['entry_features']:
                entry_feat = trade['entry_features']
                if isinstance(entry_feat, dict):
                    features.extend(list(entry_feat.values())[:self.feature_dim])
                elif isinstance(entry_feat, (list, np.ndarray)):
                    features.extend(list(entry_feat)[:self.feature_dim])

            # Basic trade info
            if 'confidence' in trade:
                features.append(float(trade['confidence']))
            if 'model_agreement' in trade:
                features.append(float(trade['model_agreement']))
            if 'direction' in trade:
                features.append(float(trade['direction']))
            if 'regime' in trade:
                regime_map = {'bull_volatile': 0, 'bull_quiet': 1, 'bear_volatile': 2, 'bear_quiet': 3}
                features.append(regime_map.get(trade['regime'], 0))

            # Price action
            if 'entry_price' in trade and 'exit_price' in trade:
                entry = float(trade['entry_price'])
                exit_price = float(trade['exit_price'])
                ret = (exit_price - entry) / entry if entry > 0 else 0
                features.append(ret)

            # ATR and volatility
            if 'atr' in trade:
                features.append(float(trade['atr']))
            if 'spread' in trade:
                features.append(float(trade['spread']))

            if not features:
                return None

            # Pad to feature_dim if needed
            while len(features) < self.feature_dim:
                features.append(0.0)

            return np.array(features[:self.feature_dim], dtype=np.float32)

        except Exception as e:
            logger.debug(f"Failed to extract features: {e}")
            return None

    def _extract_label(self, trade: pd.Series) -> float:
        """Extract label (outcome) from trade."""
        # Check for explicit pnl
        if 'pnl' in trade:
            return float(trade['pnl'])

        if 'profit' in trade:
            return float(trade['profit'])

        # Calculate from prices
        if 'entry_price' in trade and 'exit_price' in trade:
            entry = float(trade['entry_price'])
            exit_price = float(trade['exit_price'])
            direction = trade.get('direction', 1)
            if direction < 0:  # Short
                return entry - exit_price
            else:
                return exit_price - entry

        return 0.0


class ModelCheckpointManager:
    """Manages model checkpoints for versioning and rollback."""

    def __init__(self, models_dir: Path, checkpoints_dir: Path, max_versions: int = 3):
        self.models_dir = models_dir
        self.checkpoints_dir = checkpoints_dir
        self.max_versions = max_versions

        # Ensure directories exist
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    def create_checkpoint(self) -> str:
        """
        Create a checkpoint of current models.

        Returns:
            Checkpoint version string (timestamp)
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        checkpoint_dir = self.checkpoints_dir / timestamp
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Copy all model files
        model_files = list(self.models_dir.glob('*.pt')) + \
                      list(self.models_dir.glob('*.npz')) + \
                      list(self.models_dir.glob('*.pkl'))

        copied = 0
        for model_file in model_files:
            if model_file.is_file():
                dest = checkpoint_dir / model_file.name
                shutil.copy2(model_file, dest)
                copied += 1

        logger.info(f"Created checkpoint {timestamp} with {copied} files")

        # Clean up old checkpoints
        self._cleanup_old_checkpoints()

        return timestamp

    def restore_checkpoint(self, version: str) -> bool:
        """
        Restore models from a checkpoint.

        Args:
            version: Checkpoint version to restore

        Returns:
            True if successful
        """
        checkpoint_dir = self.checkpoints_dir / version

        if not checkpoint_dir.exists():
            logger.error(f"Checkpoint {version} not found")
            return False

        # Copy files back to models directory
        restored = 0
        for model_file in checkpoint_dir.glob('*'):
            if model_file.is_file():
                dest = self.models_dir / model_file.name
                shutil.copy2(model_file, dest)
                restored += 1

        logger.info(f"Restored {restored} files from checkpoint {version}")
        return True

    def list_checkpoints(self) -> List[str]:
        """List available checkpoint versions."""
        checkpoints = []
        for d in self.checkpoints_dir.iterdir():
            if d.is_dir():
                checkpoints.append(d.name)
        return sorted(checkpoints, reverse=True)  # Newest first

    def _cleanup_old_checkpoints(self):
        """Remove checkpoints beyond max_versions."""
        checkpoints = self.list_checkpoints()

        while len(checkpoints) > self.max_versions:
            oldest = checkpoints.pop()
            old_dir = self.checkpoints_dir / oldest
            shutil.rmtree(old_dir)
            logger.info(f"Removed old checkpoint: {oldest}")


class ModelRetrainer:
    """Handles model retraining with new data."""

    def __init__(self, models_dir: Path):
        self.models_dir = models_dir

    def retrain_models(
        self,
        X_new: np.ndarray,
        y_new: np.ndarray,
        X_existing: Optional[np.ndarray] = None,
        y_existing: Optional[np.ndarray] = None
    ) -> Dict[str, bool]:
        """
        Retrain models with new data.

        Args:
            X_new: New feature data
            y_new: New label data
            X_existing: Existing training data (for combined training)
            y_existing: Existing labels

        Returns:
            Dict of model_name -> success status
        """
        results = {}

        # Combine with existing data if provided
        if X_existing is not None and y_existing is not None:
            X = np.concatenate([X_existing, X_new], axis=0)
            y = np.concatenate([y_existing, y_new], axis=0)
        else:
            X = X_new
            y = y_new

        logger.info(f"Retraining with {len(X)} total samples")

        # Try to import training functions
        try:
            from train_gpu import (
                train_mamba, train_decision_transformer,
                train_meta_learner, normalize_data, create_sequences
            )

            # Normalize
            X_norm = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
            mean = X.mean(axis=0)
            std = X.std(axis=0)

            # Create direction labels from returns
            threshold = 0.001
            direction_labels = np.ones(len(y), dtype=np.int64)
            direction_labels[y < -threshold] = 0
            direction_labels[y > threshold] = 2

            # Retrain Mamba (most important)
            try:
                train_mamba(X_norm, y, epochs=20)  # Fewer epochs for incremental
                results['mamba'] = True
            except Exception as e:
                logger.error(f"Mamba retraining failed: {e}")
                results['mamba'] = False

            # Retrain Decision Transformer
            try:
                train_decision_transformer(X_norm, y, epochs=20)
                results['dt'] = True
            except Exception as e:
                logger.error(f"DT retraining failed: {e}")
                results['dt'] = False

            # Retrain Meta-Learner
            try:
                train_meta_learner(X_norm, y, mean, std, epochs=20)
                results['meta'] = True
            except Exception as e:
                logger.error(f"Meta-learner retraining failed: {e}")
                results['meta'] = False

        except ImportError as e:
            logger.warning(f"Could not import training functions: {e}")
            logger.info("Attempting lightweight retraining...")
            results = self._lightweight_retrain(X, y)

        return results

    def _lightweight_retrain(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Dict[str, bool]:
        """Lightweight retraining without full train_gpu.py."""
        results = {}

        try:
            import torch
            import torch.nn as nn

            # Just update the meta-learner with new data statistics
            # This is a minimal update that doesn't require GPU training

            norm_path = self.models_dir / 'meta_norm.npz'
            if norm_path.exists():
                # Update normalization stats with new data
                old_norm = np.load(norm_path)
                old_mean = old_norm['mean']
                old_std = old_norm['std']

                # Weighted average of old and new stats
                new_mean = 0.9 * old_mean + 0.1 * X.mean(axis=0)
                new_std = 0.9 * old_std + 0.1 * X.std(axis=0)

                np.savez(norm_path, mean=new_mean, std=new_std)
                results['meta_norm'] = True
                logger.info("Updated meta-learner normalization")

            # Update hirevae normalization
            hirevae_norm_path = self.models_dir / 'hirevae_norm.npz'
            if hirevae_norm_path.exists():
                old_norm = np.load(hirevae_norm_path)
                old_mean = old_norm['mean']
                old_std = old_norm['std']

                new_mean = 0.9 * old_mean + 0.1 * X.mean(axis=0)
                new_std = 0.9 * old_std + 0.1 * X.std(axis=0)

                np.savez(hirevae_norm_path, mean=new_mean, std=new_std)
                results['hirevae_norm'] = True
                logger.info("Updated hirevae normalization")

        except Exception as e:
            logger.error(f"Lightweight retraining failed: {e}")

        return results


class ContinuousLearningPipeline:
    """Main pipeline for continuous learning."""

    def __init__(self):
        self.collector = TradeDataCollector(LOGS_DIR)
        self.extractor = FeatureExtractor(feature_dim=52)
        self.checkpoint_mgr = ModelCheckpointManager(
            MODELS_DIR, CHECKPOINTS_DIR, MAX_CHECKPOINT_VERSIONS
        )
        self.retrainer = ModelRetrainer(MODELS_DIR)

        # Load or initialize state
        self.state = self._load_state()

        # Accumulated data
        self.accumulated_data_path = PROJECT_ROOT / 'storage' / 'accumulated_trade_data.pkl'

    def run(self) -> Dict:
        """
        Run the continuous learning pipeline.

        Returns:
            Dict with pipeline results
        """
        logger.info("=" * 60)
        logger.info("CONTINUOUS LEARNING PIPELINE")
        logger.info("=" * 60)

        results = {
            'timestamp': datetime.now().isoformat(),
            'trades_collected': 0,
            'new_samples': 0,
            'retrained': False,
            'checkpoint_created': None,
            'errors': []
        }

        try:
            # 1. Collect new trades
            since = None
            if self.state.last_collection_time:
                since = datetime.fromisoformat(self.state.last_collection_time)

            trades_df = self.collector.collect_new_trades(since)
            results['trades_collected'] = len(trades_df)

            if trades_df.empty:
                logger.info("No new trades to process")
                return results

            # 2. Extract features
            X_new, y_new = self.extractor.extract_features(trades_df)
            results['new_samples'] = len(X_new)

            if len(X_new) == 0:
                logger.info("No valid features extracted")
                return results

            # 3. Accumulate data
            X_acc, y_acc = self._accumulate_data(X_new, y_new)

            # Update state
            self.state.last_collection_time = datetime.now().isoformat()
            self.state.total_samples_collected += len(X_new)
            self.state.samples_since_last_train += len(X_new)

            logger.info(f"Accumulated samples: {len(X_acc)}")
            logger.info(f"Samples since last train: {self.state.samples_since_last_train}")

            # 4. Check if retraining needed
            if self.state.samples_since_last_train >= MIN_NEW_SAMPLES:
                logger.info(f"Triggering retraining ({self.state.samples_since_last_train} >= {MIN_NEW_SAMPLES})")

                # Create checkpoint before retraining
                checkpoint = self.checkpoint_mgr.create_checkpoint()
                results['checkpoint_created'] = checkpoint

                # Update checkpoint list in state
                self.state.available_checkpoints = self.checkpoint_mgr.list_checkpoints()

                # Retrain models
                train_results = self.retrainer.retrain_models(X_acc, y_acc)
                results['retrained'] = any(train_results.values())
                results['train_results'] = train_results

                if results['retrained']:
                    self.state.samples_since_last_train = 0
                    self.state.last_training_time = datetime.now().isoformat()
                    self.state.training_count += 1
                    self.state.current_model_version = checkpoint
                    logger.info(f"Retraining completed successfully")
                else:
                    logger.warning("Retraining failed, models unchanged")

            # Save state
            self._save_state()

        except Exception as e:
            logger.error(f"Pipeline error: {e}")
            results['errors'].append(str(e))

        logger.info(f"Pipeline completed: {results}")
        return results

    def _accumulate_data(
        self,
        X_new: np.ndarray,
        y_new: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Accumulate new data with existing accumulated data."""
        try:
            if self.accumulated_data_path.exists():
                with open(self.accumulated_data_path, 'rb') as f:
                    existing = pickle.load(f)
                X_existing = existing['X']
                y_existing = existing['y']

                X_combined = np.concatenate([X_existing, X_new], axis=0)
                y_combined = np.concatenate([y_existing, y_new], axis=0)

                # Keep last 50000 samples to avoid unbounded growth
                if len(X_combined) > 50000:
                    X_combined = X_combined[-50000:]
                    y_combined = y_combined[-50000:]
            else:
                X_combined = X_new
                y_combined = y_new

            # Save accumulated data
            self.accumulated_data_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.accumulated_data_path, 'wb') as f:
                pickle.dump({'X': X_combined, 'y': y_combined}, f)

            return X_combined, y_combined

        except Exception as e:
            logger.error(f"Failed to accumulate data: {e}")
            return X_new, y_new

    def _load_state(self) -> LearningState:
        """Load state from file."""
        try:
            if STATE_FILE.exists():
                with open(STATE_FILE, 'r') as f:
                    data = json.load(f)
                return LearningState(**data)
        except Exception as e:
            logger.warning(f"Could not load state: {e}")
        return LearningState()

    def _save_state(self):
        """Save state to file."""
        try:
            STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(STATE_FILE, 'w') as f:
                json.dump(asdict(self.state), f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save state: {e}")

    def rollback(self, version: Optional[str] = None) -> bool:
        """
        Rollback to a previous model version.

        Args:
            version: Specific version to rollback to (default: latest checkpoint)

        Returns:
            True if successful
        """
        checkpoints = self.checkpoint_mgr.list_checkpoints()

        if not checkpoints:
            logger.error("No checkpoints available for rollback")
            return False

        if version is None:
            # Use second-to-last checkpoint (skip current)
            if len(checkpoints) < 2:
                logger.error("Not enough checkpoints for rollback")
                return False
            version = checkpoints[1]

        if self.checkpoint_mgr.restore_checkpoint(version):
            self.state.current_model_version = version
            self._save_state()
            logger.info(f"Rolled back to version {version}")
            return True

        return False

    def get_status(self) -> Dict:
        """Get current pipeline status."""
        return {
            'state': asdict(self.state),
            'available_checkpoints': self.checkpoint_mgr.list_checkpoints(),
            'models_dir': str(MODELS_DIR),
            'logs_dir': str(LOGS_DIR),
            'accumulated_samples': self._get_accumulated_sample_count(),
        }

    def _get_accumulated_sample_count(self) -> int:
        """Get count of accumulated training samples."""
        try:
            if self.accumulated_data_path.exists():
                with open(self.accumulated_data_path, 'rb') as f:
                    data = pickle.load(f)
                return len(data.get('X', []))
        except:
            pass
        return 0


def run_daemon(interval_seconds: int = 3600):
    """Run continuous learning as a daemon."""
    logger.info(f"Starting continuous learning daemon (interval: {interval_seconds}s)")

    pipeline = ContinuousLearningPipeline()

    while True:
        try:
            results = pipeline.run()
            logger.info(f"Daemon cycle completed: {results['new_samples']} new samples")
        except Exception as e:
            logger.error(f"Daemon cycle error: {e}")

        # Wait for next cycle
        time.sleep(interval_seconds)


def main():
    parser = argparse.ArgumentParser(description='Continuous Learning for Sovereign V5')
    parser.add_argument('--daemon', action='store_true', help='Run as daemon')
    parser.add_argument('--interval', type=int, default=3600, help='Daemon interval in seconds')
    parser.add_argument('--status', action='store_true', help='Show current status')
    parser.add_argument('--rollback', type=str, nargs='?', const='', help='Rollback to version (empty for latest)')
    parser.add_argument('--list-checkpoints', action='store_true', help='List available checkpoints')

    args = parser.parse_args()

    pipeline = ContinuousLearningPipeline()

    if args.status:
        status = pipeline.get_status()
        print(json.dumps(status, indent=2))

    elif args.list_checkpoints:
        checkpoints = pipeline.checkpoint_mgr.list_checkpoints()
        print("Available checkpoints:")
        for cp in checkpoints:
            print(f"  - {cp}")

    elif args.rollback is not None:
        version = args.rollback if args.rollback else None
        if pipeline.rollback(version):
            print(f"Rollback successful")
        else:
            print("Rollback failed")
            sys.exit(1)

    elif args.daemon:
        run_daemon(args.interval)

    else:
        # Single run
        results = pipeline.run()
        print(json.dumps(results, indent=2, default=str))


if __name__ == '__main__':
    main()
