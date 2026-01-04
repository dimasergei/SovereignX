"""
Model Safeguards - Safety mechanisms for continuous learning.

Provides:
- Performance monitoring with alerts
- Automatic rollback on performance drop
- Model versioning and backup
- Anomaly detection for experience filtering
"""

import logging
import shutil
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from collections import deque
import json
import numpy as np

logger = logging.getLogger(__name__)


class PerformanceTracker:
    """Tracks model performance metrics over time."""

    def __init__(self, window_size: int = 100):
        """
        Initialize performance tracker.

        Args:
            window_size: Number of trades to track
        """
        self.window_size = window_size
        self.trades: deque = deque(maxlen=window_size)
        self.baseline_win_rate: Optional[float] = None
        self.baseline_avg_pnl: Optional[float] = None

    def add_trade(self, pnl: float, model_version: int) -> None:
        """Record a trade outcome."""
        self.trades.append({
            'pnl': pnl,
            'win': pnl > 0,
            'version': model_version,
            'timestamp': datetime.now().isoformat()
        })

    def get_win_rate(self) -> float:
        """Calculate current win rate."""
        if not self.trades:
            return 0.0
        wins = sum(1 for t in self.trades if t['win'])
        return wins / len(self.trades)

    def get_avg_pnl(self) -> float:
        """Calculate average PnL."""
        if not self.trades:
            return 0.0
        return np.mean([t['pnl'] for t in self.trades])

    def set_baseline(self) -> None:
        """Set current performance as baseline."""
        self.baseline_win_rate = self.get_win_rate()
        self.baseline_avg_pnl = self.get_avg_pnl()
        logger.info(f"Baseline set: win_rate={self.baseline_win_rate:.2%}, "
                   f"avg_pnl={self.baseline_avg_pnl:.4f}")

    def get_performance_change(self) -> Dict[str, float]:
        """Get performance change from baseline."""
        current_win_rate = self.get_win_rate()
        current_avg_pnl = self.get_avg_pnl()

        return {
            'current_win_rate': current_win_rate,
            'baseline_win_rate': self.baseline_win_rate or 0.0,
            'win_rate_change': (current_win_rate - (self.baseline_win_rate or 0.0)),
            'current_avg_pnl': current_avg_pnl,
            'baseline_avg_pnl': self.baseline_avg_pnl or 0.0,
            'avg_pnl_change': (current_avg_pnl - (self.baseline_avg_pnl or 0.0)),
        }


class ModelSafeguards:
    """
    Safety mechanisms for continuous learning.

    Features:
    - Performance monitoring with alerts
    - Automatic rollback on underperformance
    - Model version backup (keeps last 3)
    - Anomaly detection for trade filtering
    """

    def __init__(
        self,
        models_path: str = "storage/models",
        backup_path: str = "storage/models/backups",
        max_backups: int = 3,
        win_rate_drop_threshold: float = 0.10,  # 10% drop triggers alert
        anomaly_std_threshold: float = 5.0,  # 5 std devs is anomaly
        min_trades_for_evaluation: int = 20
    ):
        """
        Initialize model safeguards.

        Args:
            models_path: Path to active models
            backup_path: Path for model backups
            max_backups: Number of backup versions to keep per model
            win_rate_drop_threshold: Win rate drop that triggers alert
            anomaly_std_threshold: Std devs beyond which trade is anomaly
            min_trades_for_evaluation: Min trades before evaluation
        """
        self.models_path = Path(models_path)
        self.backup_path = Path(backup_path)
        self.backup_path.mkdir(parents=True, exist_ok=True)
        self.max_backups = max_backups
        self.win_rate_threshold = win_rate_drop_threshold
        self.anomaly_threshold = anomaly_std_threshold
        self.min_trades = min_trades_for_evaluation

        # Performance trackers per model
        self.trackers: Dict[str, PerformanceTracker] = {}

        # Anomaly detection statistics
        self.pnl_history: deque = deque(maxlen=1000)
        self.pnl_mean: float = 0.0
        self.pnl_std: float = 1.0

        # Alert callbacks
        self.alert_callbacks: List[callable] = []

        # Model backup registry
        self.backup_registry: Dict[str, List[Dict]] = {}
        self._load_backup_registry()

    def get_tracker(self, model_name: str) -> PerformanceTracker:
        """Get or create performance tracker for model."""
        if model_name not in self.trackers:
            self.trackers[model_name] = PerformanceTracker()
        return self.trackers[model_name]

    def record_trade(
        self,
        pnl: float,
        model_name: str = "ensemble",
        model_version: int = 1
    ) -> None:
        """
        Record a trade outcome.

        Args:
            pnl: Trade profit/loss
            model_name: Model that generated the signal
            model_version: Current model version
        """
        # Update performance tracker
        tracker = self.get_tracker(model_name)
        tracker.add_trade(pnl, model_version)

        # Update anomaly detection stats
        self.pnl_history.append(pnl)
        if len(self.pnl_history) >= 10:
            self.pnl_mean = np.mean(list(self.pnl_history))
            self.pnl_std = np.std(list(self.pnl_history)) + 1e-8

        # Check for performance alerts
        self._check_performance_alerts(model_name)

    def is_anomaly(self, pnl: float) -> bool:
        """
        Check if a PnL value is an anomaly.

        Args:
            pnl: Trade profit/loss

        Returns:
            True if PnL is beyond threshold std devs
        """
        if len(self.pnl_history) < 10:
            return False

        z_score = abs(pnl - self.pnl_mean) / self.pnl_std
        is_anomaly = z_score > self.anomaly_threshold

        if is_anomaly:
            logger.info(f"Anomaly detected: PnL={pnl:.4f}, z_score={z_score:.2f}")

        return is_anomaly

    def should_trigger_retrain(self, model_name: str = "ensemble") -> bool:
        """
        Check if performance drop warrants retraining.

        Args:
            model_name: Model to check

        Returns:
            True if retraining should be triggered
        """
        tracker = self.get_tracker(model_name)

        if len(tracker.trades) < self.min_trades:
            return False

        if tracker.baseline_win_rate is None:
            return False

        perf = tracker.get_performance_change()

        # Trigger retrain if win rate dropped significantly
        return perf['win_rate_change'] < -self.win_rate_threshold

    def _check_performance_alerts(self, model_name: str) -> None:
        """Check and trigger performance alerts."""
        tracker = self.get_tracker(model_name)

        if len(tracker.trades) < self.min_trades:
            return

        if tracker.baseline_win_rate is None:
            tracker.set_baseline()
            return

        perf = tracker.get_performance_change()

        # Alert on significant win rate drop
        if perf['win_rate_change'] < -self.win_rate_threshold:
            self._trigger_alert(
                level="warning",
                model=model_name,
                message=f"Win rate dropped {abs(perf['win_rate_change']):.1%}",
                details=perf
            )

    def _trigger_alert(
        self,
        level: str,
        model: str,
        message: str,
        details: Dict
    ) -> None:
        """Trigger an alert."""
        alert = {
            'timestamp': datetime.now().isoformat(),
            'level': level,
            'model': model,
            'message': message,
            'details': details
        }

        logger.warning(f"ALERT [{level.upper()}]: {model} - {message}")

        # Call registered callbacks
        for callback in self.alert_callbacks:
            try:
                callback(alert)
            except Exception as e:
                logger.error(f"Alert callback failed: {e}")

    def register_alert_callback(self, callback: callable) -> None:
        """Register a callback for alerts."""
        self.alert_callbacks.append(callback)

    # =========================================================================
    # Model Backup and Rollback
    # =========================================================================

    def backup_models(self) -> Dict[str, str]:
        """
        Backup all current models.

        Returns:
            Dict of model_name -> backup_path
        """
        backups = {}
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        model_dirs = ['hmm', 'lstm', 'transformer', 'ppo', 'ensemble']

        for model_name in model_dirs:
            model_path = self.models_path / model_name
            if model_path.exists():
                backup = self._backup_model(model_name, timestamp)
                if backup:
                    backups[model_name] = backup

        logger.info(f"Backed up {len(backups)} models")
        return backups

    def _backup_model(self, model_name: str, timestamp: str) -> Optional[str]:
        """Backup a single model."""
        try:
            source = self.models_path / model_name
            if not source.exists():
                return None

            # Create backup directory
            backup_dir = self.backup_path / model_name / timestamp
            backup_dir.mkdir(parents=True, exist_ok=True)

            # Copy all files
            for file in source.iterdir():
                if file.is_file():
                    shutil.copy2(file, backup_dir / file.name)

            # Update registry
            if model_name not in self.backup_registry:
                self.backup_registry[model_name] = []

            self.backup_registry[model_name].append({
                'timestamp': timestamp,
                'path': str(backup_dir),
                'created_at': datetime.now().isoformat()
            })

            # Cleanup old backups
            self._cleanup_old_backups(model_name)

            # Save registry
            self._save_backup_registry()

            logger.debug(f"Backed up {model_name} to {backup_dir}")
            return str(backup_dir)

        except Exception as e:
            logger.error(f"Failed to backup {model_name}: {e}")
            return None

    def _cleanup_old_backups(self, model_name: str) -> None:
        """Remove old backups beyond max_backups limit."""
        if model_name not in self.backup_registry:
            return

        backups = self.backup_registry[model_name]

        while len(backups) > self.max_backups:
            oldest = backups.pop(0)
            try:
                backup_path = Path(oldest['path'])
                if backup_path.exists():
                    shutil.rmtree(backup_path)
                    logger.debug(f"Removed old backup: {backup_path}")
            except Exception as e:
                logger.warning(f"Failed to remove old backup: {e}")

    def rollback_model(self, model_name: str, version: int = -1) -> bool:
        """
        Rollback model to a previous version.

        Args:
            model_name: Model to rollback
            version: Backup version index (-1 for most recent)

        Returns:
            True if rollback successful
        """
        if model_name not in self.backup_registry:
            logger.error(f"No backups found for {model_name}")
            return False

        backups = self.backup_registry[model_name]
        if not backups:
            logger.error(f"Backup list empty for {model_name}")
            return False

        try:
            backup_info = backups[version]
            backup_path = Path(backup_info['path'])

            if not backup_path.exists():
                logger.error(f"Backup path does not exist: {backup_path}")
                return False

            # Restore to model directory
            target = self.models_path / model_name
            target.mkdir(parents=True, exist_ok=True)

            # Clear current model files
            for file in target.iterdir():
                if file.is_file():
                    file.unlink()

            # Copy backup files
            for file in backup_path.iterdir():
                if file.is_file():
                    shutil.copy2(file, target / file.name)

            logger.info(f"Rolled back {model_name} to {backup_info['timestamp']}")
            return True

        except Exception as e:
            logger.error(f"Rollback failed for {model_name}: {e}")
            return False

    def rollback_all(self) -> Dict[str, bool]:
        """Rollback all models to their most recent backups."""
        results = {}
        for model_name in self.backup_registry:
            results[model_name] = self.rollback_model(model_name)
        return results

    def validate_model(self, model_name: str) -> bool:
        """
        Validate a model before deployment.

        Basic validation - extend for specific model types.

        Args:
            model_name: Model to validate

        Returns:
            True if model is valid
        """
        model_path = self.models_path / model_name

        if not model_path.exists():
            logger.error(f"Model path does not exist: {model_path}")
            return False

        # Check for required files based on model type
        required_files = {
            'hmm': ['hmm_regime.joblib'],
            'lstm': ['lstm_attention.pt'],
            'transformer': ['temporal_transformer.pt'],
            'ppo': ['ppo_trader.zip'],
        }

        if model_name in required_files:
            for file in required_files[model_name]:
                if not (model_path / file).exists():
                    logger.warning(f"Missing required file: {file}")
                    return False

        # Additional validation could include:
        # - Loading model and making test prediction
        # - Checking model size/structure
        # - Running on validation dataset

        return True

    def _load_backup_registry(self) -> None:
        """Load backup registry from disk."""
        registry_path = self.backup_path / "backup_registry.json"

        if registry_path.exists():
            try:
                with open(registry_path, 'r') as f:
                    self.backup_registry = json.load(f)
                logger.debug(f"Loaded backup registry with {len(self.backup_registry)} models")
            except Exception as e:
                logger.error(f"Failed to load backup registry: {e}")
                self.backup_registry = {}

    def _save_backup_registry(self) -> None:
        """Save backup registry to disk."""
        registry_path = self.backup_path / "backup_registry.json"

        try:
            with open(registry_path, 'w') as f:
                json.dump(self.backup_registry, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save backup registry: {e}")

    def get_backup_info(self) -> Dict[str, List[Dict]]:
        """Get information about all backups."""
        return self.backup_registry.copy()

    def get_status(self) -> Dict[str, Any]:
        """Get safeguards status."""
        return {
            'models_path': str(self.models_path),
            'backup_path': str(self.backup_path),
            'max_backups': self.max_backups,
            'backup_count': {
                model: len(backups)
                for model, backups in self.backup_registry.items()
            },
            'trackers': {
                model: {
                    'trades': len(tracker.trades),
                    'win_rate': tracker.get_win_rate(),
                    'avg_pnl': tracker.get_avg_pnl(),
                }
                for model, tracker in self.trackers.items()
            },
            'anomaly_stats': {
                'pnl_mean': self.pnl_mean,
                'pnl_std': self.pnl_std,
                'history_size': len(self.pnl_history),
            }
        }
