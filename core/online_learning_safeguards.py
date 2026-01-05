"""
Online Learning Safeguards for Sovereign V5.

Protects against overfitting and performance degradation during online learning:
1. Validation gate - pauses learning if performance drops
2. Weight drift monitor - detects excessive model changes
3. Regime-aware updates - only update during stable regimes
4. Minimum sample requirements - ensures sufficient baseline

Usage:
    from core.online_learning_safeguards import OnlineLearningGuard

    guard = OnlineLearningGuard(notifier=telegram_notifier)

    if guard.should_update(regime_confidence=0.8, recent_accuracy=0.55):
        # Perform online update
        model.update_online(features, reward)
        guard.record_update(weight_change_norm=0.001)
"""

import logging
import json
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field, asdict
from collections import deque
import numpy as np

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
STATE_FILE = PROJECT_ROOT / 'storage' / 'online_learning_state.json'


@dataclass
class OnlineLearningState:
    """Persistent state for online learning safeguards."""
    total_updates: int = 0
    trades_recorded: int = 0
    last_update_time: str = ""
    learning_paused: bool = False
    pause_reason: str = ""
    pause_until: str = ""

    # Rolling accuracy tracking
    recent_predictions: List[Dict] = field(default_factory=list)
    accuracy_before_updates: float = 0.5
    accuracy_after_updates: float = 0.5

    # Weight drift tracking
    daily_weight_drift: float = 0.0
    total_weight_drift: float = 0.0
    last_drift_reset: str = ""

    # Validation metrics
    validation_accuracy: float = 0.5
    last_validation_time: str = ""
    validation_triggered: bool = False

    # Rollback info
    rollback_count: int = 0
    last_rollback_time: str = ""


class OnlineLearningGuard:
    """
    Safeguards for online learning to prevent overfitting.

    Features:
    - Validation gate: pauses learning if accuracy drops
    - Weight drift monitor: triggers validation on excessive drift
    - Regime-aware: only updates during stable regimes
    - Minimum samples: requires baseline before learning
    """

    # Configuration defaults
    DEFAULT_CONFIG = {
        'enabled': False,
        'learning_rate': 1e-5,
        'min_trades': 50,
        'outlier_std': 5.0,
        'accuracy_drop_threshold': 0.05,
        'pause_duration_hours': 24,
        'weight_drift_threshold': 0.1,
        'regime_confidence_threshold': 0.7,
        'rolling_window': 20,
        'validation_interval_hours': 24,
    }

    def __init__(
        self,
        config: Optional[Dict] = None,
        notifier: Optional[Any] = None,
        state_file: Path = STATE_FILE
    ):
        """
        Initialize online learning guard.

        Args:
            config: Configuration overrides
            notifier: Telegram notifier for alerts
            state_file: Path to persist state
        """
        self.config = {**self.DEFAULT_CONFIG, **(config or {})}
        self.notifier = notifier
        self.state_file = state_file

        # Load or initialize state
        self.state = self._load_state()

        # In-memory buffers
        self._pnl_buffer: deque = deque(maxlen=100)
        self._prediction_buffer: deque = deque(maxlen=self.config['rolling_window'])
        self._weight_changes: List[float] = []

        logger.info(f"OnlineLearningGuard initialized (enabled={self.config['enabled']})")

    def is_enabled(self) -> bool:
        """Check if online learning is enabled."""
        return self.config['enabled'] and not self.state.learning_paused

    def should_update(
        self,
        regime_confidence: float = 1.0,
        recent_accuracy: Optional[float] = None
    ) -> Tuple[bool, str]:
        """
        Check if online update should proceed.

        Args:
            regime_confidence: Current regime detection confidence (0-1)
            recent_accuracy: Recent prediction accuracy (0-1)

        Returns:
            Tuple of (should_update, reason)
        """
        # Check if learning is enabled
        if not self.config['enabled']:
            return False, "Online learning disabled"

        # Check if paused
        if self.state.learning_paused:
            pause_until = datetime.fromisoformat(self.state.pause_until) if self.state.pause_until else None
            if pause_until and datetime.now() > pause_until:
                self._resume_learning()
            else:
                return False, f"Learning paused: {self.state.pause_reason}"

        # Check minimum trades
        if self.state.trades_recorded < self.config['min_trades']:
            return False, f"Insufficient trades: {self.state.trades_recorded}/{self.config['min_trades']}"

        # Check regime stability
        if regime_confidence < self.config['regime_confidence_threshold']:
            return False, f"Unstable regime (conf={regime_confidence:.2f})"

        # Check accuracy degradation
        if recent_accuracy is not None:
            self.state.accuracy_after_updates = recent_accuracy
            accuracy_drop = self.state.accuracy_before_updates - recent_accuracy

            if accuracy_drop > self.config['accuracy_drop_threshold']:
                self._pause_learning(f"Accuracy dropped {accuracy_drop:.1%}")
                return False, f"Accuracy degradation detected"

        return True, "OK"

    def filter_outlier(self, pnl: float) -> bool:
        """
        Check if PnL is an outlier that should be skipped.

        Args:
            pnl: Trade PnL

        Returns:
            True if outlier (should skip), False otherwise
        """
        self._pnl_buffer.append(pnl)

        if len(self._pnl_buffer) < 10:
            return False  # Not enough data

        pnl_std = np.std(self._pnl_buffer)
        threshold = self.config['outlier_std'] * pnl_std

        is_outlier = abs(pnl) > threshold

        if is_outlier:
            logger.debug(f"Outlier detected: PnL={pnl:.2f}, threshold={threshold:.2f}")

        return is_outlier

    def calculate_reward(self, pnl: float) -> float:
        """
        Calculate log-scaled reward to prevent outlier dominance.

        reward = sign(pnl) * log(1 + abs(pnl))

        Args:
            pnl: Trade PnL

        Returns:
            Log-scaled reward
        """
        return np.sign(pnl) * np.log1p(abs(pnl))

    def record_prediction(
        self,
        predicted_direction: int,
        actual_outcome: int,
        confidence: float
    ):
        """
        Record a prediction for accuracy tracking.

        Args:
            predicted_direction: -1, 0, or 1
            actual_outcome: -1, 0, or 1
            confidence: Prediction confidence
        """
        is_correct = (predicted_direction == actual_outcome) or \
                     (predicted_direction != 0 and np.sign(predicted_direction) == np.sign(actual_outcome))

        self._prediction_buffer.append({
            'predicted': predicted_direction,
            'actual': actual_outcome,
            'confidence': confidence,
            'correct': is_correct,
            'timestamp': datetime.now().isoformat()
        })

        # Update rolling accuracy
        if len(self._prediction_buffer) >= 10:
            accuracy = sum(1 for p in self._prediction_buffer if p['correct']) / len(self._prediction_buffer)

            # Update baseline if we haven't started learning yet
            if self.state.total_updates == 0:
                self.state.accuracy_before_updates = accuracy

            self.state.accuracy_after_updates = accuracy

    def record_trade(self, pnl: float):
        """Record a trade for tracking purposes."""
        self.state.trades_recorded += 1
        self._pnl_buffer.append(pnl)
        self._save_state()

    def record_update(self, weight_change_norm: float):
        """
        Record a model update for drift monitoring.

        Args:
            weight_change_norm: L2 norm of weight changes
        """
        self.state.total_updates += 1
        self.state.last_update_time = datetime.now().isoformat()
        self.state.daily_weight_drift += weight_change_norm
        self.state.total_weight_drift += weight_change_norm

        self._weight_changes.append(weight_change_norm)

        # Check if drift exceeds threshold
        if self.state.daily_weight_drift > self.config['weight_drift_threshold']:
            self._trigger_validation("Daily weight drift exceeded threshold")

        self._save_state()

    def check_daily_reset(self):
        """Reset daily metrics if needed."""
        last_reset = self.state.last_drift_reset
        if not last_reset or datetime.fromisoformat(last_reset).date() < datetime.now().date():
            self.state.daily_weight_drift = 0.0
            self.state.last_drift_reset = datetime.now().isoformat()
            self._save_state()

    def validate_performance(
        self,
        holdout_accuracy: float,
        baseline_accuracy: float = 0.5
    ) -> bool:
        """
        Validate model performance against holdout data.

        Args:
            holdout_accuracy: Accuracy on holdout validation set
            baseline_accuracy: Baseline accuracy to compare against

        Returns:
            True if performance is acceptable
        """
        self.state.validation_accuracy = holdout_accuracy
        self.state.last_validation_time = datetime.now().isoformat()
        self.state.validation_triggered = False

        # Check if accuracy dropped significantly
        if holdout_accuracy < baseline_accuracy - self.config['accuracy_drop_threshold']:
            logger.warning(f"Validation failed: {holdout_accuracy:.1%} < {baseline_accuracy:.1%}")
            self._notify(
                f"Validation Failed\n"
                f"Holdout: {holdout_accuracy:.1%}\n"
                f"Baseline: {baseline_accuracy:.1%}\n"
                f"Consider rollback!",
                level="warning"
            )
            return False

        logger.info(f"Validation passed: {holdout_accuracy:.1%}")
        self._save_state()
        return True

    def should_validate(self) -> bool:
        """Check if validation is due."""
        if self.state.validation_triggered:
            return True

        if not self.state.last_validation_time:
            return self.state.trades_recorded >= self.config['min_trades']

        last_validation = datetime.fromisoformat(self.state.last_validation_time)
        hours_since = (datetime.now() - last_validation).total_seconds() / 3600

        return hours_since >= self.config['validation_interval_hours']

    def record_rollback(self):
        """Record that a model rollback was performed."""
        self.state.rollback_count += 1
        self.state.last_rollback_time = datetime.now().isoformat()
        self.state.total_weight_drift = 0.0
        self.state.daily_weight_drift = 0.0
        self._weight_changes.clear()
        self._save_state()

        self._notify("Model rollback performed", level="warning")

    def get_status(self) -> Dict[str, Any]:
        """Get current status of online learning."""
        return {
            'enabled': self.config['enabled'],
            'learning_active': self.is_enabled(),
            'paused': self.state.learning_paused,
            'pause_reason': self.state.pause_reason,
            'trades_recorded': self.state.trades_recorded,
            'total_updates': self.state.total_updates,
            'accuracy_before': self.state.accuracy_before_updates,
            'accuracy_after': self.state.accuracy_after_updates,
            'daily_drift': self.state.daily_weight_drift,
            'total_drift': self.state.total_weight_drift,
            'validation_triggered': self.state.validation_triggered,
            'rollback_count': self.state.rollback_count,
        }

    # ==================== PRIVATE METHODS ====================

    def _pause_learning(self, reason: str):
        """Pause online learning."""
        self.state.learning_paused = True
        self.state.pause_reason = reason
        pause_until = datetime.now() + timedelta(hours=self.config['pause_duration_hours'])
        self.state.pause_until = pause_until.isoformat()

        self._save_state()

        logger.warning(f"Online learning PAUSED: {reason}")
        self._notify(
            f"Online Learning Paused\n"
            f"Reason: {reason}\n"
            f"Until: {pause_until.strftime('%Y-%m-%d %H:%M')}",
            level="warning"
        )

    def _resume_learning(self):
        """Resume online learning."""
        self.state.learning_paused = False
        self.state.pause_reason = ""
        self.state.pause_until = ""

        # Reset accuracy baseline
        if len(self._prediction_buffer) >= 10:
            self.state.accuracy_before_updates = sum(
                1 for p in self._prediction_buffer if p['correct']
            ) / len(self._prediction_buffer)

        self._save_state()

        logger.info("Online learning RESUMED")
        self._notify("Online Learning Resumed", level="info")

    def _trigger_validation(self, reason: str):
        """Trigger validation against holdout data."""
        self.state.validation_triggered = True
        self._save_state()

        logger.warning(f"Validation triggered: {reason}")
        self._notify(
            f"Validation Triggered\n"
            f"Reason: {reason}\n"
            f"Please run validation check",
            level="warning"
        )

    def _notify(self, message: str, level: str = "info"):
        """Send notification if notifier available."""
        if self.notifier:
            try:
                self.notifier.send_message(f"[Online Learning] {message}")
            except Exception as e:
                logger.debug(f"Notification failed: {e}")

    def _load_state(self) -> OnlineLearningState:
        """Load state from file."""
        try:
            if self.state_file.exists():
                with open(self.state_file, 'r') as f:
                    data = json.load(f)
                return OnlineLearningState(**data)
        except Exception as e:
            logger.warning(f"Could not load online learning state: {e}")
        return OnlineLearningState()

    def _save_state(self):
        """Save state to file."""
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.state_file, 'w') as f:
                json.dump(asdict(self.state), f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save online learning state: {e}")


class MambaContextBuffer:
    """
    Context buffer for Mamba-style models.

    Since we can't update Mamba weights directly, we maintain a rolling
    buffer of recent (features, outcome) pairs that are prepended to
    the input sequence during inference. This allows the model to
    "see" recent market behavior without weight changes.
    """

    def __init__(self, buffer_size: int = 50):
        """
        Initialize context buffer.

        Args:
            buffer_size: Number of recent samples to maintain per symbol
        """
        self.buffer_size = buffer_size
        self._buffers: Dict[str, deque] = {}

    def add(
        self,
        symbol: str,
        features: np.ndarray,
        outcome: float,
        action: int
    ):
        """
        Add a sample to the context buffer.

        Args:
            symbol: Trading symbol
            features: Feature vector at entry
            outcome: Trade outcome (PnL)
            action: Action taken (1=buy, -1=sell, 0=hold)
        """
        if symbol not in self._buffers:
            self._buffers[symbol] = deque(maxlen=self.buffer_size)

        self._buffers[symbol].append({
            'features': features,
            'outcome': outcome,
            'action': action,
            'timestamp': datetime.now().isoformat()
        })

    def get_context(self, symbol: str) -> Optional[np.ndarray]:
        """
        Get context features for a symbol.

        Returns stacked features from recent trades, suitable for
        prepending to input sequence.

        Args:
            symbol: Trading symbol

        Returns:
            Context features array or None if empty
        """
        if symbol not in self._buffers or not self._buffers[symbol]:
            return None

        features = [s['features'] for s in self._buffers[symbol]]
        return np.stack(features, axis=0)

    def get_buffer_size(self, symbol: str) -> int:
        """Get number of samples in buffer for symbol."""
        return len(self._buffers.get(symbol, []))

    def clear(self, symbol: Optional[str] = None):
        """Clear buffer(s)."""
        if symbol:
            self._buffers.pop(symbol, None)
        else:
            self._buffers.clear()


class OnlineUpdateTracker:
    """
    Tracks online updates for analysis and debugging.
    """

    def __init__(self, max_history: int = 1000):
        self.history: deque = deque(maxlen=max_history)

    def record(
        self,
        model_name: str,
        update_type: str,
        weight_change: float,
        reward: float,
        regime: str,
        success: bool
    ):
        """Record an online update."""
        self.history.append({
            'model': model_name,
            'type': update_type,
            'weight_change': weight_change,
            'reward': reward,
            'regime': regime,
            'success': success,
            'timestamp': datetime.now().isoformat()
        })

    def get_summary(self) -> Dict[str, Any]:
        """Get summary of recent updates."""
        if not self.history:
            return {'total': 0}

        by_model = {}
        for update in self.history:
            model = update['model']
            if model not in by_model:
                by_model[model] = {'count': 0, 'success': 0, 'avg_change': []}
            by_model[model]['count'] += 1
            if update['success']:
                by_model[model]['success'] += 1
            by_model[model]['avg_change'].append(update['weight_change'])

        for model in by_model:
            changes = by_model[model]['avg_change']
            by_model[model]['avg_change'] = float(np.mean(changes)) if changes else 0

        return {
            'total': len(self.history),
            'by_model': by_model
        }
