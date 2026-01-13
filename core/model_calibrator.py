"""
Model Calibrator - Tracks ML model performance and calibrates confidence.

Tracks predictions vs outcomes WITHOUT touching model weights.
Auto-adjusts confidence thresholds and ensemble weights based on actual performance.

Usage:
    calibrator = ModelCalibrator()

    # On each signal
    calibrator.record_prediction(
        model_predictions={'mamba': 0.7, 'dt': 0.6, 'hirevae': 0.5},
        ensemble_direction=1,
        ensemble_confidence=0.65
    )

    # On trade close
    calibrator.record_outcome(won=True, pnl=50.0)

    # Get calibrated threshold
    threshold = calibrator.get_calibrated_threshold(target_win_rate=0.55)

    # Get per-model stats
    stats = calibrator.get_model_stats()
"""

import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field, asdict
from collections import deque
import numpy as np

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
CALIBRATION_FILE = PROJECT_ROOT / 'storage' / 'model_calibration.json'


@dataclass
class PredictionRecord:
    """Single prediction record for calibration."""
    timestamp: str
    symbol: str
    model_predictions: Dict[str, float]  # model_name -> direction (-1 to 1)
    model_confidences: Dict[str, float]  # model_name -> confidence (0 to 1)
    ensemble_direction: float
    ensemble_confidence: float
    regime: str
    # Filled in when trade closes
    outcome: Optional[int] = None  # 1=win, 0=loss, None=pending
    pnl: Optional[float] = None
    closed_at: Optional[str] = None


class ModelCalibrator:
    """
    Tracks ML model performance and provides calibrated thresholds.

    Features:
    - Per-model win rate tracking
    - Confidence calibration (maps raw confidence to actual win rate)
    - Dynamic ensemble weight adjustment
    - Persistence across restarts
    """

    def __init__(
        self,
        min_samples: int = 20,
        window_size: int = 100,
        save_path: Path = CALIBRATION_FILE
    ):
        """
        Initialize calibrator.

        Args:
            min_samples: Minimum samples before providing calibrated values
            window_size: Rolling window for recent performance
            save_path: Path for persistence
        """
        self.min_samples = min_samples
        self.window_size = window_size
        self.save_path = save_path

        # Pending prediction (waiting for outcome)
        self._pending: Optional[PredictionRecord] = None

        # Completed records
        self._history: deque = deque(maxlen=1000)

        # Per-model tracking
        self._model_records: Dict[str, List[Dict]] = {
            'hirevae': [],
            'mamba': [],
            'dt': [],
            'meta': [],
        }

        # Calibration bins (confidence -> win rate)
        self._confidence_bins = {
            'low': (0.0, 0.5),
            'medium': (0.5, 0.7),
            'high': (0.7, 1.0),
        }

        # Load existing data
        self._load()

        logger.info(f"ModelCalibrator initialized with {len(self._history)} historical records")

    def record_prediction(
        self,
        symbol: str,
        model_predictions: Dict[str, float],
        model_confidences: Dict[str, float],
        ensemble_direction: float,
        ensemble_confidence: float,
        regime: str = "unknown"
    ) -> None:
        """
        Record a prediction before trade entry.

        Call this when a signal is generated but before trade is placed.

        Args:
            symbol: Trading symbol
            model_predictions: Dict of model_name -> predicted direction
            model_confidences: Dict of model_name -> confidence
            ensemble_direction: Final ensemble direction (-1 to 1)
            ensemble_confidence: Final ensemble confidence (0 to 1)
            regime: Current market regime
        """
        # If there's a pending prediction without outcome, mark it as skipped
        if self._pending is not None:
            logger.debug("Previous prediction had no outcome, discarding")

        self._pending = PredictionRecord(
            timestamp=datetime.now().isoformat(),
            symbol=symbol,
            model_predictions=model_predictions.copy(),
            model_confidences=model_confidences.copy(),
            ensemble_direction=ensemble_direction,
            ensemble_confidence=ensemble_confidence,
            regime=regime,
        )

    def record_outcome(
        self,
        won: bool,
        pnl: float,
        symbol: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Record trade outcome.

        Call this when a trade closes.

        Args:
            won: Whether trade was profitable
            pnl: Realized P&L
            symbol: Trading symbol (for verification)

        Returns:
            Dict with calibration update info
        """
        result = {'status': 'no_pending'}

        if self._pending is None:
            logger.debug("No pending prediction for outcome")
            return result

        # Verify symbol matches if provided
        if symbol and self._pending.symbol != symbol:
            logger.warning(f"Symbol mismatch: pending={self._pending.symbol}, outcome={symbol}")

        # Complete the record
        self._pending.outcome = 1 if won else 0
        self._pending.pnl = pnl
        self._pending.closed_at = datetime.now().isoformat()

        # Add to history
        self._history.append(self._pending)

        # Update per-model records
        for model_name, direction in self._pending.model_predictions.items():
            if model_name in self._model_records:
                confidence = self._pending.model_confidences.get(model_name, 0.5)
                predicted_win = (direction > 0 and won) or (direction < 0 and not won)

                # For model tracking, we care if model's direction matched outcome
                # If model said "buy" and trade won, model was right
                # If model said "sell" and trade lost, model was right (for a long trade)
                model_correct = np.sign(direction) == np.sign(self._pending.ensemble_direction) and won

                self._model_records[model_name].append({
                    'direction': direction,
                    'confidence': confidence,
                    'correct': model_correct,
                    'pnl': pnl,
                    'timestamp': self._pending.timestamp,
                })

                # Keep only recent records
                if len(self._model_records[model_name]) > self.window_size:
                    self._model_records[model_name] = self._model_records[model_name][-self.window_size:]

        result = {
            'status': 'recorded',
            'won': won,
            'pnl': pnl,
            'ensemble_confidence': self._pending.ensemble_confidence,
            'total_records': len(self._history),
        }

        # Clear pending
        self._pending = None

        # Auto-save periodically
        if len(self._history) % 10 == 0:
            self._save()

        return result

    def get_calibrated_threshold(
        self,
        target_win_rate: float = 0.55
    ) -> float:
        """
        Get confidence threshold that achieves target win rate.

        Args:
            target_win_rate: Desired win rate (e.g., 0.55 for 55%)

        Returns:
            Calibrated confidence threshold
        """
        if len(self._history) < self.min_samples:
            return 0.5  # Default threshold

        # Get recent records
        recent = list(self._history)[-self.window_size:]

        # Sort by confidence
        sorted_records = sorted(recent, key=lambda r: r.ensemble_confidence)

        # Find threshold where win rate >= target
        for i in range(len(sorted_records)):
            above_threshold = sorted_records[i:]
            if len(above_threshold) < 5:
                break

            wins = sum(1 for r in above_threshold if r.outcome == 1)
            win_rate = wins / len(above_threshold)

            if win_rate >= target_win_rate:
                return sorted_records[i].ensemble_confidence

        # If we can't achieve target, return high threshold
        return 0.7

    def get_model_stats(self) -> Dict[str, Dict[str, Any]]:
        """
        Get per-model performance statistics.

        Returns:
            Dict of model_name -> stats dict
        """
        stats = {}

        for model_name, records in self._model_records.items():
            if not records:
                stats[model_name] = {
                    'samples': 0,
                    'win_rate': None,
                    'avg_confidence': None,
                    'calibration': None,
                }
                continue

            wins = sum(1 for r in records if r['correct'])
            total = len(records)

            # Calculate average confidence
            confidences = [r['confidence'] for r in records]
            avg_conf = np.mean(confidences)

            # Calculate calibration error (confidence vs actual win rate)
            win_rate = wins / total if total > 0 else 0
            calibration_error = abs(avg_conf - win_rate)

            # Confidence bins
            bin_stats = {}
            for bin_name, (low, high) in self._confidence_bins.items():
                bin_records = [r for r in records if low <= r['confidence'] < high]
                if bin_records:
                    bin_wins = sum(1 for r in bin_records if r['correct'])
                    bin_stats[bin_name] = {
                        'count': len(bin_records),
                        'win_rate': bin_wins / len(bin_records),
                    }

            stats[model_name] = {
                'samples': total,
                'win_rate': win_rate,
                'avg_confidence': avg_conf,
                'calibration_error': calibration_error,
                'confidence_bins': bin_stats,
            }

        return stats

    def get_adjusted_weights(self) -> Dict[str, float]:
        """
        Get performance-adjusted ensemble weights.

        Models with higher win rates get higher weights.

        Returns:
            Dict of model_name -> weight (sums to 1.0)
        """
        stats = self.get_model_stats()

        # Default equal weights
        weights = {name: 0.25 for name in self._model_records.keys()}

        # Need minimum samples for each model
        valid_models = [
            name for name, s in stats.items()
            if s['samples'] >= self.min_samples and s['win_rate'] is not None
        ]

        if len(valid_models) < 2:
            return weights

        # Weight by win rate (with floor to prevent zero weights)
        raw_weights = {}
        for name in valid_models:
            win_rate = stats[name]['win_rate']
            # Transform win rate: higher is better, but clip extremes
            raw_weights[name] = max(0.1, min(0.9, win_rate))

        # Normalize
        total = sum(raw_weights.values())
        for name in valid_models:
            weights[name] = raw_weights[name] / total

        # Models without data get equal split of remaining
        invalid_models = [n for n in self._model_records.keys() if n not in valid_models]
        if invalid_models:
            remaining = 1.0 - sum(weights[n] for n in valid_models)
            for name in invalid_models:
                weights[name] = remaining / len(invalid_models)

        return weights

    def get_summary(self) -> Dict[str, Any]:
        """Get calibration summary."""
        recent = list(self._history)[-self.window_size:] if self._history else []

        if not recent:
            return {
                'total_records': 0,
                'recent_records': 0,
                'overall_win_rate': None,
                'calibrated_threshold': 0.5,
                'model_stats': {},
            }

        wins = sum(1 for r in recent if r.outcome == 1)

        return {
            'total_records': len(self._history),
            'recent_records': len(recent),
            'overall_win_rate': wins / len(recent),
            'avg_confidence': np.mean([r.ensemble_confidence for r in recent]),
            'calibrated_threshold': self.get_calibrated_threshold(),
            'adjusted_weights': self.get_adjusted_weights(),
            'model_stats': self.get_model_stats(),
        }

    def should_filter(
        self,
        ensemble_confidence: float,
        target_win_rate: float = 0.55
    ) -> Tuple[bool, str]:
        """
        Check if signal should be filtered based on calibrated threshold.

        Args:
            ensemble_confidence: Raw ensemble confidence
            target_win_rate: Target win rate for threshold

        Returns:
            Tuple of (should_filter, reason)
        """
        threshold = self.get_calibrated_threshold(target_win_rate)

        if ensemble_confidence < threshold:
            return True, f"conf {ensemble_confidence:.2f} < calibrated {threshold:.2f}"

        return False, "OK"

    def _save(self) -> None:
        """Save calibration data."""
        try:
            self.save_path.parent.mkdir(parents=True, exist_ok=True)

            data = {
                'history': [asdict(r) for r in self._history],
                'model_records': self._model_records,
                'saved_at': datetime.now().isoformat(),
            }

            with open(self.save_path, 'w') as f:
                json.dump(data, f, indent=2)

            logger.debug(f"Saved calibration data: {len(self._history)} records")

        except Exception as e:
            logger.error(f"Failed to save calibration: {e}")

    def _load(self) -> None:
        """Load calibration data."""
        if not self.save_path.exists():
            return

        try:
            with open(self.save_path, 'r') as f:
                data = json.load(f)

            # Load history
            for item in data.get('history', []):
                record = PredictionRecord(**item)
                self._history.append(record)

            # Load model records
            self._model_records = data.get('model_records', self._model_records)

            logger.info(f"Loaded {len(self._history)} calibration records")

        except Exception as e:
            logger.warning(f"Failed to load calibration data: {e}")

    def clear(self) -> None:
        """Clear all calibration data."""
        self._history.clear()
        self._model_records = {name: [] for name in self._model_records}
        self._pending = None
        self._save()
        logger.info("Calibration data cleared")
