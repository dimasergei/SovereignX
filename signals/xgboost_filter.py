"""
XGBoost Signal Filter

Filters mean reversion signals using a trained XGBoost model that predicts
trade outcome probability (TP vs SL).

Only trades with probability > threshold are allowed through.
"""

import os
import pickle
import logging
from typing import Optional, Dict, Any, Tuple
import numpy as np

logger = logging.getLogger(__name__)


class XGBoostFilter:
    """
    XGBoost-based signal filter.

    Predicts probability of TP (win) vs SL (loss) for mean reversion signals.
    Only allows trades above the probability threshold.
    """

    def __init__(self, model_path: str = "models/xgboost_filter.pkl"):
        """
        Initialize XGBoost filter.

        Args:
            model_path: Path to saved model pickle file
        """
        self.model = None
        self.features = []
        self.threshold = 0.55  # Default
        self.is_ready = False
        self.model_path = model_path

        self._load_model()

    def _load_model(self) -> bool:
        """Load trained model from disk."""
        if not os.path.exists(self.model_path):
            logger.warning(f"XGBoost model not found at {self.model_path}")
            return False

        try:
            with open(self.model_path, 'rb') as f:
                model_data = pickle.load(f)

            self.model = model_data['model']
            self.features = model_data['features']
            self.threshold = model_data.get('threshold', 0.55)

            logger.info(
                f"XGBoost filter loaded: threshold={self.threshold}, "
                f"features={len(self.features)}, "
                f"cv_accuracy={model_data.get('cv_accuracy', 'N/A'):.1%}"
            )
            self.is_ready = True
            return True

        except Exception as e:
            logger.error(f"Failed to load XGBoost model: {e}")
            return False

    def predict_probability(self, features: Dict[str, float]) -> float:
        """
        Predict probability of TP (win).

        Args:
            features: Dict with feature values

        Returns:
            Probability of TP (0.0 to 1.0)
        """
        if not self.is_ready:
            return 0.5  # Neutral if model not ready

        try:
            # Build feature vector in correct order
            X = np.array([[features.get(f, 0.0) for f in self.features]])
            X = np.nan_to_num(X, nan=0.0)

            proba = self.model.predict_proba(X)[0, 1]
            return float(proba)

        except Exception as e:
            logger.debug(f"XGBoost prediction error: {e}")
            return 0.5

    def should_trade(self, features: Dict[str, float]) -> Tuple[bool, float, str]:
        """
        Decide whether to trade based on model prediction.

        Args:
            features: Dict with feature values

        Returns:
            (should_trade, probability, reason)
        """
        if not self.is_ready:
            return True, 0.5, "XGBoost filter not loaded"

        proba = self.predict_probability(features)

        if proba >= self.threshold:
            return True, proba, f"XGBoost: {proba:.1%} >= {self.threshold:.1%}"
        else:
            return False, proba, f"XGBoost blocked: {proba:.1%} < {self.threshold:.1%}"

    def get_stats(self) -> Dict[str, Any]:
        """Get filter statistics."""
        return {
            'is_ready': self.is_ready,
            'model_path': self.model_path,
            'threshold': self.threshold,
            'features': self.features
        }


# Global instance
_xgboost_filter: Optional[XGBoostFilter] = None


def get_xgboost_filter() -> XGBoostFilter:
    """Get or create global XGBoost filter instance."""
    global _xgboost_filter
    if _xgboost_filter is None:
        _xgboost_filter = XGBoostFilter()
    return _xgboost_filter
