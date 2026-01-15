"""
ML Signal Adapter - Bridges Multi-Timeframe ML models to trading signals.
=========================================================================

Supports multi-timeframe predictions from:
- FinancialMamba2 (direction, magnitude, confidence per TF)
- HireVAE (8 market regimes)
- AttentionMetaLearner (ensemble weighting)

Models loaded from models/ folder:
- mamba2.pt: FinancialMamba2 MTF predictions
- hirevae.pt + hirevae_norm.npz: 8-regime detection
- meta.pt + meta_norm.npz: Attention meta-learner
"""

import logging
from pathlib import Path
from typing import Optional, Dict, Any
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
MODEL_PATH = PROJECT_ROOT / 'models'

# Check for torch availability
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available - ML models will not load")


class MLSignalAdapter:
    """
    Adapter for multi-timeframe ML predictions.

    Provides predictions for any tradeable timeframe: M5, M15, H1, H4, D1
    """

    def __init__(self, device: str = 'cpu'):
        self.device = device
        self.mamba2 = None
        self.hirevae = None
        self.meta = None
        self.hirevae_norm = None
        self.meta_norm = None
        self.feature_cols = None

        if TORCH_AVAILABLE:
            self._load_models()

    def _load_models(self):
        """Load all models."""
        # Load FinancialMamba2
        mamba2_path = MODEL_PATH / 'mamba2.pt'
        if mamba2_path.exists():
            from models.temporal.mamba_ssm_financial import FinancialMamba2
            self.mamba2 = FinancialMamba2.load(mamba2_path, device=self.device)
            self.mamba2.eval()
            logger.info('Loaded FinancialMamba2')

        # Load HireVAE
        hirevae_path = MODEL_PATH / 'hirevae.pt'
        if hirevae_path.exists():
            from models.regime.hirevae import HireVAE
            ckpt = torch.load(hirevae_path, map_location=self.device)
            config = ckpt['config']
            self.hirevae = HireVAE(
                input_size=config.get('input_size', 133),
                hidden_size=config.get('hidden_size', 128),
                latent_size=config.get('latent_size', 32),
                num_regimes=config.get('num_regimes', 8),
            )
            self.hirevae.load_state_dict(ckpt['state_dict'])
            self.hirevae.to(self.device)
            self.hirevae.eval()
            logger.info('Loaded HireVAE')

        # Load normalization
        norm_path = MODEL_PATH / 'hirevae_norm.npz'
        if norm_path.exists():
            data = np.load(norm_path)
            self.hirevae_norm = {'mean': data['mean'], 'std': data['std']}
            logger.info('Loaded normalization stats')

        # Load Meta learner
        meta_path = MODEL_PATH / 'meta.pt'
        if meta_path.exists():
            from models.ensemble_attention import AttentionMetaLearner
            ckpt = torch.load(meta_path, map_location=self.device)
            config = ckpt['config']
            self.meta = AttentionMetaLearner(
                input_size=config.get('input_size', 133),
                hidden_size=config.get('hidden_size', 64),
                num_models=config.get('num_models', 4),
                num_classes=config.get('num_classes', 3),
            )
            self.meta.load_state_dict(ckpt['state_dict'])
            self.meta.to(self.device)
            self.meta.eval()
            logger.info('Loaded AttentionMetaLearner')

        # Load feature columns
        feature_cols_path = MODEL_PATH / 'feature_columns.txt'
        if feature_cols_path.exists():
            with open(feature_cols_path, 'r') as f:
                self.feature_cols = [line.strip() for line in f if line.strip()]
            logger.info(f'Loaded {len(self.feature_cols)} feature columns')

    def normalize(self, features: np.ndarray, feature_cols: list = None) -> np.ndarray:
        """
        Normalize features with feature order verification.

        Args:
            features: (seq_len, num_features) or (batch, seq_len, num_features)
            feature_cols: List of feature column names (must match training order)

        Returns:
            Normalized features array
        """
        # Verify feature order if columns provided
        if feature_cols is not None and self.feature_cols is not None:
            if len(feature_cols) != len(self.feature_cols):
                raise ValueError(
                    f'Feature count mismatch: got {len(feature_cols)}, '
                    f'expected {len(self.feature_cols)}'
                )
            if feature_cols != self.feature_cols:
                logger.warning('Feature order mismatch - reordering required')
                # Create reordering index
                col_to_idx = {col: i for i, col in enumerate(feature_cols)}
                reorder_idx = [col_to_idx[col] for col in self.feature_cols]
                if len(features.shape) == 2:
                    features = features[:, reorder_idx]
                else:
                    features = features[:, :, reorder_idx]

        # Apply normalization
        if self.hirevae_norm is not None:
            features = (features - self.hirevae_norm['mean']) / self.hirevae_norm['std']
            features = np.clip(features, -10, 10)

        # Handle any remaining NaN values
        features = np.nan_to_num(features, nan=0.0)

        return features

    def predict(self, features: np.ndarray, timeframe: str = 'H1') -> Dict[str, Any]:
        """
        Get prediction for specific timeframe.

        Args:
            features: (seq_len, 133) or (1, seq_len, 133) array
            timeframe: One of M5, M15, H1, H4, D1

        Returns:
            Dict with direction, magnitude, confidence, regime, etc.
        """
        if not TORCH_AVAILABLE or self.mamba2 is None:
            return self._fallback_prediction()

        # Normalize using the normalize() method
        features = self.normalize(features)

        # Convert to tensor
        if len(features.shape) == 2:
            features = features[np.newaxis, ...]  # Add batch dim
        x = torch.FloatTensor(features).to(self.device)

        # Get Mamba2 prediction
        with torch.no_grad():
            mamba_out = self.mamba2.predict(x, timeframe=timeframe)
            direction = mamba_out['direction'].cpu().numpy()[0]  # -1, 0, 1
            probs = mamba_out['probs'].cpu().numpy()[0]          # (3,)
            magnitude = mamba_out['magnitude'].cpu().numpy()[0]  # scalar
            confidence = mamba_out['confidence'].cpu().numpy()[0]  # 0-1

        # Get regime
        regime = 0
        regime_probs = None
        if self.hirevae is not None:
            with torch.no_grad():
                regime_probs = self.hirevae.get_regime_probs(x).cpu().numpy()[0]
                regime = int(np.argmax(regime_probs))

        return {
            'timeframe': timeframe,
            'direction': int(direction),  # -1 sell, 0 hold, 1 buy
            'probs': probs.tolist(),       # [sell, hold, buy]
            'magnitude': float(magnitude), # Expected % move
            'confidence': float(confidence),
            'regime': regime,
            'regime_probs': regime_probs.tolist() if regime_probs is not None else None,
        }

    def predict_all_timeframes(self, features: np.ndarray) -> Dict[str, Dict[str, Any]]:
        """Get predictions for all tradeable timeframes."""
        results = {}
        for tf in ['M5', 'M15', 'H1', 'H4', 'D1']:
            results[tf] = self.predict(features, timeframe=tf)
        return results

    def _fallback_prediction(self) -> Dict[str, Any]:
        """Return neutral prediction when models not available."""
        return {
            'timeframe': 'H1',
            'direction': 0,
            'probs': [0.33, 0.34, 0.33],
            'magnitude': 0.0,
            'confidence': 0.0,
            'regime': 0,
            'regime_probs': None,
        }

    def generate_features(self, mtf_data: Dict[str, pd.DataFrame],
                          primary_tf: str = 'H1') -> np.ndarray:
        """
        Generate 133 features from MTF OHLCV data.

        Args:
            mtf_data: Dict with keys M1, M5, M15, H1, H4, D1, W1
                      Each value is a DataFrame with columns: time, open, high, low, close, tick_volume
            primary_tf: Timeframe to align features to

        Returns:
            (seq_len, 133) feature array
        """
        from data.enhanced_feature_engineer import EnhancedFeatureEngineer
        engineer = EnhancedFeatureEngineer()

        features = engineer.engineer_features_mtf(mtf_data, primary_tf=primary_tf)

        # Get only numeric columns (exclude 'time')
        feature_cols = [c for c in features.columns if c != 'time']
        return features[feature_cols].values
