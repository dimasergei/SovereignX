import torch
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
import logging

from config.symbols import is_valid_symbol, get_canonical_symbol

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

        self._load_models()
        self._load_normalization()
        self._load_feature_columns()

        from data.enhanced_feature_engineer import EnhancedFeatureEngineer
        self.engineer = EnhancedFeatureEngineer()

        logger.info(f'MLSignalAdapter initialized on {self.device}')

    def _load_models(self):
        # Mamba (required)
        mamba_path = self.model_dir / 'mamba.pt'
        if mamba_path.exists():
            from models.temporal.mamba_financial import FinancialMamba
            self.mamba = FinancialMamba.load(mamba_path)
            self.mamba = self.mamba.to(self.device)
            self.mamba.eval()
            logger.info(f'Loaded FinancialMamba from {mamba_path}')
        else:
            raise FileNotFoundError(f'Mamba model not found at {mamba_path}')

        # HireVAE (optional)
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

        # Meta learner (optional)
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
        norm_path = self.model_dir / 'hirevae_norm.npz'
        if norm_path.exists():
            norm = np.load(norm_path)
            self.mean = norm['mean']
            self.std = norm['std']
            logger.info(f'Loaded normalization: {len(self.mean)} features')
        else:
            raise FileNotFoundError(f'Normalization not found at {norm_path}')

    def _load_feature_columns(self):
        col_path = self.model_dir / 'feature_columns.txt'
        if col_path.exists():
            with open(col_path, 'r') as f:
                self.feature_columns = f.read().strip().split('\n')
            logger.info(f'Loaded {len(self.feature_columns)} feature columns')
        else:
            self.feature_columns = None
            logger.warning(f'feature_columns.txt not found at {col_path}')

    def normalize(self, features_df) -> np.ndarray:
        feature_cols = [c for c in features_df.columns if c != 'time']

        if len(feature_cols) != len(self.mean):
            raise ValueError(f'Feature mismatch: got {len(feature_cols)}, expected {len(self.mean)}')

        if self.feature_columns:
            for i, (got, expected) in enumerate(zip(feature_cols, self.feature_columns)):
                if got != expected:
                    raise ValueError(f'Feature order mismatch at {i}: got {got}, expected {expected}')

        X = features_df[feature_cols].values.astype(np.float32)
        X = (X - self.mean) / self.std
        X = np.clip(X, -10, 10)
        X = np.nan_to_num(X, nan=0.0)

        return X

    def get_prediction(self, symbol: str, data: dict, timeframe: str = 'M5') -> MLPrediction:
        """
        Get ML prediction for a symbol.

        Args:
            symbol: Trading symbol
            data: Dict of timeframe -> DataFrame
            timeframe: Primary timeframe for prediction

        Returns:
            MLPrediction with direction, confidence, regime
        """
        try:
            # Validate symbol is in training set
            if not is_valid_symbol(symbol):
                logger.warning(f'[{symbol}] Symbol not in trained set')
                raise ValueError(f'Symbol {symbol} not in trained set. Use get_canonical_symbol() to check.')

            canonical = get_canonical_symbol(symbol)
            logger.debug(f'[{symbol}] Predicting for {canonical} on {timeframe}')

            # Feature engineering
            try:
                features = self.engineer.engineer_features_mtf(data, primary_tf=timeframe)
                logger.debug(f'[{symbol}] Generated {len(features.columns)} features')
            except Exception as e:
                logger.error(f'[{symbol}] Feature engineering failed: {e}', exc_info=True)
                raise

            # Normalization
            try:
                X = self.normalize(features)
                logger.debug(f'[{symbol}] Normalized features, shape={X.shape}')
            except Exception as e:
                logger.error(f'[{symbol}] Normalization failed: {e}', exc_info=True)
                raise

            seq_len = 100
            if len(X) < seq_len:
                logger.warning(f'[{symbol}] Not enough data: got {len(X)}, need {seq_len}')
                raise ValueError(f'Not enough data: got {len(X)}, need {seq_len}')

            X = X[-seq_len:]
            X = torch.FloatTensor(X).unsqueeze(0).to(self.device)

            # Mamba prediction
            try:
                with torch.no_grad():
                    mamba_pred = self.mamba.predict(X)
            except Exception as e:
                logger.error(f'[{symbol}] Mamba prediction failed: {e}', exc_info=True)
                raise

            # FinancialMamba returns: direction (class idx 0,1,2), confidence, probabilities
            direction_idx = int(mamba_pred['direction'][0])
            # Map class index to direction: 0=Sell(-1), 1=Hold(0), 2=Buy(1)
            direction_map = {0: -1, 1: 0, 2: 1}
            direction = direction_map.get(direction_idx, 0)
            confidence = float(mamba_pred['confidence'][0])
            probs = mamba_pred['probabilities'][0]
            # Estimate magnitude from probability strength (max prob - 1/3)
            magnitude = float(max(probs) - 1/3)

            # Regime detection
            regime = 0
            if self.hirevae is not None:
                try:
                    with torch.no_grad():
                        _, _, _, regime_probs = self.hirevae(X)
                        regime = torch.argmax(regime_probs, dim=-1).item()
                except Exception as e:
                    logger.warning(f'[{symbol}] Regime detection failed: {e}')
                    regime = 0

            # Map direction to string for logging
            dir_str = {-1: 'SELL', 0: 'HOLD', 1: 'BUY'}.get(direction, 'HOLD')
            logger.debug(f'[{symbol}] ML prediction: {dir_str}, confidence={confidence:.2f}, regime={regime}')

            return MLPrediction(
                direction=direction,
                magnitude=magnitude,
                confidence=confidence,
                regime=regime,
                timeframe=timeframe,
                probs=probs,
            )

        except Exception as e:
            logger.error(f'[{symbol}] get_prediction failed: {e}', exc_info=True)
            raise

    def get_regime_name(self, regime: int) -> str:
        REGIME_NAMES = [
            'bull_trending', 'bull_pullback', 'bear_trending', 'bear_pullback',
            'range_high_vol', 'range_low_vol', 'breakout_up', 'breakout_down',
        ]
        return REGIME_NAMES[regime] if 0 <= regime < len(REGIME_NAMES) else 'unknown'
