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
        # Mamba2 (required)
        mamba_path = self.model_dir / 'mamba2.pt'
        if mamba_path.exists():
            from models.temporal.mamba_ssm_financial import FinancialMamba2
            self.mamba = FinancialMamba2.load(mamba_path, device=self.device)
            self.mamba.eval()
            logger.info(f'Loaded Mamba2 from {mamba_path}')
        else:
            raise FileNotFoundError(f'Mamba2 model not found at {mamba_path}')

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

    def get_prediction(self, symbol: str, data: dict, timeframe: str = 'H1') -> MLPrediction:
        # Validate symbol is in training set
        if not is_valid_symbol(symbol):
            raise ValueError(f'Symbol {symbol} not in trained set. Use get_canonical_symbol() to check.')

        canonical = get_canonical_symbol(symbol)
        logger.debug(f'Predicting for {canonical} on {timeframe}')

        features = self.engineer.engineer_features_mtf(data, primary_tf=timeframe)
        X = self.normalize(features)

        seq_len = 100
        if len(X) < seq_len:
            raise ValueError(f'Not enough data: got {len(X)}, need {seq_len}')

        X = X[-seq_len:]
        X = torch.FloatTensor(X).unsqueeze(0).to(self.device)

        with torch.no_grad():
            mamba_pred = self.mamba.predict(X, timeframe=timeframe)

        direction = mamba_pred['direction'].item()
        magnitude = mamba_pred['magnitude'].item()
        confidence = mamba_pred['confidence'].item()
        probs = mamba_pred['probs'].cpu().numpy().squeeze()

        regime = 0
        if self.hirevae is not None:
            with torch.no_grad():
                _, _, _, regime_probs = self.hirevae(X)
                regime = torch.argmax(regime_probs, dim=-1).item()

        return MLPrediction(
            direction=direction,
            magnitude=magnitude,
            confidence=confidence,
            regime=regime,
            timeframe=timeframe,
            probs=probs,
        )

    def get_regime_name(self, regime: int) -> str:
        REGIME_NAMES = [
            'bull_trending', 'bull_pullback', 'bear_trending', 'bear_pullback',
            'range_high_vol', 'range_low_vol', 'breakout_up', 'breakout_down',
        ]
        return REGIME_NAMES[regime] if 0 <= regime < len(REGIME_NAMES) else 'unknown'
