"""
Cross-Asset Correlation Features for Sovereign V5.

Calculates correlation-based features between symbols:
- Rolling correlations (various windows)
- Lead-lag relationships
- Regime-dependent correlations
- Correlation breakdowns (risk-off signals)

These features help identify:
1. Market regime shifts
2. Diversification opportunities
3. Lead-lag trading signals
4. Risk-off events (correlation spikes)

Usage:
    from data.cross_asset import CrossAssetFeatureEngineer

    engineer = CrossAssetFeatureEngineer(symbols=['BTCUSD', 'ETHUSD', 'XAUUSD'])
    features = engineer.calculate_features(symbol_data_dict)
"""

import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import numpy as np
import pandas as pd
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class CorrelationFeatures:
    """Container for correlation-based features."""
    symbol: str
    timestamp: datetime

    # Rolling correlations
    corr_short: Dict[str, float]  # 20-period
    corr_medium: Dict[str, float]  # 60-period
    corr_long: Dict[str, float]  # 200-period

    # Correlation dynamics
    corr_change: Dict[str, float]  # Change in correlation
    corr_regime: str  # "high", "normal", "low", "breakdown"

    # Lead-lag features
    lead_lag_scores: Dict[str, float]  # Positive = symbol leads

    # Risk indicators
    avg_correlation: float  # Average correlation with basket
    correlation_spike: bool  # Risk-off signal


class CrossAssetFeatureEngineer:
    """
    Calculates cross-asset correlation features.

    Features are designed to capture:
    1. Inter-market relationships
    2. Regime shifts and risk-off events
    3. Lead-lag opportunities
    """

    def __init__(
        self,
        symbols: List[str],
        short_window: int = 20,
        medium_window: int = 60,
        long_window: int = 200,
        correlation_spike_threshold: float = 0.8
    ):
        """
        Initialize cross-asset feature engineer.

        Args:
            symbols: List of symbols to track
            short_window: Short correlation window (default 20)
            medium_window: Medium correlation window (default 60)
            long_window: Long correlation window (default 200)
            correlation_spike_threshold: Threshold for risk-off detection
        """
        self.symbols = symbols
        self.short_window = short_window
        self.medium_window = medium_window
        self.long_window = long_window
        self.spike_threshold = correlation_spike_threshold

        # Price data cache
        self._returns_cache: Dict[str, pd.Series] = {}

    def update_prices(self, symbol: str, prices: pd.Series):
        """
        Update price data for a symbol.

        Args:
            symbol: Symbol name
            prices: Series of close prices with datetime index
        """
        if len(prices) < 2:
            return

        # Calculate log returns
        returns = np.log(prices / prices.shift(1)).dropna()
        self._returns_cache[symbol] = returns

    def calculate_features(
        self,
        symbol_data: Dict[str, pd.DataFrame],
        target_symbol: str
    ) -> Tuple[Dict[str, float], CorrelationFeatures]:
        """
        Calculate all cross-asset features for a target symbol.

        Args:
            symbol_data: Dict of symbol -> DataFrame with 'close' column
            target_symbol: Symbol to calculate features for

        Returns:
            Tuple of (feature_dict, CorrelationFeatures object)
        """
        # Update returns cache
        for symbol, df in symbol_data.items():
            if 'close' in df.columns:
                self.update_prices(symbol, df['close'])

        if target_symbol not in self._returns_cache:
            return {}, self._empty_features(target_symbol)

        target_returns = self._returns_cache[target_symbol]

        # Calculate correlations with all other symbols
        corr_short = {}
        corr_medium = {}
        corr_long = {}
        corr_change = {}
        lead_lag_scores = {}

        other_symbols = [s for s in self.symbols if s != target_symbol]

        for other in other_symbols:
            if other not in self._returns_cache:
                continue

            other_returns = self._returns_cache[other]

            # Align returns
            aligned = pd.concat([target_returns, other_returns], axis=1, join='inner')
            aligned.columns = ['target', 'other']

            if len(aligned) < self.short_window:
                continue

            # Calculate rolling correlations
            rolling_corr = aligned['target'].rolling(self.short_window).corr(aligned['other'])
            corr_short[other] = rolling_corr.iloc[-1] if len(rolling_corr) > 0 else 0

            if len(aligned) >= self.medium_window:
                rolling_corr_med = aligned['target'].rolling(self.medium_window).corr(aligned['other'])
                corr_medium[other] = rolling_corr_med.iloc[-1] if len(rolling_corr_med) > 0 else 0
            else:
                corr_medium[other] = corr_short[other]

            if len(aligned) >= self.long_window:
                rolling_corr_long = aligned['target'].rolling(self.long_window).corr(aligned['other'])
                corr_long[other] = rolling_corr_long.iloc[-1] if len(rolling_corr_long) > 0 else 0
            else:
                corr_long[other] = corr_medium[other]

            # Correlation change (short vs long)
            corr_change[other] = corr_short[other] - corr_long[other]

            # Lead-lag analysis
            lead_lag_scores[other] = self._calculate_lead_lag(
                aligned['target'], aligned['other']
            )

        # Calculate aggregate metrics
        if corr_short:
            avg_corr = np.mean(list(corr_short.values()))
            max_corr = max(abs(c) for c in corr_short.values())
        else:
            avg_corr = 0.0
            max_corr = 0.0

        # Detect correlation spike (risk-off)
        correlation_spike = max_corr > self.spike_threshold

        # Determine correlation regime
        corr_regime = self._determine_regime(avg_corr, corr_change)

        # Build feature dictionary
        features = {}

        # Short-term correlations
        for symbol, corr in corr_short.items():
            safe_symbol = symbol.replace('/', '_')
            features[f'corr_short_{safe_symbol}'] = corr

        # Medium-term correlations
        for symbol, corr in corr_medium.items():
            safe_symbol = symbol.replace('/', '_')
            features[f'corr_medium_{safe_symbol}'] = corr

        # Long-term correlations
        for symbol, corr in corr_long.items():
            safe_symbol = symbol.replace('/', '_')
            features[f'corr_long_{safe_symbol}'] = corr

        # Correlation changes
        for symbol, change in corr_change.items():
            safe_symbol = symbol.replace('/', '_')
            features[f'corr_change_{safe_symbol}'] = change

        # Lead-lag scores
        for symbol, score in lead_lag_scores.items():
            safe_symbol = symbol.replace('/', '_')
            features[f'lead_lag_{safe_symbol}'] = score

        # Aggregate features
        features['avg_correlation'] = avg_corr
        features['max_correlation'] = max_corr
        features['correlation_spike'] = float(correlation_spike)
        features['corr_regime_high'] = float(corr_regime == 'high')
        features['corr_regime_normal'] = float(corr_regime == 'normal')
        features['corr_regime_low'] = float(corr_regime == 'low')
        features['corr_regime_breakdown'] = float(corr_regime == 'breakdown')

        # Create feature object
        corr_features = CorrelationFeatures(
            symbol=target_symbol,
            timestamp=datetime.now(),
            corr_short=corr_short,
            corr_medium=corr_medium,
            corr_long=corr_long,
            corr_change=corr_change,
            corr_regime=corr_regime,
            lead_lag_scores=lead_lag_scores,
            avg_correlation=avg_corr,
            correlation_spike=correlation_spike
        )

        return features, corr_features

    def _calculate_lead_lag(
        self,
        target: pd.Series,
        other: pd.Series,
        max_lag: int = 5
    ) -> float:
        """
        Calculate lead-lag relationship between two return series.

        Positive score = target leads other
        Negative score = other leads target

        Args:
            target: Target returns series
            other: Other symbol returns series
            max_lag: Maximum lag to test

        Returns:
            Lead-lag score
        """
        if len(target) < max_lag * 2:
            return 0.0

        # Calculate cross-correlation at different lags
        corrs = []
        for lag in range(-max_lag, max_lag + 1):
            if lag < 0:
                # Target leads (shift target back)
                corr = target.shift(-lag).corr(other)
            elif lag > 0:
                # Other leads (shift other back)
                corr = target.corr(other.shift(-lag))
            else:
                corr = target.corr(other)

            corrs.append((lag, corr if not np.isnan(corr) else 0))

        # Find lag with maximum absolute correlation
        best_lag, best_corr = max(corrs, key=lambda x: abs(x[1]))

        # Return signed score (positive = target leads)
        return -best_lag * abs(best_corr)

    def _determine_regime(
        self,
        avg_corr: float,
        corr_changes: Dict[str, float]
    ) -> str:
        """
        Determine correlation regime.

        Regimes:
        - high: Average correlation > 0.7 (risk-off, everything moves together)
        - normal: Average correlation 0.3-0.7
        - low: Average correlation < 0.3 (diversification working)
        - breakdown: Correlation changing rapidly (regime shift)

        Args:
            avg_corr: Average correlation
            corr_changes: Dict of correlation changes

        Returns:
            Regime string
        """
        # Check for breakdown (rapid change)
        if corr_changes:
            avg_change = np.mean([abs(c) for c in corr_changes.values()])
            if avg_change > 0.3:
                return 'breakdown'

        # Classify by level
        if avg_corr > 0.7:
            return 'high'
        elif avg_corr < 0.3:
            return 'low'
        else:
            return 'normal'

    def _empty_features(self, symbol: str) -> CorrelationFeatures:
        """Create empty features object."""
        return CorrelationFeatures(
            symbol=symbol,
            timestamp=datetime.now(),
            corr_short={},
            corr_medium={},
            corr_long={},
            corr_change={},
            corr_regime='normal',
            lead_lag_scores={},
            avg_correlation=0.0,
            correlation_spike=False
        )

    def get_feature_names(self) -> List[str]:
        """Get list of all feature names this engineer produces."""
        features = []

        for symbol in self.symbols:
            safe_symbol = symbol.replace('/', '_')
            features.extend([
                f'corr_short_{safe_symbol}',
                f'corr_medium_{safe_symbol}',
                f'corr_long_{safe_symbol}',
                f'corr_change_{safe_symbol}',
                f'lead_lag_{safe_symbol}',
            ])

        features.extend([
            'avg_correlation',
            'max_correlation',
            'correlation_spike',
            'corr_regime_high',
            'corr_regime_normal',
            'corr_regime_low',
            'corr_regime_breakdown',
        ])

        return features


class RollingCorrelationTracker:
    """
    Lightweight tracker for real-time correlation updates.

    Maintains rolling correlations without full recalculation.
    """

    def __init__(self, window: int = 20):
        """
        Initialize tracker.

        Args:
            window: Rolling window size
        """
        self.window = window
        self._buffers: Dict[str, List[float]] = {}

    def update(self, symbol: str, return_value: float):
        """
        Update with new return value.

        Args:
            symbol: Symbol name
            return_value: New return value
        """
        if symbol not in self._buffers:
            self._buffers[symbol] = []

        self._buffers[symbol].append(return_value)

        # Keep only window size
        if len(self._buffers[symbol]) > self.window:
            self._buffers[symbol] = self._buffers[symbol][-self.window:]

    def get_correlation(self, symbol1: str, symbol2: str) -> float:
        """
        Get current correlation between two symbols.

        Args:
            symbol1: First symbol
            symbol2: Second symbol

        Returns:
            Correlation coefficient
        """
        if symbol1 not in self._buffers or symbol2 not in self._buffers:
            return 0.0

        buf1 = self._buffers[symbol1]
        buf2 = self._buffers[symbol2]

        min_len = min(len(buf1), len(buf2))
        if min_len < 10:
            return 0.0

        arr1 = np.array(buf1[-min_len:])
        arr2 = np.array(buf2[-min_len:])

        # Calculate correlation
        corr = np.corrcoef(arr1, arr2)[0, 1]

        return corr if not np.isnan(corr) else 0.0

    def get_all_correlations(self, target_symbol: str) -> Dict[str, float]:
        """
        Get correlations of target with all other symbols.

        Args:
            target_symbol: Target symbol

        Returns:
            Dict of symbol -> correlation
        """
        result = {}
        for symbol in self._buffers:
            if symbol != target_symbol:
                result[symbol] = self.get_correlation(target_symbol, symbol)
        return result


class AssetClusterDetector:
    """
    Detects clusters of correlated assets.

    Useful for:
    - Avoiding concentrated bets
    - Identifying regime shifts
    - Risk management
    """

    def __init__(self, correlation_threshold: float = 0.7):
        """
        Initialize cluster detector.

        Args:
            correlation_threshold: Minimum correlation to cluster
        """
        self.threshold = correlation_threshold

    def detect_clusters(
        self,
        correlation_matrix: pd.DataFrame
    ) -> List[List[str]]:
        """
        Detect clusters of highly correlated assets.

        Args:
            correlation_matrix: Correlation matrix DataFrame

        Returns:
            List of clusters (each cluster is a list of symbols)
        """
        symbols = list(correlation_matrix.columns)
        visited = set()
        clusters = []

        for symbol in symbols:
            if symbol in visited:
                continue

            # BFS to find cluster
            cluster = []
            queue = [symbol]

            while queue:
                current = queue.pop(0)
                if current in visited:
                    continue

                visited.add(current)
                cluster.append(current)

                # Find correlated symbols
                for other in symbols:
                    if other not in visited:
                        corr = correlation_matrix.loc[current, other]
                        if abs(corr) >= self.threshold:
                            queue.append(other)

            if cluster:
                clusters.append(cluster)

        return clusters

    def get_cluster_risk(self, clusters: List[List[str]], positions: Dict[str, float]) -> float:
        """
        Calculate concentration risk from clusters.

        Args:
            clusters: List of asset clusters
            positions: Dict of symbol -> position size

        Returns:
            Risk score (0-1, higher = more concentrated)
        """
        if not clusters or not positions:
            return 0.0

        total_position = sum(abs(p) for p in positions.values())
        if total_position == 0:
            return 0.0

        # Calculate concentration in each cluster
        cluster_concentrations = []
        for cluster in clusters:
            cluster_position = sum(
                abs(positions.get(symbol, 0)) for symbol in cluster
            )
            concentration = cluster_position / total_position
            cluster_concentrations.append(concentration)

        # Risk = max concentration
        return max(cluster_concentrations) if cluster_concentrations else 0.0


def integrate_with_feature_engineer(engineer, cross_asset: CrossAssetFeatureEngineer):
    """
    Integrate cross-asset features with existing feature engineer.

    This is a helper function to add cross-asset features to the
    feature engineering pipeline.

    Args:
        engineer: Existing feature engineer instance
        cross_asset: CrossAssetFeatureEngineer instance
    """
    original_engineer = engineer.engineer_features

    def enhanced_engineer(df: pd.DataFrame, symbol: str = None, **kwargs):
        # Get original features
        result = original_engineer(df, **kwargs)

        # Add cross-asset features if symbol provided
        if symbol and hasattr(engineer, 'symbol_data_cache'):
            features, _ = cross_asset.calculate_features(
                engineer.symbol_data_cache,
                symbol
            )

            for name, value in features.items():
                result[name] = value

        return result

    engineer.engineer_features = enhanced_engineer
    logger.info("Integrated cross-asset features with feature engineer")
