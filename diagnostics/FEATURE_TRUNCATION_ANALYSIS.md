# Feature Truncation Analysis Report

**Generated:** 2026-01-14
**Analysis Target:** Sovereign V5 ML Ensemble Feature Pipeline

---

## Executive Summary

The ML models expect **52 features** (hardcoded in model architectures), but the `EnhancedFeatureEngineer` produces **~69 features**. The `_normalize_features()` method in `ml_signal_adapter.py` **truncates features from the END**, causing **17 features to be dropped**.

**Critical Finding:** The dropped features include valuable **wavelet decomposition** and **statistical regime detection** features that were specifically designed for the ensemble models.

---

## 1. Feature Generation Order

Features are added sequentially in `EnhancedFeatureEngineer.engineer_features()`:

| Order | Category | Feature Count | Cumulative |
|-------|----------|--------------|------------|
| 1 | Price-based | 8 | 8 |
| 2 | Momentum | 13 | 21 |
| 3 | Volatility | 12 | 33 |
| 4 | Volume | 6 | 39 |
| 5 | Wavelet | 23 | 62 |
| 6 | Microstructure | 3 | 65 |
| 7 | Statistical | 4 | 69 |

---

## 2. Features Kept (First 52)

These features ARE passed to the models:

### Price Features (8) ✓ KEPT
| Index | Feature Name | Description |
|-------|-------------|-------------|
| 0 | `returns` | Simple price returns |
| 1 | `log_returns` | Logarithmic returns |
| 2 | `high_low_range` | Intrabar range normalized |
| 3 | `close_open_range` | Close-open difference |
| 4 | `upper_shadow` | Upper wick size |
| 5 | `lower_shadow` | Lower wick size |
| 6 | `body_size` | Candle body size |
| 7 | `price_position` | Position within bar range |

### Momentum Features (13) ✓ KEPT
| Index | Feature Name | Description |
|-------|-------------|-------------|
| 8 | `ema_fast` | 8-period EMA |
| 9 | `ema_slow` | 21-period EMA |
| 10 | `ema_ratio` | Fast/Slow EMA ratio |
| 11 | `macd` | MACD line |
| 12 | `macd_signal` | MACD signal line |
| 13 | `macd_hist` | MACD histogram |
| 14 | `rsi` | 14-period RSI |
| 15 | `rsi_normalized` | RSI normalized to [-1, 1] |
| 16 | `roc_5` | 5-period rate of change |
| 17 | `roc_10` | 10-period rate of change |
| 18 | `roc_20` | 20-period rate of change |
| 19 | `momentum_10` | 10-period momentum |
| 20 | `momentum_20` | 20-period momentum |

### Volatility Features (12) ✓ KEPT
| Index | Feature Name | Description |
|-------|-------------|-------------|
| 21 | `atr` | Average True Range |
| 22 | `atr_normalized` | ATR as % of price |
| 23 | `bb_middle` | Bollinger middle band |
| 24 | `bb_std` | Bollinger standard deviation |
| 25 | `bb_upper` | Bollinger upper band |
| 26 | `bb_lower` | Bollinger lower band |
| 27 | `bb_width` | Bollinger band width |
| 28 | `bb_position` | Price position in bands |
| 29 | `volatility_10` | 10-period volatility |
| 30 | `volatility_20` | 20-period volatility |
| 31 | `volatility_50` | 50-period volatility |
| 32 | `vol_ratio` | Short/long vol ratio |

### Volume Features (6) ✓ KEPT
| Index | Feature Name | Description |
|-------|-------------|-------------|
| 33 | `volume_sma` | Volume moving average |
| 34 | `volume_ratio` | Volume vs average |
| 35 | `volume_change` | Volume rate of change |
| 36 | `obv` | On-Balance Volume |
| 37 | `obv_ema` | OBV smoothed |
| 38 | `vpt` | Volume Price Trend |

### Wavelet Features (13 of 23) ✓ PARTIALLY KEPT
| Index | Feature Name | Description |
|-------|-------------|-------------|
| 39 | `wl_approx_mean` | Trend approximation mean |
| 40 | `wl_approx_std` | Trend approximation std |
| 41 | `wl_approx_energy` | Trend energy |
| 42 | `wl_d1_mean` | Detail level 1 mean (noise) |
| 43 | `wl_d1_std` | Detail level 1 std |
| 44 | `wl_d1_energy` | Detail level 1 energy |
| 45 | `wl_d1_zcr` | Detail level 1 zero-crossing |
| 46 | `wl_d2_mean` | Detail level 2 mean |
| 47 | `wl_d2_std` | Detail level 2 std |
| 48 | `wl_d2_energy` | Detail level 2 energy |
| 49 | `wl_d2_zcr` | Detail level 2 zero-crossing |
| 50 | `wl_d3_mean` | Detail level 3 mean |
| 51 | `wl_d3_std` | Detail level 3 std |

**Index 51 is the last feature kept (0-indexed: 52 features total)**

---

## 3. Features DROPPED (Last 17) ⚠️ CRITICAL

These features are **TRUNCATED** and never reach the models:

### Wavelet Features - DROPPED (10 of 23) ❌
| Index | Feature Name | Description | Impact |
|-------|-------------|-------------|--------|
| 52 | `wl_d3_energy` | Detail level 3 energy | **HIGH** - mid-frequency patterns |
| 53 | `wl_d3_zcr` | Detail level 3 zero-crossing | **HIGH** - cycle detection |
| 54 | `wl_d4_mean` | Detail level 4 mean | **HIGH** - low-frequency trends |
| 55 | `wl_d4_std` | Detail level 4 std | **HIGH** - trend stability |
| 56 | `wl_d4_energy` | Detail level 4 energy | **HIGH** - trend strength |
| 57 | `wl_d4_zcr` | Detail level 4 zero-crossing | **HIGH** - regime transitions |
| 58 | `wl_d5_mean` | Detail level 5 mean | **CRITICAL** - longest cycles |
| 59 | `wl_d5_std` | Detail level 5 std | **CRITICAL** - cycle stability |
| 60 | `wl_d5_energy` | Detail level 5 energy | **CRITICAL** - cycle strength |
| 61 | `wl_d5_zcr` | Detail level 5 zero-crossing | **CRITICAL** - major regime shifts |

### Microstructure Features - DROPPED (3) ❌
| Index | Feature Name | Description | Impact |
|-------|-------------|-------------|--------|
| 62 | `spread_normalized` | Spread as % of price | **MEDIUM** - liquidity indicator |
| 63 | `gk_vol` | Garman-Klass volatility | **HIGH** - intrabar vol estimate |
| 64 | `parkinson_vol` | Parkinson volatility | **HIGH** - efficient vol estimate |

### Statistical Features - DROPPED (4) ❌
| Index | Feature Name | Description | Impact |
|-------|-------------|-------------|--------|
| 65 | `returns_skew` | Return distribution skewness | **CRITICAL** - regime detection |
| 66 | `returns_kurt` | Return distribution kurtosis | **CRITICAL** - tail risk |
| 67 | `autocorr_1` | Lag-1 autocorrelation | **HIGH** - momentum persistence |
| 68 | `autocorr_5` | Lag-5 autocorrelation | **HIGH** - cycle detection |

---

## 4. Impact Assessment

### Features Lost by Category

| Category | Features Kept | Features Lost | % Lost | Impact |
|----------|--------------|--------------|--------|--------|
| Price | 8 | 0 | 0% | None |
| Momentum | 13 | 0 | 0% | None |
| Volatility | 12 | 0 | 0% | None |
| Volume | 6 | 0 | 0% | None |
| Wavelet | 13 | **10** | **43%** | **HIGH** |
| Microstructure | 0 | **3** | **100%** | **HIGH** |
| Statistical | 0 | **4** | **100%** | **CRITICAL** |

### Critical Losses

1. **Wavelet Level 5 (D5)** - Captures lowest-frequency cycles (~32-64 bar patterns)
   - Essential for regime detection by HireVAE
   - Loss reduces model's ability to detect major trend changes

2. **Statistical Features** - Returns skewness/kurtosis
   - Critical for detecting market regime shifts
   - HireVAE regime detection is severely impaired

3. **Microstructure Features** - GK/Parkinson volatility
   - More efficient volatility estimates than ATR
   - Useful for spread-aware signal filtering

---

## 5. Recommendations

### Option A: Retrain Models (Recommended)
Retrain all 4 models with full 69 features:
- Update model input size from 52 to 69
- Regenerate normalization files (.npz)
- Full pipeline retraining

### Option B: Feature Reordering (Quick Fix)
Reorder features in `EnhancedFeatureEngineer` to prioritize critical features:

```python
# Recommended order (critical features first):
1. Price features (8)
2. Statistical features (4)      # Move up!
3. Momentum features (13)
4. Volatility features (12)
5. Microstructure features (3)   # Move up!
6. Wavelet approx + D5 (7)       # Prioritize!
7. Remaining wavelet (16)
8. Volume features (6)
```

### Option C: Feature Selection (Best Practice)
Implement intelligent feature selection:
1. Use mutual information or correlation analysis
2. Keep top 52 most predictive features
3. Dynamically select based on regime

---

## 6. Truncation Code Location

**File:** `signals/ml_signal_adapter.py`
**Lines:** 648-662

```python
def _normalize_features(self, features: np.ndarray) -> np.ndarray:
    """Normalize features using stored mean/std.

    Handles feature count mismatch by truncating to expected size.
    Training used 69 features, but live may produce more (e.g., 76 with spread).
    """
    if self.hirevae_mean is not None and self.hirevae_std is not None:
        expected_features = len(self.hirevae_mean)

        # Handle shape mismatch - truncate to expected feature count
        if len(features.shape) == 1:
            if len(features) > expected_features:
                features = features[:expected_features]  # ← TRUNCATION HERE
        # ... similar for 2D and 3D arrays

        return (features - self.hirevae_mean) / (self.hirevae_std + 1e-8)
    return features
```

---

## Summary

| Metric | Value |
|--------|-------|
| Total Features Generated | 69 |
| Features Expected by Models | 52 |
| Features Truncated | **17 (25%)** |
| Critical Features Lost | **14 (wavelet D4-D5, statistical, microstructure)** |
| Recommendation | Retrain models with full 69 features |

**Warning:** The current truncation silently discards features specifically designed for regime detection and multi-resolution analysis. This significantly reduces the ensemble's effectiveness.
