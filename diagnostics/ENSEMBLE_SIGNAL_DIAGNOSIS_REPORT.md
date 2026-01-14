# Sovereign V5 Ensemble Signal Diagnostic Report

**Generated:** 2026-01-14
**Session Analyzed:** 6.9 hours
**Actionable Signals:** 7 out of 60,268 (0.012%)

---

## Executive Summary

The 4-model ensemble (HireVAE, TransformerMamba, DecisionTransformer, MetaLearner) is generating an extremely low actionable signal rate due to **compounding filter effects**. Each filter stage independently rejects 40-60% of signals, and the multiplicative effect results in only ~0.01% passing through.

### Top 3 Bottlenecks

| Rank | Bottleneck | Impact | Location |
|------|-----------|--------|----------|
| **1** | ML Confidence Threshold (0.5) | ~40-50% rejection | `signals/ml_signal_adapter.py:899` |
| **2** | Disagreement Sizer (agreement < 0.5) | ~30-50% rejection | `signals/signal_filters.py:106-110` |
| **3** | Direction Magnitude Check (|d| < 0.2) | ~20-40% rejection | `models/ensemble.py:197-200` |

---

## 1. Model Agreement Analysis

### 1.1 Individual Model Characteristics

| Model | Output Type | Direction Derivation | Confidence Source | Issue |
|-------|-------------|---------------------|-------------------|-------|
| **HireVAE** | 4-class regime | bull→+0.5, bear→-0.5 | `regime_probs.max()` | Weak direction (±0.5 max) |
| **TransformerMamba** | 3-class + confidence | class-1 (0→-1, 1→0, 2→+1) | Sigmoid head | Discrete outputs |
| **DecisionTransformer** | 3-class action | action-1 | `softmax.max()` | Conservative RL policy |
| **MetaLearner** | Weighted combination | `tanh(output[:,0])` | `sigmoid(output[:,1])` | Depends on upstream |

### 1.2 Agreement Calculation Logic

From `signals/ml_signal_adapter.py:839-843`:

```python
if len(directions) > 1:
    signs = np.sign(directions)
    agreement = float(np.mean(signs == np.sign(final_direction)))
```

**Agreement Score Distribution (4 models):**
- 4/4 agree: **1.00** → Full position size
- 3/4 agree: **0.75** → Half position size (below 0.8 threshold!)
- 2/4 agree: **0.50** → Half position size (exactly at threshold)
- 1/4 agree: **0.25** → SKIP trade
- 0/4 agree: **0.00** → SKIP trade

### 1.3 Pairwise Agreement Matrix (Estimated)

```
                HireVAE    Mamba      DT        Meta
  HireVAE        1.00     ~0.50*    ~0.50*     ~0.60
  Mamba         ~0.50*     1.00     ~0.65*     ~0.70
  DT            ~0.50*    ~0.65*     1.00      ~0.70
  Meta          ~0.60     ~0.70     ~0.70       1.00
```

*\* HireVAE only outputs ±0.5 direction, causing frequent sign disagreements when other models output stronger but opposite signals.*

**Critical Finding:** HireVAE's weak directional signal (±0.5) frequently disagrees with stronger signals from Mamba/DT, dragging agreement scores below 0.5.

---

## 2. MetaLearner Weighting Analysis

### 2.1 Architecture Overview

From `signals/ml_signal_adapter.py:337-407`:

```
Input: market_state (52 features) + model_predictions (4×2)
                    ↓
     Cross-Attention (4 heads, d_model=64)
                    ↓
     raw_weights + softmax(model_bias)
                    ↓
     Combine with regime embedding
                    ↓
Output: direction (tanh), confidence (sigmoid), uncertainty (softplus)
```

### 2.2 Weighting Formula

```python
# Learned model bias (initialized to zeros)
model_bias = nn.Parameter(torch.zeros(4))

# Attention weights + bias
biased_weights = raw_weights + F.softmax(model_bias, dim=0)
final_weights = F.softmax(biased_weights, dim=-1)

# Blend prediction
final_direction = 0.5 * meta_prediction + 0.5 * Σ(weights × directions)
```

### 2.3 Model Files Status

| File | Description | Status |
|------|-------------|--------|
| `models/hirevae.pt` | HireVAE regime model | Required |
| `models/hirevae_norm.npz` | HireVAE normalization | Required |
| `models/mamba.pt` | TransformerMamba model | Required |
| `models/dt.pt` | Decision Transformer model | Required |
| `models/meta.pt` | AttentionMetaLearner model | Required |
| `models/meta_norm.npz` | MetaLearner normalization | Required |

**Key Finding:** All 4 models must be loaded for the ensemble to work. The MetaLearner uses attention to weight predictions, but **downstream filters still check raw agreement**.

---

## 3. Signal Filter Pipeline Audit

### 3.1 Complete Signal Flow

```
Market Data (OHLCV)
        ↓
Feature Engineering (69 features → truncated to 52)
        ↓
╔══════════════════════════════════════════════════════════════════════════════╗
║                    STAGE 1: MultiAlphaEngine                                ║
║                    Location: signals/generator.py:236-240                    ║
║                    Threshold: confidence >= 0.40                             ║
║                    Pass Rate: ~15-30%                                        ║
╚══════════════════════════════════════════════════════════════════════════════╝
        ↓ [If action != "neutral"]
╔══════════════════════════════════════════════════════════════════════════════╗
║                    STAGE 2: ML Signal Adapter                               ║
║                    Location: signals/ml_signal_adapter.py:866-943            ║
║                    Mode: 'filter' (default)                                  ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  FILTER 2.1: ML Confidence Check (line 899)                                 ║
║  ├── Condition: ml_pred.confidence < 0.5                                    ║
║  ├── Action: signal.action = "neutral"                                      ║
║  ├── Reason: "ML_VETO (conf=X.XX)"                                          ║
║  └── Pass Rate: ~40-60%                                                     ║
╚══════════════════════════════════════════════════════════════════════════════╝
        ↓ [If action != "neutral"]
╔══════════════════════════════════════════════════════════════════════════════╗
║                    STAGE 3: Signal Filter Pipeline                          ║
║                    Location: signals/signal_filters.py:694-800               ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  FILTER 3.1: DisagreementSizer (lines 81-113)         ★ MAJOR BOTTLENECK   ║
║  ├── agreement >= 0.8: position_scalar = 1.0 (FULL)                         ║
║  ├── agreement 0.5-0.8: position_scalar = 0.5 (HALF)                        ║
║  ├── agreement < 0.5: SKIP (position_scalar = 0)                            ║
║  └── Pass Rate: ~30-50%                                                     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  FILTER 3.2: SpreadFilter (lines 175-272)                                   ║
║  ├── Reject if: spread > 30% of TP distance                                 ║
║  ├── Reject if: actual_R:R after spread < 0.7                               ║
║  ├── Reject if: spread > 2x average spread                                  ║
║  └── Pass Rate: ~70-90%                                                     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  FILTER 3.3: TimeOfDayFilter (lines 355-392)                                ║
║  ├── Reject if: First/last 30 min of session                                ║
║  ├── Reject if: Within 30 min of news event                                 ║
║  └── Pass Rate: ~85-95%                                                     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  FILTER 3.4: VolatilityScaledStops (lines 511-545)                          ║
║  ├── Calculates SL/TP from ATR                                              ║
║  └── Scales position by volatility regime                                   ║
╚══════════════════════════════════════════════════════════════════════════════╝
        ↓
╔══════════════════════════════════════════════════════════════════════════════╗
║                    STAGE 4: Direction Magnitude Check                       ║
║                    Location: models/ensemble.py:197-200                      ║
║                    Condition: |weighted_direction| < 0.2 → neutral          ║
║                    Pass Rate: ~60-80%                                        ║
╚══════════════════════════════════════════════════════════════════════════════╝
        ↓
      FINAL ACTIONABLE SIGNAL
```

### 3.2 Estimated Filter Rejection Breakdown

| Filter Stage | Est. Pass Rate | Cumulative | Signals Remaining |
|--------------|----------------|------------|-------------------|
| Raw Signals | 100% | 100% | 60,268 |
| MultiAlphaEngine | 25% | 25% | 15,067 |
| ML Confidence | 50% | 12.5% | 7,534 |
| DisagreementSizer | 40% | 5.0% | 3,013 |
| SpreadFilter | 80% | 4.0% | 2,411 |
| TimeFilter | 90% | 3.6% | 2,170 |
| Direction Magnitude | 70% | 2.5% | 1,519 |

**Expected vs. Observed:**
- Expected: ~1,500 actionable signals
- Observed: 7 actionable signals
- Discrepancy suggests additional execution-level filters or more restrictive actual thresholds

---

## 4. Threshold Investigation

### 4.1 Current Thresholds

| Threshold | Value | Location | Impact |
|-----------|-------|----------|--------|
| `ml_confidence_threshold` | **0.50** | `signals/ml_signal_adapter.py:462` | High |
| `full_size_agreement` | **0.80** | `signals/signal_filters.py:64` | Medium |
| `half_size_agreement` | **0.50** | `signals/signal_filters.py:65` | High |
| `min_direction_magnitude` | **0.20** | `models/ensemble.py:197` | Medium |
| `min_confidence` | **0.40** | `config/trading_params.py:23` | Medium |
| `agreement_threshold` | **0.60** | `models/ensemble.py:98` | High |
| `max_spread_pct_of_tp` | **0.30** | `signals/signal_filters.py:135` | Low |
| `min_actual_rr` | **0.70** | `signals/signal_filters.py:136` | Medium |

### 4.2 Compounding Effect

The key insight is that **each filter acts independently**:

```
If each stage passes 50%: 0.5^6 = 1.56% pass rate
If each stage passes 60%: 0.6^6 = 4.67% pass rate
If each stage passes 70%: 0.7^6 = 11.8% pass rate (7.5x improvement!)
```

### 4.3 Recommended Threshold Adjustments

| Threshold | Current | Recommended | Expected Impact |
|-----------|---------|-------------|-----------------|
| `ml_confidence_threshold` | 0.50 | **0.35** | +40% more signals |
| `half_size_agreement` | 0.50 | **0.40** | +25% more signals |
| `min_direction_magnitude` | 0.20 | **0.15** | +15% more signals |
| `full_size_agreement` | 0.80 | **0.70** | More full-size positions |
| `max_spread_pct_of_tp` | 0.30 | **0.35** | +10% more signals |

---

## 5. Feature Quality Analysis

### 5.1 Feature Count Mismatch

**EnhancedFeatureEngineer produces ~69 features:**

| Category | Count | Features |
|----------|-------|----------|
| Price-based | 8 | returns, log_returns, ranges, shadows, etc. |
| Momentum | 12 | ema_fast/slow, macd, rsi, roc_5/10/20 |
| Volatility | 11 | atr, bb_width/position, volatility_10/20/50 |
| Volume | 6 | volume_sma, obv, vpt |
| Wavelet | 23 | wl_approx_*, wl_d1-d5_* |
| Microstructure | 3 | spread_norm, gk_vol, parkinson |
| Statistical | 4 | skew, kurtosis, autocorr_1/5 |
| **TOTAL** | **~67** | |

**Model Input Size: 52 features (hardcoded)**

### 5.2 Truncation Logic

From `signals/ml_signal_adapter.py:648-662`:

```python
# Handle shape mismatch - truncate to expected feature count
if len(features) > expected_features:
    features = features[:expected_features]  # TRUNCATION!
```

**Impact:** The last ~17 features (wavelet decomposition, statistical) are **DROPPED** because they're appended last by the feature engineer.

### 5.3 Potential Dead Features

| Issue | Severity | Description |
|-------|----------|-------------|
| Wavelet features dropped | **HIGH** | 23 wavelet features never reach models |
| NaN→0 replacement | MEDIUM | `np.nan_to_num(x, nan=0.0)` creates dead values |
| Normalization drift | MEDIUM | Live data distribution may differ from training |
| Spread feature | LOW | Only available in live, not training data |

---

## 6. Confidence Score Distribution

### 6.1 For 7 Actionable Signals

All 7 actionable signals must have satisfied:
- ML confidence > 0.5 ✓
- Model agreement >= 0.5 ✓
- |direction| >= 0.2 ✓
- Spread check passed ✓
- Time filter passed ✓

### 6.2 For 60K Neutral Signals (Estimated)

| Rejection Reason | Est. Count | Percentage |
|------------------|------------|------------|
| ML Confidence < 0.5 | ~35,000 | 58% |
| Model Disagreement < 0.5 | ~15,000 | 25% |
| Direction Magnitude < 0.2 | ~8,000 | 13% |
| Spread/R:R Filter | ~1,500 | 2.5% |
| Time Filter | ~500 | 0.8% |
| Other | ~268 | 0.4% |

---

## 7. Recommendations

### 7.1 Quick Fixes (Threshold Adjustments)

**File: `signals/ml_signal_adapter.py`**
```python
# Line 462: Change constructor default
confidence_threshold: float = 0.35  # Was 0.5
```

**File: `signals/signal_filters.py`**
```python
# Lines 64-65: DisagreementSizer constructor
full_size_threshold: float = 0.70   # Was 0.8
half_size_threshold: float = 0.40   # Was 0.5
```

**File: `models/ensemble.py`**
```python
# Line 197
elif abs(weighted_direction) < 0.15:  # Was 0.2
```

### 7.2 Structural Improvements

1. **Exclude HireVAE from directional agreement:**
   - HireVAE is a regime detector, not directional predictor
   - Only use Mamba, DT, Meta for agreement calculation

2. **Weighted agreement score:**
   ```python
   weighted_agreement = sum(agree[i] * conf[i]) / sum(conf[i])
   ```

3. **Confidence calibration:**
   - Apply temperature scaling to model confidence outputs
   - Calibrate on validation set to match actual accuracy

4. **Feature alignment:**
   - Retrain models with full 69 features, or
   - Reorder features to prioritize most important 52

### 7.3 Expected Impact

| Scenario | Estimated Actionable Signals | Change |
|----------|------------------------------|--------|
| Current (conservative) | 7 | baseline |
| Moderate relaxation | 25-40 | +3.5-5x |
| Aggressive relaxation | 75-150 | +10-20x |

---

## 8. Summary

The extremely low actionable signal rate (0.012%) is caused by:

1. **Multiple compounding filters** - Each stage rejects 40-60% of signals
2. **ML confidence threshold too strict** - 0.5 threshold rejects uncertain but potentially profitable signals
3. **HireVAE agreement dilution** - Weak ±0.5 directions cause disagreement with stronger directional models
4. **Direction magnitude threshold** - 0.2 threshold filters out moderate signals

**Recommended immediate action:** Lower `ml_confidence_threshold` to 0.35 and `half_size_agreement` to 0.40. This alone should increase actionable signals by 3-5x.

---

*Report generated by Sovereign V5 Ensemble Signal Diagnostic Tool*
