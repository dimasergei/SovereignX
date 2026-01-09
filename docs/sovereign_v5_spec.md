# Sovereign V5 Trading System Specification

> **Version**: 5.0
> **Last Updated**: January 2026
> **Status**: Active Development

---

## 1. Philosophy & Design Goals

### Core Philosophy

**"The Lossless Principle"** - The market tells us what parameters to use; we don't impose them. Every trading parameter (periods, thresholds, stops, targets) is derived from market data observation through mathematical methods (entropy, spectral analysis, fractal dimension, Hurst exponent) rather than hardcoded magic numbers.

### Why "Sovereign"?

The system operates with full autonomy - self-calibrating, self-learning, and self-adapting. It makes independent trading decisions without human intervention while continuously improving from its own experience.

### Design Goals (Priority Order)

1. **Prop Firm Compatibility** - Stay within strict drawdown and rule limits
2. **Continuous Learning** - Online model improvement from every trade
3. **Maximum Feature Confluence** - Stack multiple weak edges into strong signals
4. **Fully Automated** - Hands-off operation 24/5
5. **Risk-Adjusted Returns** - Optimize Sharpe, not just raw returns
6. **Adaptive Parameters** - No stale hardcoded values

### Guiding Principles

- **Cut losers fast, let winners run** (2:1 R:R minimum)
- **Never fight the trend** (regime-aware trading)
- **Confluence compounds edge** (features must agree)
- **No trading during uncertainty** (news blackouts, dead sessions)
- **Diversify exposure** (correlation limits)

---

## 2. Architecture

### Technology Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.10+ |
| Platform | Windows (VPS) |
| Broker Interface | MetaTrader 5 (mt5 Python API) |
| Data Source | MT5 real-time feeds |
| Notifications | Telegram Bot API |

### Core Components

```
┌─────────────────────────────────────────────────────────────────┐
│                     SOVEREIGN V5 ARCHITECTURE                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐       │
│  │   Market     │    │    Signal    │    │   Feature    │       │
│  │  Calibrator  │───▶│  Generator   │◀───│  Engineers   │       │
│  │  (Lossless)  │    │ (Multi-Alpha)│    │              │       │
│  └──────────────┘    └──────┬───────┘    └──────────────┘       │
│                             │                                    │
│                             ▼                                    │
│  ┌──────────────────────────────────────────────────────┐       │
│  │              CONFLUENCE PIPELINE                      │       │
│  │  Forex Alt Data → Regime → Correlation → Order Flow  │       │
│  │              → Signal Filters → Kelly Sizing          │       │
│  └──────────────────────────┬───────────────────────────┘       │
│                             │                                    │
│                             ▼                                    │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐       │
│  │    Live      │    │    Paper     │    │  Continuous  │       │
│  │   Executor   │    │   Executor   │    │   Learner    │       │
│  └──────────────┘    └──────────────┘    └──────────────┘       │
│         │                   │                   ▲                │
│         └───────────────────┴───────────────────┘                │
│                    (Trade Outcomes)                              │
└─────────────────────────────────────────────────────────────────┘
```

### State Management

- **Positions**: Tracked in `LiveExecutor` with full state (entry, SL, TP, trail)
- **Experience Buffer**: Rolling 20,000 trade history for learning
- **Calibration Cache**: Per-symbol calibration results (2-hour TTL)
- **Entry States**: Feature snapshots at trade open for learning feedback

### Directory Structure

```
sovereign-v5/
├── scripts/
│   ├── start_live_trading.py      # Main live trading runner
│   └── start_paper_trading.py     # Paper trading runner
├── core/
│   ├── live_executor.py           # Live trade execution + compliance
│   ├── paper_executor.py          # Paper trade simulation
│   ├── position_sizer.py          # Kelly + compliance sizing
│   ├── continuous_learner.py      # Online model updates
│   ├── experience_buffer.py       # Trade history storage
│   ├── news_calendar.py           # Economic event blackouts
│   ├── market_simulation.py       # Realistic paper fills
│   ├── online_learning_safeguards.py  # Overfitting protection
│   ├── lossless/
│   │   ├── calibrator.py          # Parameter derivation
│   │   ├── entropy.py             # Market entropy calculations
│   │   ├── spectral.py            # Cycle detection
│   │   ├── fractal.py             # Fractal dimension
│   │   └── hurst.py               # Hurst exponent
│   ├── risk/
│   │   └── correlation_manager.py # Portfolio correlation
│   └── compliance/
│       ├── gft_compliance.py      # GFT rule enforcement
│       └── the5ers_compliance.py  # The5ers rule enforcement
├── signals/
│   ├── generator.py               # Multi-Alpha Signal Generator
│   ├── ml_signal_adapter.py       # ML filtering layer
│   ├── signal_filters.py          # Quality gates
│   └── microstructure/
│       └── order_flow.py          # Liquidity analysis
├── strategies/
│   └── multi_alpha_engine.py      # 4-strategy ensemble
├── models/
│   ├── regime/
│   │   └── volatility_regime.py   # Regime detection
│   └── ml/                        # Trained ML models
├── data/
│   ├── paper_fetcher.py           # OHLCV data fetching
│   ├── cross_asset.py             # Inter-market features
│   └── external/
│       └── forex_alternative.py   # COT, carry, sentiment
├── config/
│   ├── gft_account_1.py           # GFT account 1 credentials
│   ├── gft_account_2.py           # GFT account 2 credentials
│   ├── gft_account_3.py           # GFT account 3 credentials
│   ├── the5ers_account.py         # The5ers credentials
│   └── demo_account.py            # Forex.com demo credentials
├── monitoring/
│   └── telegram_bot.py            # Telegram notifications
└── storage/
    ├── experiences/               # Trade history JSON
    └── models/                    # Saved ML models
```

---

## 3. Signal Generation

### Multi-Alpha Engine (4 Strategies)

| Strategy | Logic | Timeframe | Best Regime |
|----------|-------|-----------|-------------|
| **Trend Following** | EMA crossover + momentum | H4/M15 | Trending |
| **Mean Reversion** | Bollinger + RSI extremes | M15 | Ranging |
| **Breakout** | ATR expansion + volume | M15 | Pre-trend |
| **Lead-Lag** | Cross-pair correlation | M15 | All |

### Signal Flow

```
1. Get M15 OHLCV (200 bars)
2. Run all 4 strategies independently
3. Combine signals (weighted by regime fit)
4. Apply ML Signal Adapter (filter mode)
   - ML veto threshold: 0.45
   - Only filters OUT bad signals, doesn't require confirmation
5. Return TradingSignal with:
   - action: 'long' | 'short' | 'neutral'
   - confidence: 0.45 - 0.95
   - strategies_agreeing: list of confirming strategies
   - atr: current ATR value
```

### ML Models

| Model | Purpose | Input Features |
|-------|---------|----------------|
| LSTM | Sequence prediction | 50-bar feature windows |
| Transformer | Attention-based filtering | Enhanced wavelet features |
| Ensemble Meta | Strategy weighting | Strategy outputs + regime |

### Feature Engineering

**Basic Features:**
- Log returns
- ATR volatility (normalized)
- RSI momentum
- Trend strength (price vs SMA)
- Volume change

**Enhanced Features (Wavelet):**
- Multi-scale decomposition
- Noise-filtered trends
- Cycle extraction

**Alternative Data:**
- COT net positioning (contrarian)
- Interest rate differentials (carry)
- VIX risk sentiment

---

## 4. Risk Management

### Position Sizing

```python
# Kelly Criterion with half-Kelly safety
kelly_fraction = (win_rate * avg_win - (1 - win_rate) * avg_loss) / avg_win
position_size = kelly_fraction * 0.5 * account_equity

# Capped by:
# - Max 2% risk per trade
# - Max 70% portfolio concentration
# - Correlation limits (85% max)
```

### Stop Loss / Take Profit

| Parameter | Default | Calibrated |
|-----------|---------|------------|
| Stop Loss | 1.0 × ATR | Derived from fractal dimension |
| Take Profit | 2.0 × ATR | Derived from mean reversion halflife |
| R:R Ratio | 2:1 minimum | Adaptive based on regime |

### Drawdown Limits

**Guardian System (DISABLED - risk managed at signal level):**

| Account | Daily DD Limit | Total DD Limit | Floating Loss |
|---------|---------------|----------------|---------------|
| GFT | 3.0% | 6.0% (trailing) | 2.0% |
| THE5ERS | 5.0% | 10.0% (absolute) | 10.0% |

### Kill Conditions

1. **News Blackout**: No trades ±5 min (GFT) or ±2 min (THE5ERS) around high-impact news
2. **Session Filter**: No trades during dead zones (12 PM - 7 PM EST)
3. **Regime Veto**: No trades in `ranging_volatile` regime
4. **Correlation Block**: Skip if same currency in 3+ open positions

---

## 5. Universe

### Trading Symbols (Forex Only)

```python
FOREX_SYMBOLS = [
    'EURUSD.',   # Most liquid, tightest spreads
    'GBPUSD.',   # Good volatility
    'USDJPY.',   # Session mover
    'GBPJPY.',   # Biggest mover (high volatility)
    'AUDUSD.',   # Commodity currency
    'USDCAD.',   # Oil correlated
    'USDCHF.',   # Safe haven
    'EURJPY.',   # Cross with good moves
    'EURGBP.',   # European cross
    'NZDUSD.',   # Carry trade candidate
]
```

### Symbol Formatting

| Account | Format | Example |
|---------|--------|---------|
| GFT | `.x` suffix | `EURUSD.x` |
| THE5ERS | No suffix | `EURUSD` |
| DEMO (Forex.com) | `.` suffix | `EURUSD.` |

### Selection Criteria

1. **Liquidity**: Major and minor pairs only (no exotics)
2. **Leverage**: Forex gets max leverage (30:1) from prop firms
3. **Spread**: Tightest spreads during active sessions
4. **Volatility**: Sufficient ATR for meaningful moves

---

## 6. Execution

### Order Types

| Type | Usage |
|------|-------|
| Market Order | Primary (immediate fill) |
| Stop Loss | Always set at entry |
| Take Profit | Always set at entry |
| Trailing Stop | Dynamic adjustment (paper only currently) |

### Execution Flow

```
1. Signal generated with confidence > 0.45
2. Check all confluence gates (regime, correlation, order flow, filters)
3. Calculate position size (Kelly + compliance)
4. Validate minimum stop distance (broker requirement)
5. Execute via MT5 API
6. Store entry state for continuous learning
7. Monitor position (250ms tick updates)
8. On close: record trade outcome for learning
```

### Fill Simulation (Paper Trading)

| Feature | Implementation |
|---------|----------------|
| Dynamic Spreads | Session + volatility based |
| Slippage | Gaussian distribution, size-dependent |
| Partial Fills | Probability-based for large orders |
| Requotes | Random occurrence during high volatility |

---

## 7. Performance Metrics

*[To be filled with live trading results]*

| Metric | Target | Actual |
|--------|--------|--------|
| Win Rate | > 45% | |
| Profit Factor | > 1.5 | |
| Sharpe Ratio | > 1.0 | |
| Max Drawdown | < 5% | |
| Avg Trade Duration | 2-8 hours | |
| Trades per Day | 2-5 | |
| Monthly Return | 5-10% | |

---

## 8. Current Status

### Development Stage

**Phase**: Live Testing with Real Capital

| Milestone | Status |
|-----------|--------|
| Core architecture | ✅ Complete |
| ML signal generation | ✅ Complete |
| Market calibrators | ✅ Wired |
| Continuous learning | ✅ Active |
| Online safeguards | ✅ Connected |
| Prop firm compliance | ✅ Integrated |
| Live trading | ✅ Running |

### Known Issues

1. **Cross-asset engineer unused** - Initialized but not wired (not needed for forex-only)
2. **Market calibrators** - Untested with live calibration (monitoring needed)
3. **Async forex alt data** - May add 100ms latency per symbol

### Next Steps

1. Monitor first 50 trades for ML learning trigger
2. Validate calibrated SL/TP multipliers improve performance
3. Consider adding trailing stops to live execution
4. Backtest with new tuned parameters
5. Scale up position sizes after 100+ trade validation

---

## 9. Prop Firm Compatibility

### Active Accounts

| Account | Firm | Balance | Leverage | Status |
|---------|------|---------|----------|--------|
| GFT_1 | GFT | $10,000 | 30:1 | Active |
| GFT_2 | GFT | $10,000 | 30:1 | Active |
| GFT_3 | GFT | $10,000 | 30:1 | Active |
| THE5ERS_1 | The5ers | $20,000 | 30:1 | Disabled (breached) |
| DEMO_1 | Forex.com | $10,000 | 30:1 | Testing |

### GFT Rules Compliance

| Rule | Limit | Implementation |
|------|-------|----------------|
| Daily Drawdown | 3% | Tracked (guardian disabled) |
| Total Drawdown | 6% (trailing) | Tracked (guardian disabled) |
| Floating Loss | 2% | Tracked (guardian disabled) |
| Min Trade Duration | **120 seconds** | ✅ ENFORCED |
| Daily Profit Cap | $3,000 | Monitored |
| News Trading | ±5 min blackout | ✅ ENFORCED |

### The5ers Rules Compliance

| Rule | Limit | Implementation |
|------|-------|----------------|
| Daily Drawdown | 5% | Tracked |
| Total Drawdown | 10% (absolute) | Tracked |
| News Trading | ±2 min blackout | ✅ ENFORCED |
| Weekend Holding | Allowed | N/A |

### Demo Account (Forex.com Canada)

```python
MT5_LOGIN = 22127300
MT5_SERVER = "FOREX.comCA-Demo 531"
MT5_PATH = r"C:\Program Files\MetaTrader 5\terminal64.exe"
```

---

## Appendix: Configuration Reference

### Tuned Parameters (Maximum Performance)

```python
# Timing
SIGNAL_COOLDOWN_SECONDS = 60      # 1 min between signals
RACE_CONDITION_SECONDS = 120      # 2 min duplicate prevention
CALIBRATION_INTERVAL = 7200       # 2 hours
LEARNING_UPDATE_INTERVAL = 7200   # 2 hours

# Signal Generator
ml_mode = 'filter'                # ML only vetoes bad signals
min_confidence = 0.45             # Entry threshold (balanced)
ml_confidence_threshold = 0.45    # ML veto threshold

# Correlation
lookback_periods = 40             # Faster reaction
correlation_limit = 0.85          # Allow more positions
max_concentration = 0.70          # More aggressive

# Order Flow
buffer_size = 500                 # Faster reaction
adverse_threshold = 0.75          # Less filtering

# Learning
experience_buffer_size = 20000    # More history
min_experiences_for_update = 50   # Faster learning
```

---

*Document generated from codebase analysis. For questions, contact system maintainer.*
