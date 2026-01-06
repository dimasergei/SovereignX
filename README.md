# SOVEREIGN V5 - Multi-Account Prop Firm Trading System

## System Blueprint

**Version:** 5.2
**Author:** Sovereign Trading Systems
**Last Updated:** January 2026

A production-grade autonomous trading system for managing multiple prop firm accounts with institutional-grade risk management, compliance enforcement, and ML-driven signal generation.

---

## Table of Contents

1. [System Overview](#system-overview)
2. [Architecture](#architecture)
3. [ML Pipeline](#ml-pipeline)
4. [Market Hours & Signal Management](#market-hours--signal-management)
5. [Prop Firm Compliance](#prop-firm-compliance)
6. [Trading Strategy](#trading-strategy)
7. [Paper Trading](#paper-trading)
8. [Live Deployment](#live-deployment)
9. [Module Reference](#module-reference)
10. [Configuration](#configuration)
11. [Telegram Integration](#telegram-integration)
12. [Troubleshooting](#troubleshooting)

---

## System Overview

### What It Does

Sovereign V5 autonomously trades a portfolio of elite symbols across multiple prop firm accounts, including cryptocurrency for 24/7 coverage:

| Symbol | Type | Why Selected | Trading Hours |
|--------|------|--------------|---------------|
| XAUUSD | Gold | High volatility, strong trends | Sun 5pm - Fri 5pm ET |
| XAGUSD | Silver | Correlated hedge, mean-reversion | Sun 5pm - Fri 5pm ET |
| NAS100 | Index | Tech momentum, clean technicals | 9:30am - 4pm ET |
| UK100 | Index | European session coverage | 3am - 11:30am ET |
| SPX500 | Index | US session, high liquidity | 9:30am - 4pm ET |
| EURUSD | Forex | Most liquid pair, tight spreads | Sun 5pm - Fri 5pm ET |
| BTCUSD | Crypto | 24/7 trading, weekend coverage | **Always Open** |
| ETHUSD | Crypto | 24/7 trading, weekend coverage | **Always Open** |

### Account Structure

| Account | Firm | Size | Daily DD | Total DD | Special Rules |
|---------|------|------|----------|----------|---------------|
| GFT_1 | GFT Instant GOAT | $10,000 | 3% | 6% trailing | 2% floating loss = instant closure |
| GFT_2 | GFT Instant GOAT | $10,000 | 3% | 6% trailing | 2-min minimum trade duration |
| GFT_3 | GFT Instant GOAT | $10,000 | 3% | 6% trailing | 15% consistency rule |
| THE5ERS_1 | The5ers High Stakes | $5,000 | 5% | 10% static | Crypto 24/7 trading enabled |

**Total Capital Under Management:** $35,000

### Projected Performance

Based on backtesting the Elite portfolio:
- **Annual Return:** +67.37%
- **Sharpe Ratio:** 2.14
- **Max Drawdown:** 4.8%
- **Win Rate:** 58%

---

## Architecture

```
sovereign-v5/
├── bots/                      # Trading bot implementations
│   ├── base_bot.py           # Base class for all bots
│   ├── gft_bot.py            # GFT live trading bot
│   └── the5ers_bot.py        # The5ers live trading bot
│
├── config/                    # Account configurations
│   ├── gft_account_1.py      # GFT Account 1 settings
│   ├── gft_account_2.py      # GFT Account 2 settings
│   ├── gft_account_3.py      # GFT Account 3 settings
│   └── the5ers_account.py    # The5ers settings
│
├── core/                      # Core trading infrastructure
│   ├── mt5_connector.py      # MT5 connection management
│   ├── execution.py          # Smart order execution
│   ├── paper_executor.py     # Paper trading simulation
│   ├── position_sizer.py     # Kelly-based position sizing
│   ├── market_hours.py       # Market hours detection (NEW)
│   ├── news_calendar.py      # Economic event tracking
│   ├── risk_engine.py        # Risk validation engine
│   ├── continuous_learner.py # Background ML updates (NEW)
│   ├── experience_buffer.py  # Trade experience storage (NEW)
│   ├── model_safeguards.py   # ML model validation (NEW)
│   ├── compliance/
│   │   ├── gft_compliance.py     # GFT rule enforcement
│   │   └── the5ers_compliance.py # The5ers rule enforcement
│   └── lossless/             # Market-derived parameters
│       ├── calibrator.py     # Parameter derivation
│       ├── spectral.py       # FFT cycle detection
│       ├── hurst.py          # Trend/mean-reversion detection
│       └── entropy.py        # Market randomness analysis
│
├── data/                      # Data management
│   ├── mt5_fetcher.py        # Real-time MT5 data
│   ├── paper_fetcher.py      # Paper trading data
│   ├── feature_engineer.py   # Technical indicator calculation
│   └── external/             # External data sources
│
├── signals/                   # Signal generation
│   ├── generator.py          # Main signal generator
│   ├── ml_signal_adapter.py  # ML model ensemble (NEW)
│   ├── trend_filter.py       # Trend direction filter
│   ├── quality.py            # Signal quality scoring
│   ├── confluence/
│   │   └── multi_timeframe.py
│   └── microstructure/       # Order flow analysis
│       ├── order_flow.py
│       ├── vpin.py
│       └── trade_imbalance.py
│
├── models/                    # ML models
│   ├── base.py               # Base model interface
│   ├── ensemble_attention.py # Attention-based meta-learner
│   ├── regime/
│   │   ├── hirevae.py        # HireVAE regime detection
│   │   └── volatility_regime.py
│   ├── temporal/
│   │   ├── mamba_financial.py # Mamba selective state space
│   │   ├── nbeats.py          # N-BEATS forecasting
│   │   └── tcn.py             # Temporal CNN
│   ├── reinforcement/
│   │   └── decision_transformer.py # Decision Transformer
│   └── pretraining/
│       └── masked_autoencoder.py   # MAE pre-training
│
├── scripts/                   # Utility scripts
│   ├── train_models.py       # ML training pipeline (NEW)
│   ├── validate_bot.py       # Integration testing (NEW)
│   ├── start_paper_trading.py
│   ├── view_status.py
│   └── run_backtest.py
│
├── storage/                   # Persistent storage
│   ├── state/                # Account state files (JSON)
│   ├── models/               # Saved ML models
│   │   ├── pretrain/         # MAE pre-trained weights
│   │   ├── hirevae/          # HireVAE regime models
│   │   ├── mamba/            # Mamba temporal models
│   │   ├── decision_transformer/  # DT models
│   │   └── meta_learner/     # Ensemble weights
│   └── logs/                 # Log files
│
├── monitoring/                # System monitoring
│   ├── telegram_bot.py       # Telegram notifications
│   └── health/               # Health checks
│
├── tests/                     # Test suite
│   ├── unit/
│   ├── integration/
│   └── stress/
│
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

---

## ML Pipeline

### Overview

Sovereign V5 uses a cutting-edge ML ensemble for signal generation with **69 engineered features**:

| Model | Type | Purpose | Output |
|-------|------|---------|--------|
| **HireVAE** | Regime Detection | Hierarchical VAE for market states | Regime (bull/bear/sideways) |
| **Mamba** | Temporal | Selective State Space Model (O(n) complexity) | Direction + Confidence |
| **Decision Transformer** | Reinforcement | Trajectory-based action prediction | Buy/Sell/Hold |
| **Meta-Learner** | Ensemble | Attention-weighted model combination | Final Signal |

> **Note:** Mamba replaces LSTM/Transformer with linear complexity and better noise filtering. HireVAE replaces HMM with learned hierarchical representations.

### Feature Engineering

The system uses `data/enhanced_feature_engineer.py` with wavelet decomposition:

| Feature Group | Count | Description |
|---------------|-------|-------------|
| Technical Indicators | 35 | MACD, RSI, Bollinger, ATR, etc. |
| Wavelet Decomposition | 30 | 5-level db4 wavelet (6 features × 5 levels) |
| Statistical Features | 4 | Skew, kurtosis, Hurst proxy, entropy |
| **Total** | **69** | Full feature vector for ML models |

**Wavelet Configuration:**
- Wavelet: `db4` (Daubechies 4)
- Levels: `5` (produces 30 features)
- Minimum bars: `256` (clean decomposition without boundary effects)
- Bars fetched: `256` per symbol

### Training Models

```bash
# Train all cutting-edge models (recommended)
python scripts/train_cutting_edge.py

# Skip pre-training if MAE already exists
python scripts/train_cutting_edge.py --skip-pretrain

# Skip models that already exist
python scripts/train_cutting_edge.py --skip-existing

# Fast training (10 epochs for testing)
python scripts/train_cutting_edge.py --fast

# Train for specific symbols
python scripts/train_cutting_edge.py --symbols XAUUSD,EURUSD
```

**Training Order (handled automatically):**
1. MAE (pre-training) - learns general representations
2. HireVAE (regime) - market state classification
3. Mamba (temporal) - direction prediction
4. Decision Transformer - action optimization
5. Meta-Learner - combines all predictions

### Model Storage

Trained models are saved to `storage/models/`:

```
storage/models/
├── pretrain/
│   └── mae_encoder.pt           # Masked Autoencoder (pre-trained weights)
├── hirevae/
│   └── hirevae_regime.pt        # HireVAE regime detector
├── mamba/
│   └── mamba_financial.pt       # Mamba temporal model
├── decision_transformer/
│   └── dt_trader.pt             # Decision Transformer
└── meta_learner/
    └── attention_ensemble.pt    # Meta-learner ensemble
```

### ML Signal Adapter

The `signals/ml_signal_adapter.py` bridges ML predictions to trading signals:

```python
# Operating modes
adapter = MLSignalAdapter(mode='filter')    # ML filters rule-based signals
adapter = MLSignalAdapter(mode='confirm')   # Require ML + rules agreement
adapter = MLSignalAdapter(mode='replace')   # Full ML-driven signals

# Check model status
status = adapter.get_model_status()
# {'models_loaded': True, 'hirevae_loaded': True, 'mamba_loaded': True,
#  'decision_transformer_loaded': True, 'meta_learner_loaded': True}
```

### Meta-Learner Ensemble

The Meta-Learner uses attention-weighted combination of model predictions:

```
Attention Weights = Softmax(Linear([regime_pred, mamba_pred, dt_pred]))
Final Signal = Sum(weight_i * prediction_i)

Decision Transformer Action Mapping:
- 0 (HOLD) -> direction=0.0, confidence=0.3
- 1 (BUY)  -> direction=1.0, confidence=0.7
- 2 (SELL) -> direction=-1.0, confidence=0.7
```

### Continuous Learning

The system can continuously improve models from live trading:

```python
# core/continuous_learner.py
learner = ContinuousLearner(
    experience_buffer=buffer,
    min_experiences_for_update=100,  # Min trades before update
    update_interval_hours=4.0,       # Time-based updates
    min_improvement_threshold=0.01   # Required improvement
)

# Runs in background thread
learner.start()
```

---

## Market Hours & Signal Management

### Market Hours Detection

The system automatically detects market hours via `core/market_hours.py`:

```python
from core.market_hours import is_market_open

# Forex: Sunday 5pm ET to Friday 5pm ET
is_market_open('XAUUSD')  # True during forex hours

# Indices: Exchange-specific hours
is_market_open('NAS100')  # True 9:30am-4pm ET weekdays

# Crypto: Always open (24/7)
is_market_open('BTCUSD')  # Always True
is_market_open('ETHUSD')  # Always True
```

**Market Hours by Asset:**

| Asset Type | Open | Close | Notes |
|------------|------|-------|-------|
| Forex (XAUUSD, EURUSD) | Sunday 5pm ET | Friday 5pm ET | Continuous |
| US Indices (NAS100, SPX500) | 9:30am ET | 4:00pm ET | Weekdays |
| UK Index (UK100) | 3:00am ET | 11:30am ET | London hours |
| Crypto (BTCUSD, ETHUSD) | 24/7 | 24/7 | Never closes |

### Signal Deduplication

Prevents duplicate Telegram alerts within 1 hour:

```python
# In gft_bot.py / the5ers_bot.py
self._last_signals = {}  # {symbol: (direction, timestamp)}

# Before alerting:
if symbol in self._last_signals:
    last_dir, last_time = self._last_signals[symbol]
    if last_dir == signal.direction and (now - last_time) < timedelta(hours=1):
        continue  # Skip duplicate alert
```

This prevents notification spam when the same signal repeats.

---

## Prop Firm Compliance

### GFT Instant GOAT Rules (2026)

| Rule | Limit | Guardian | Action if Breached |
|------|-------|----------|-------------------|
| **Daily Loss** | 3% | 2.5% | Stop trading for day |
| **Total Drawdown** | 6% (trailing) | 5% | Stop all trading |
| **Floating Loss** | 2% combined | 1.8% | **INSTANT ACCOUNT CLOSURE** |
| **Trade Duration** | 2 minutes minimum | - | Profits deducted if <2min |
| **Risk Per Trade** | 2% per instrument | 1.5% | Block trade |
| **Consistency** | No day >15% of profits | - | Blocks payout only |
| **Inactivity** | 30 days | 25 days | Account closure |

**CRITICAL:** The 2% floating loss rule causes INSTANT account termination.

### The5ers High Stakes Rules

| Rule | Limit | Guardian | Notes |
|------|-------|----------|-------|
| **Daily Loss** | 5% | 4% | From previous day's max equity |
| **Total Drawdown** | 10% (STATIC) | 8% | Measured from initial balance |
| **Floating Loss** | No limit | - | More flexible than GFT |
| **News Blackout** | +/- 2 minutes | - | All execution blocked |

### Compliance Architecture

```
Trade Signal
    |
    v
+-------------------------+
| Pre-Trade Compliance    |
| - Check daily DD        |
| - Check total DD        |
| - Check position limit  |
| - Check risk per trade  |
| - Check news blackout   |
| - Check market hours    | <- NEW
+-------------------------+
    | PASS
    v
+-------------------------+
| Position Open           |
+-------------------------+
    |
    v
+-------------------------+
| Real-Time Monitoring    |
| - Floating loss check   | <- Every tick (GFT critical!)
| - Daily DD tracking     |
| - Guardian triggers     |
+-------------------------+
    |
    v
+-------------------------+
| Position Close          |
| - Check 2-min duration  |
| - Update P&L tracking   |
| - Signal deduplication  | <- NEW
+-------------------------+
```

---

## Trading Strategy

### Signal Generation

The system uses a multi-model ensemble approach:

1. **Trend Following** - Momentum-based entries on confirmed trends
2. **Mean Reversion** - Counter-trend entries at statistical extremes
3. **Regime Detection** - HireVAE-based market state classification
4. **Temporal Prediction** - Mamba selective state space model
5. **Reinforcement Learning** - Decision Transformer action optimization
6. **Order Flow Analysis** - VPIN and trade imbalance signals

### Entry Conditions

```
Signal Generated When:
1. Confidence >= 0.60 (60%)
2. Trend filter aligned OR mean-reversion extreme
3. ML ensemble agrees (filter/confirm mode)
4. Market is OPEN for symbol
5. No existing position in symbol
6. Within position limit (max 3)
7. Passes all compliance checks
8. Not a duplicate signal (1-hour cooldown)
```

### Stop Loss & Take Profit

All stops/targets are ATR-based:

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Stop Loss | 2.5 ATR | Wide enough to avoid noise |
| Take Profit | 5.0 ATR | 2:1 reward-to-risk |
| Min Confidence | 0.60 | Only high-quality signals |
| Signal Cooldown | 5 minutes | Prevent flip-flopping |

### Position Sizing

Uses modified Kelly Criterion:

```
Base Kelly = (Win Rate * Avg Win / Avg Loss - Loss Rate) / (Avg Win / Avg Loss)
Actual Size = Base Kelly * 0.25 * Risk Scalar

Risk Scalar:
- DD < 50% of guardian -> 1.0 (full risk)
- DD 50-100% of guardian -> Linear reduction to 0.25
- DD >= guardian -> 0.0 (no new trades)
```

---

## Paper Trading

### Quick Start

```cmd
# 1. Ensure MT5 is running and logged in

# 2. Train ML models (first time only)
python scripts/train_models.py --all

# 3. Delete old state (fresh start)
del storage\state\*.json

# 4. Validate setup
python scripts/validate_bot.py

# 5. Start paper trading
python scripts/start_paper_trading.py
```

### What Paper Trading Does

- Connects to MT5 for **real market data**
- Loads cutting-edge ML models (HireVAE, Mamba, Decision Transformer, Meta-Learner)
- Uses 69 engineered features with 5-level wavelet decomposition
- Detects market hours per symbol
- Simulates trades locally (no real orders)
- Deduplicates signals (1-hour cooldown)
- Tracks P&L in `storage/state/*.json`
- **Periodic state persistence** (5-minute interval) to prevent data loss on crash
- Sends Telegram notifications

### Validation Script

Run integration tests before paper trading:

```bash
python scripts/validate_bot.py
```

This validates:
- All imports work
- Dataclasses are properly defined
- ML models can load
- Signal generation works
- Bot instantiation succeeds

### Monitoring Paper Trading

**Telegram Commands:**
- `/status` - Account balances and P&L
- `/positions` - Open positions
- `/trades` - Recent trade history
- `/help` - All commands

**Log Output:**
```
ML models loaded: 4 available
[BTCUSD.x] Market open (crypto 24/7)
[NAS100.x] Market closed, skipping
PAPER SIGNAL: LONG BTCUSD.x (conf: 0.72, regime: bull_quiet)
[BTCUSD.x] Duplicate signal within 1 hour, skipping alert
```

---

## Live Deployment

### Pre-Deployment Checklist

```
[ ] ML models trained (scripts/train_models.py --all)
[ ] Validation passes (scripts/validate_bot.py)
[ ] Paper trading profitable for 2+ weeks
[ ] All compliance rules verified
[ ] MT5 credentials tested
[ ] Telegram notifications working
[ ] VPS has auto-restart configured
```

### Starting Live Trading

**Single Account:**
```cmd
python bots/gft_bot.py --config config/gft_account_1.py
```

**With Paper Mode First:**
```cmd
python bots/gft_bot.py --config config/gft_account_1.py --paper
```

**All Accounts (parallel):**
```cmd
python run_all_accounts.py
```

### Dependencies

Install all required packages:

```bash
pip install -r requirements.txt

# Core dependencies
pip install MetaTrader5        # MT5 connection (Windows only)
pip install numpy pandas       # Data processing
pip install scikit-learn       # ML utilities
pip install torch              # PyTorch (Mamba, HireVAE, Decision Transformer)
pip install einops             # Tensor operations for Mamba
pip install python-telegram-bot  # Telegram notifications
pip install pytz               # Timezone handling
```

---

## Module Reference

### Core Modules

| Module | Purpose |
|--------|---------|
| `core/mt5_connector.py` | Thread-safe MT5 connection with auto-reconnect |
| `core/execution.py` | Smart order execution (MARKET/TWAP/ICEBERG) |
| `core/paper_executor.py` | Paper trading simulation engine |
| `core/position_sizer.py` | Kelly criterion position sizing |
| `core/market_hours.py` | **NEW** Market hours detection |
| `core/continuous_learner.py` | **NEW** Background ML updates |
| `core/experience_buffer.py` | **NEW** Trade experience storage |
| `core/news_calendar.py` | Economic event calendar |
| `core/risk_engine.py` | Pre-trade risk validation |

### Signal Modules

| Module | Purpose |
|--------|---------|
| `signals/generator.py` | Main signal generation logic |
| `signals/ml_signal_adapter.py` | **NEW** 4-model ML ensemble |
| `signals/trend_filter.py` | Trend direction classification |
| `signals/quality.py` | Signal quality scoring |

### Model Modules

| Module | Purpose |
|--------|---------|
| `models/ensemble_attention.py` | Attention-based meta-learner ensemble |
| `models/regime/hirevae.py` | HireVAE hierarchical regime detection |
| `models/temporal/mamba_financial.py` | Mamba selective state space model |
| `models/reinforcement/decision_transformer.py` | Decision Transformer for action prediction |
| `models/pretraining/masked_autoencoder.py` | MAE for self-supervised pre-training |

---

## Configuration

### Account Config Files

```python
# config/gft_account_1.py

# MT5 Credentials
MT5_LOGIN = 314329147
MT5_PASSWORD = "your_password"
MT5_SERVER = "GoatFunded-Server"
MT5_PATH = r"C:\Program Files\MetaTrader 5\terminal64.exe"

# Account Settings
ACCOUNT_NAME = "GFT_10K_1"
ACCOUNT_SIZE = 10000

# Telegram
TELEGRAM_TOKEN = "your_bot_token"
TELEGRAM_CHAT_IDS = [your_chat_id]

# Symbols (with broker suffix) - Now includes crypto!
SYMBOLS = ["XAUUSD.x", "XAGUSD.x", "NAS100.x", "UK100.x",
           "SPX500.x", "EURUSD.x", "BTCUSD.x", "ETHUSD.x"]

# Compliance Limits
MAX_DAILY_DD_PCT = 3.0
MAX_TOTAL_DD_PCT = 6.0
MAX_FLOATING_LOSS_PCT = 2.0
```

---

## Telegram Integration

### Notification Types

- **Trade Opened** - Entry price, size, SL/TP
- **Trade Closed** - P&L, close reason
- **Signal Generated** - Direction, confidence, regime
- **Duplicate Skipped** - Same signal within 1 hour
- **Market Closed** - Symbol not trading
- **Compliance Warning** - Guardian triggers

### HTML Formatting

Telegram messages use HTML formatting (not Markdown) for reliability:

```python
# Uses parse_mode="HTML"
f"<b>SIGNAL</b>: {action} {symbol}\n"
f"Confidence: {confidence:.2f}"
```

---

## Troubleshooting

### Common Issues

**"ML models loaded: 0 available"**
```bash
# Train models first
python scripts/train_models.py --all
```

**"einops not installed"**
```bash
pip install einops
```

**"Market closed, skipping"**
- Normal behavior outside trading hours
- Crypto symbols (BTCUSD, ETHUSD) trade 24/7

**"Duplicate signal within 1 hour, skipping alert"**
- Normal deduplication behavior
- Same direction signal already sent recently

**"Mamba prediction failed"**
- Check if PyTorch is installed: `pip install torch`
- Check if einops is installed: `pip install einops`
- Verify model exists: `storage/models/mamba/mamba_financial.pt`

### Validation

Run the integration test:

```bash
python scripts/validate_bot.py
```

Expected output:
```
============================================================
SOVEREIGN V5 INTEGRATION TEST
============================================================
[PASS] Module imports (47/47 passed)
[PASS] Dataclass validation
[PASS] Component initialization
[PASS] Signal flow test
[PASS] Bot instantiation
============================================================
ALL TESTS PASSED - System ready for paper trading
============================================================
```

### Log Locations

| Log | Location |
|-----|----------|
| Paper trading | Console + `logs/daily_report_*.json` |
| Live trading | `logs/gft_bot_*.log` |
| State files | `storage/state/*.json` |
| ML models | `storage/models/` |

---

## Security Notes

1. **Never commit credentials** to git
2. **Use environment variables** for production
3. **Restrict VPS access** (firewall, SSH keys)
4. **Monitor Telegram** for unauthorized commands
5. **Backup state files** regularly

---

## Version History

| Version | Date | Changes |
|---------|------|---------|
| 5.2 | Jan 2026 | 69-feature pipeline with 5-level wavelet (256-bar lookback), periodic state persistence, THE5ERS symbol mapping fix |
| 5.1 | Jan 2026 | Cutting-edge ML stack (Mamba, HireVAE, Decision Transformer), market hours detection |
| 5.0 | Dec 2025 | Initial release with ML ensemble |

---

**DISCLAIMER:** Trading involves substantial risk of loss. This system is for educational purposes. Past performance does not guarantee future results. Only trade with capital you can afford to lose.
