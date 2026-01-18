# Optimal parameters for algorithmic gold and silver trading

**Your MetaTrader 5 bot should use ADX(14) with a 25 threshold and counter-intuitive filter above 60, RSI(14) with tightened 35/65 levels, 2x ATR stops, and trade primarily during the 13:00-17:00 UTC London-NY overlap.** Backtested evidence shows these parameters significantly outperform defaults for precious metals. Realistic expectations center on **40-55% win rates with 1.5-2.0 profit factors**—any EA claiming 80%+ accuracy is almost certainly overfitted. Gold's unique volatility profile ($200-500+ daily pip range) demands wider ATR-based stops and session filtering to capture clean directional moves while avoiding the noise of low-liquidity periods.

---

## ADX optimization reveals an unexpected threshold ceiling

Standard ADX trading wisdom suggests entering trends when ADX exceeds 25—but backtesting on **14 years of gold futures data** revealed a crucial modification. The Sahm Capital study found that filtering OUT trades when ADX exceeds **60** improved average trade returns from $71 to approximately $100 while reducing maximum drawdown and producing more stable equity curves. This counterintuitive finding makes sense: extremely high ADX readings indicate you're entering an already-established trend late, increasing the probability of catching reversals.

The optimal ADX period depends on your timeframe. For your 15-second scan interval executing on higher timeframes, use **ADX(14)** as the baseline, dropping to **ADX(7-10)** for faster intraday signals. The shorter periods provide trend-strength readings 4-8 bars earlier than the default, though with slightly more false signals.

| Trading Style | ADX Period | Trend Threshold | Filter Ceiling |
|--------------|-----------|-----------------|----------------|
| Scalping | 7 | 20 | N/A |
| Day Trading | 7-10 | 25 | 60 |
| Swing Trading | 14 | 25 | 60 |

Session-specific ADX behavior matters significantly for metals. During the Asian session, ADX typically hovers below 20 as gold consolidates—this is **range-identification time**, not trend-trading time. ADX rises sharply at the London open and produces its strongest readings during the London-NY overlap, making **13:00-17:00 UTC the optimal window for trend-following strategies**.

---

## RSI settings require metal-specific calibration

The evidence strongly favors using RSI contextually rather than rigidly. In trending conditions (ADX > 25), treat RSI as a **momentum indicator** using the 50-level for directional confirmation. In ranging conditions (ADX < 20), RSI works well for **mean reversion** at overbought/oversold extremes.

A key finding from TradingView backtests on XAUUSD: the standard 30/70 RSI thresholds underperform **35/65 thresholds** on gold. This tighter configuration captured the 10-minute timeframe backtest's 526 trades with a **53.99% win rate and 1.44 profit factor**. Gold's momentum persistence means traditional oversold/overbought levels trigger prematurely.

For RSI period, match your timeframe:

| Timeframe | RSI Period | Overbought/Oversold |
|-----------|------------|---------------------|
| 1-5 minute | 5-9 | 75/25 or 80/20 |
| 10-15 minute | 9-14 | 65/35 |
| 1 hour+ | 14 | 70/30 |

**Critical implementation note**: In strong trends, RSI can remain above 70 (or below 30) for extended periods—this indicates strength, not reversal. During uptrends, buy pullbacks when RSI dips to the 40-50 zone rather than waiting for oversold readings that may never come.

---

## Session timing delivers the largest edge

The **London-NY overlap (13:00-17:00 UTC)** is definitively the optimal trading window, offering highest liquidity, tightest spreads, and cleanest directional moves. Professional metals traders focus almost exclusively on this 4-hour window because it concentrates 50-150 pip gold movements with minimal spread friction.

### Kill zones for your MT5 bot (all times UTC)

| Kill Zone | Time | Strategy | ADX Behavior |
|-----------|------|----------|--------------|
| Asian | 00:00-06:00 | Mark range levels only | Below 20, ranging |
| London Open | 07:00-10:00 | Breakout, Asian sweep | Rising sharply |
| **London-NY Overlap** | 13:00-17:00 | **All strategies optimal** | Peak readings |
| London Close | 15:00-17:00 | Reversal scalping | Declining |
| Dead Zone | 21:00-23:00 | **Avoid completely** | Erratic |

Key benchmark times affect gold price action significantly. The **LBMA Gold AM Fix at 10:30 UTC** and **PM Fix at 15:00 UTC** create potential volatility spikes as benchmarks are set. **COMEX opens at 13:30 UTC**, triggering a surge in futures volume that often aligns spot prices with derivatives. Major US economic releases (NFP, CPI) at **13:30 UTC** can drive $20-50 moves within seconds.

**For your bot's session filter**: Enable trading 13:00-17:00 UTC (primary) and 07:00-10:00 UTC (secondary). Mark the Asian session high/low as liquidity targets. Implement a blackout 21:00-23:00 UTC and optionally pause 30 minutes before/after LBMA fixes during choppy conditions.

---

## ATR-based stops dramatically outperform fixed pip stops

ATR-based stops **outperform static pip stops by approximately 21% in risk-adjusted returns** according to trading research analysis. Fixed pip stops ignore volatility fluctuations—a 40-pip stop that works during Asian consolidation becomes dangerously tight during London session breakouts when gold regularly swings $20-40.

| ATR Multiplier | Use Case | Evidence |
|----------------|----------|----------|
| 1.5x | Scalping, low volatility | Short-term quiet markets |
| **2x** | **Standard for gold** | Multiple sources cite as optimal |
| 2.5x | Volatile conditions, medium-term | MQL5 EA default for some gold systems |
| 3x | Swing trading, high volatility | Chandelier Exit default |

For silver (XAGUSD), increase ATR multipliers by approximately **40-60%** compared to gold. Silver's volatility runs 1.5-2x higher than gold—it's called "the Devil's metal" for good reason. Use **2.5-3.5x ATR** for silver stops.

**ATR period**: 14-period is the most validated across sources. For faster responsiveness, drop to 10-period, particularly for silver's rapid volatility changes.

### Risk-reward ratios with backtest validation

The Goldmine Strategy backtest demonstrated **82% win rate with 1:2.5 R:R** over 150 trades on gold during London killzone trading. More broadly:

| R:R Ratio | Required Win Rate | Best Application |
|-----------|-------------------|------------------|
| 1:1.5 | 40-45% | Day trading with moderate targets |
| 1:2 | 33.3% | Standard recommendation |
| **1:2.5** | 28-30% | Validated gold swing trading |
| 1:3 | 25% | Most commonly cited target |

**Recommended target: 1:2 to 1:3** risk-reward with ATR-based entries. This allows sustainable profitability even at 40% win rates.

---

## Moving averages and Bollinger Bands for precious metals

The **9/21 EMA crossover** emerges as the most popular day-trading configuration for gold across MQL5 EAs and TradingView strategies. For trend identification, the **50/200 EMA** (or SMA) provides reliable long-term direction with golden/death cross signals showing approximately **60% profitability and 2-3% average returns over 3-6 month periods**.

EMA outperforms SMA for gold's high-volatility environment due to faster response, though combining both—short-term EMA for entries, long-term SMA for trend confirmation—leverages each indicator's strengths.

### Multi-timeframe alignment strategy

For your bot, implement this hierarchy:
- **Daily 200 EMA**: Overall market direction filter
- **H4 50 EMA**: Medium-term trend confirmation  
- **H1 21 EMA**: Entry timing zone
- **Only trade when all timeframes align in direction**

### Bollinger Bands configuration

| Setting | Gold Standard | Volatile Periods |
|---------|---------------|------------------|
| Period | 20 | 20 |
| Standard Deviation | 2.0 | 2.5 |

BB squeeze strategies require additional confirmation—pure BB squeeze backtests showed limited success without trend and volume filters. The most effective combination uses **BB(20,2) + RSI(14) with 35/65 levels + ATR for stops**. Mean reversion at band extremes works only in ranging markets (ADX < 20); during trends, price can "walk the band" for extended periods.

---

## Gold versus silver parameter adjustments

Silver's volatility demands systematic parameter adjustments:

| Parameter | Gold (XAUUSD) | Silver (XAGUSD) |
|-----------|---------------|-----------------|
| ATR multiplier | 2-2.5x | 2.5-3.5x |
| Position size | Standard | 50% of gold |
| Stop width | Baseline | 40-60% wider |
| ATR period | 14 | 10-14 |
| Risk per trade | 0.5-1% | 0.5% maximum |

Silver's pip value per standard lot is **$50** (versus $10 for EUR/USD), making position sizing critical. The gold-silver ratio currently trades at **80-90:1**—historically elevated. Extremes above 90:1 or below 60:1 present ratio-trading opportunities, but this is a swing-trading overlay rather than an intraday strategy.

### Realistic spread and slippage for backtesting

| Asset | Typical Spread | Backtesting Default |
|-------|----------------|---------------------|
| XAUUSD (ECN) | 0.12-12 pips | 30-40 points |
| XAUUSD (Standard) | 10-60 pips | 38 points |
| XAGUSD | Higher than gold | 50-60 points |

Model slippage as the **1-minute price range (High-Low)** rather than a fixed value. During news events, expect significant additional slippage—implement a spread filter blocking trades when spread exceeds 2x normal levels.

---

## Realistic performance benchmarks for live trading

### Win rate expectations

| Strategy Type | Realistic Win Rate | Warning Sign |
|--------------|-------------------|--------------|
| Trend-Following | 30-45% | Claims > 60% |
| Scalping | 40-50% | Claims > 70% |
| Mean Reversion | 50-60% | Claims > 75% |

**Any EA marketing 80-96% win rates is almost certainly overfitted**, using martingale/grid recovery, or cherry-picking backtest periods. Prop firm gold traders consistently report **40-55% win rates with 1:2 R:R** as sustainable.

### Profit factor thresholds

| Profit Factor | Assessment |
|---------------|------------|
| < 1.25 | Not sustainable after costs |
| **1.5-1.75** | Minimum viable edge |
| **1.75-2.0** | Professional benchmark target |
| > 4.0 | Suspicious—likely over-optimized |

### Sharpe ratio reality

Top CTA funds achieve approximately **1.12 Sharpe ratio**—and very few long-running commodity traders exceed 1.0. Average commodity funds hover at 0.2-0.5. **Target 0.5-1.0 Sharpe ratio**; anything above 1.0 is exceptional and should be validated extensively before trusting.

### Maximum drawdown targets

| Risk Profile | Daily Limit | Total Maximum |
|--------------|-------------|---------------|
| Conservative | 3% | 10% |
| Moderate | 4% | 15% |
| Aggressive | 5% | 20% |

Gold's historical maximum drawdown reached **44.36%** (December 2015). Your bot should implement hard stops at 15-20% total drawdown.

---

## Complete parameter configuration for MT5 implementation

### Core indicator settings

| Indicator | Period | Thresholds | Notes |
|-----------|--------|------------|-------|
| ADX | 14 | Entry > 25, Filter < 60 | Use 7-10 for faster signals |
| RSI | 14 | 35/65 (not 30/70) | Contextual: momentum or mean reversion |
| ATR | 14 | 2x for SL, 2.5x for TP | Increase 50% for silver |
| Fast EMA | 9 or 21 | - | Entry signals |
| Slow EMA | 50 | - | Trend confirmation |
| Trend Filter | 200 | - | Direction only |
| Bollinger | 20, 2.0 SD | - | Increase to 2.5 SD in volatility |

### Risk management configuration

| Parameter | XAUUSD | XAGUSD |
|-----------|--------|--------|
| Risk per trade | 0.5-1% | 0.5% |
| Stop loss | 2x ATR | 3x ATR |
| Take profit | 4-6x ATR (1:2-3 R:R) | 6-9x ATR |
| Daily loss limit | 3-4% | 3% |
| Max drawdown | 15% | 10% |

### Session filter implementation

```
PRIMARY_WINDOW = 13:00-17:00 UTC  // London-NY overlap
SECONDARY_WINDOW = 07:00-10:00 UTC  // London open
RANGE_MARKING = 00:00-06:00 UTC  // Asian session
BLACKOUT = 21:00-23:00 UTC  // Dead zone - no trading
NEWS_PAUSE = 30 min before/after major releases
```

---

## Conclusion: validated edge requires restraint

The research reveals that successful automated gold trading demands **parameter discipline over complexity**. The most robust configuration uses fewer, well-calibrated indicators rather than stacking multiple confirmation layers. The key findings that diverge from conventional wisdom—using ADX ceiling filters at 60, tightening RSI to 35/65, and concentrating trading within the 4-hour London-NY overlap—provide genuine edge validated by multi-year backtests.

Expect **40-55% win rates and 1.5-2.0 profit factors** from a properly configured system. Claims exceeding these benchmarks almost always represent overfitting, survivorship bias, or dangerous recovery strategies. The difference between sustainable profitability and account destruction often comes down to **ATR-based position sizing and session filtering**—these two elements address gold's core challenge of extreme volatility concentration in specific windows.

Your 15-second scan interval creates capacity for rapid execution within optimal kill zones; combine this with the parameters above and enforce the session blackouts to avoid the thin-liquidity traps that destroy otherwise-profitable strategies.