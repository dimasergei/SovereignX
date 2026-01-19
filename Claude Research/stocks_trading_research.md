# Optimal Algorithmic Trading Parameters for US Stocks: A Complete Implementation Guide

**Bottom Line Up Front**: Systematic stock trading differs fundamentally from forex and crypto—stocks are **mean-reverting short-term but trending long-term**, with RSI periods of **2-5** (not 14) delivering 75-90% win rates in academic backtests. For your prop firm constraints (6% max DD, 3% daily DD), this guide provides battle-tested parameters across all 9 tickers, with sector-specific optimizations that account for NVDA's 8.7% daily volatility versus KO's 1.35%.

---

## Technical indicator parameters require fundamental recalibration for stocks

The traditional RSI(14) with 70/30 thresholds significantly underperforms on equities. Larry Connors' extensive backtesting (1993-2020) demonstrated that **RSI(2) with extreme thresholds of 5/95** generates the highest returns on stocks, with reported win rates exceeding 90% when combined with a 200-day SMA trend filter. Quantified Strategies' backtests confirm that RSI periods of 2-6 dramatically outperform longer periods on mean-reverting assets like equities.

| Indicator | Recommended Primary | Alternative Setting | Evidence Source |
|-----------|-------------------|---------------------|-----------------|
| **RSI Period** | 2-5 (mean reversion) | 9-14 (momentum) | Connors Research, Quantified Strategies |
| **RSI Overbought** | 90-95 | 70-80 (high-vol stocks) | Connors "Short-Term Trading Strategies" |
| **RSI Oversold** | 5-10 | 20-30 (high-vol stocks) | StockCharts academic analysis |
| **ADX Period** | 14 | 7-10 (day trading) | Wilder original, Liberated Stock Trader |
| **ADX Trend Threshold** | 25 | 20 (crossover signal) | 28% S&P outperformance in 42,600-trade test |
| **ADX Ceiling** | 50 (exhaustion warning) | 40 (tighten stops) | Unger Academy backtests |
| **MACD Settings** | 12/26/9 EMA | 3/10/16 SMA (scalping) | arXiv study 2206.12282 |
| **Fast EMA (day trading)** | 9 | 5 (scalping) | HorizonAI, Tradeciety |
| **Slow EMA** | 21 | 50 (swing) | Industry consensus |
| **Trend Filter** | Price > 200 SMA | 50 SMA for medium-term | Quantified Strategies |
| **Bollinger Bands** | 20 period, 2.0 SD | — | TrendSpider 360-year backtest |

**Critical insight**: ADX crossing above 20 generated **28% outperformance** versus the S&P 500 over 10 years in Liberated Stock Trader's 42,600-trade analysis. The commonly cited threshold of 25 is actually conservative—emerging trends often begin at ADX 20.

---

## ATR-based trailing stops outperform fixed percentages

Research indicates a **3x ATR multiplier boosts trading performance by 15%** compared to fixed stop-loss methods through volatility normalization across different market conditions. However, your 9 stocks span vastly different volatility profiles, requiring sector-specific calibration.

| Stock Category | Trailing Stop % | ATR Multiplier | Take Profit R:R | Evidence |
|----------------|-----------------|----------------|-----------------|----------|
| **High-Vol Tech** (NVDA, PLTR) | 10-15% | 2.5-3.5x | 1:2 minimum | NVDA 8.7% daily vol |
| **Moderate Tech** (META, NFLX) | 8-12% | 2.0-3.0x | 1:2 | Beta 1.3-1.6 |
| **Stable Tech** (AAPL, MSFT, ORCL) | 5-8% | 2.0-2.5x | 1:2 to 1:2.5 | AAPL 2.75% daily vol |
| **Industrial** (BA) | 8-10% | 2.5-3.0x | 1:2.5 | News-driven gaps |
| **Consumer Defensive** (KO) | 3-5% | 1.5-2.0x | 1:1.5 to 1:2 | Beta 0.11-0.39 |

**Position sizing for prop accounts**: With 6% max drawdown and 3% daily limit, risk **0.5% per trade maximum**.

---

## Optimal trading windows maximize edge while avoiding dead zones

Academic research and professional backtests identify specific intraday windows with statistically significant alpha:

| Time Window (EST) | Strategy | Evidence |
|-------------------|----------|----------|
| **9:30-11:30 AM** | Momentum, gap plays, trend entries | Highest volume, institutional activity, 62% of daily highs/lows |
| **11:30 AM-1:00 PM** | **AVOID** - Midday lull | Volume drops 40-60%, choppy price action, false signals |
| **2:00-4:00 PM** | Mean reversion, trend continuation | Second volume surge, MOC order flow creates opportunities |
| **Last 15 minutes** | Caution - extreme volatility | MOC imbalances cause unpredictable moves |

**Day-of-week effects**:
- **Monday**: Historically weakest day; futures gaps from weekend news
- **Tuesday-Wednesday**: Strongest performance for mean reversion strategies
- **Friday**: Close positions by 3:30 PM to avoid weekend gap risk

**Critical finding**: When Friday's return was negative, Monday follows negative 80% of the time with mean return of -0.61%.

---

## Regime detection prevents trading in unfavorable conditions

Your bot needs clear regime filters to avoid the "choppy" markets that destroy systematic strategies.

| Regime | ADX Reading | VIX Level | ATR Percentile | Strategy |
|--------|-------------|-----------|----------------|----------|
| **Trending** | >25, rising | <20 | 20-50th | Momentum, trend-following |
| **Ranging** | <20 | 15-25 | <50th | Mean reversion, oscillators |
| **Choppy** | 15-25, flat | 18-28 | Variable | **AVOID or reduce size 75%** |
| **Crisis** | Variable | >30 | >80th | **Stop trading or hedge only** |

**VIX thresholds**: Mean-reversion strategies often break down when volatility spikes above the **80th percentile** of its historical range. During these periods, reduce position sizes by 50-70% or pause trading entirely. When VIX exceeds 30, historical data shows the probability of adverse gap moves increases dramatically.

**Events requiring position exit or avoidance**:
- **Earnings**: Exit 14 days before to 2 days after announcement. Typical moves: NVDA 7-15%, META 8-20%, NFLX 10-25%, AAPL 2-4%, MSFT 3-5%.
- **FOMC**: Day after FOMC is down 66.7% of the time—bearish bias confirmed. Avoid new longs on announcement day.
- **Triple Witching** (March, June, September, December third Friday): Volume nearly doubles; reduce size significantly.
- **Major Data Releases** (NFP, CPI): No new positions 30 minutes before/after.

---

## Sector-specific parameters reflect fundamental behavioral differences

Technology stocks require momentum strategies with wider stops, while consumer defensive stocks work best with mean reversion and tighter parameters.

### Technology Sector (AAPL, MSFT, NVDA, META, NFLX, PLTR, ORCL)

| Parameter | High-Vol Tech (NVDA, PLTR, NFLX, META) | Stable Tech (AAPL, MSFT, ORCL) |
|-----------|---------------------------------------|--------------------------------|
| RSI Period | 9-14 | 14 |
| RSI Overbought | 75-80 | 70 |
| RSI Oversold | 20-25 | 30 |
| ADX Threshold | 25-30 | 20-25 |
| Strategy Preference | **Momentum** | **Mean Reversion + Trend** |
| Trailing Stop | 10-15% | 5-8% |
| ATR Multiplier | 2.5-3.5x | 2.0-2.5x |
| Max Sector Exposure | 40-50% of portfolio | — |

Research finding: "Volatile stocks are more likely to generate greater profits with momentum strategy"—academic studies confirm mean reversion fails on high-volatility equities. NVDA, PLTR, and NFLX should **never** be traded with mean-reversion approaches.

### Industrial Sector (BA)

Boeing exhibits unique characteristics: extreme news sensitivity (FAA decisions, safety incidents), cyclical correlation to ISM Manufacturing, and elevated bankruptcy risk (Altman Z-Score 1.12).

| Parameter | Recommended Value |
|-----------|------------------|
| RSI Period | 14 |
| RSI Thresholds | 65-70 / 30-35 (widened for news volatility) |
| ADX Threshold | 25 for entry, 35+ for strong trends |
| Trailing Stop | 8-10% or 2.5x ATR |
| Position Size | 3-5% maximum (elevated tail risk) |
| News Filter | **EXIT** during active FAA investigations |

### Consumer Defensive (KO)

Coca-Cola's beta of **0.11-0.39** makes it a bond proxy—outperforms during market stress, underperforms during rallies. The low volatility profile requires fundamentally different parameters.

| Parameter | Recommended Value |
|-----------|------------------|
| RSI Period | 14-21 (longer for stable stocks) |
| RSI Thresholds | **65-68 / 32-35 (narrowed)** |
| ADX Threshold | 20 (lower threshold appropriate) |
| Trailing Stop | **3-4%** (tight due to low volatility) |
| ATR Multiplier | 1.5x |
| Strategy Preference | Mean Reversion |
| Position Size Multiplier | 1.5-2x normal (can hold larger due to low beta) |

---

## Individual stock parameter cards

### NVDA (Nvidia) — Momentum-Dominant, High Volatility
- **Beta**: 2.31 | **ATR**: $7.26 (~3.96% of price) | **Daily Range**: 4-6%
- **RSI**: 9-14 period, 80/20 thresholds (standard 70/30 triggers too frequently)
- **ADX**: Wait for >25; current readings often show weak trend requiring patience
- **Trailing Stop**: 8-12% or 2.5-3.5x ATR
- **Strategy**: Momentum/trend-following only; mean reversion unreliable
- **Warning**: 7-15% post-earnings moves; reduce 50% before earnings
- **Correlation**: High with SMH semiconductor index

### AAPL (Apple) — Mean Reversion Dominant
- **Beta**: 0.77-0.89 | **Historical Volatility**: 13.71% annualized
- **RSI**: 14 period, standard 70/30 thresholds work well
- **ADX**: 20-25 threshold (lower appropriate for steadier stock)
- **Trailing Stop**: 5-7% or 2.0-2.5x ATR
- **Strategy**: Mean reversion on RSI oversold + 50/200-day MA support; trend-following less effective
- **Institutional Flow**: Highly predictable (Vanguard 9%, BlackRock 7.3%, Berkshire 3.9%)
- **Earnings Move**: 2-4% (smallest of Mag 7)

### MSFT (Microsoft) — Trend-Following Suitable
- **Beta**: 1.07 | **Institutional Ownership**: 71.13%
- **RSI**: 14 period, 65/35 thresholds (narrower due to steady institutional support)
- **ADX**: Standard 25 threshold
- **Trailing Stop**: 5-8% or 2.0-2.5x ATR
- **Strategy**: Excellent for moving average crossover strategies; Golden Cross/Death Cross historically reliable
- **Key Driver**: Azure cloud growth (39% revenue growth)
- **Earnings Move**: 3-5%

### META (Meta) — Extreme Earnings Volatility
- **Beta**: 1.29-1.47 | **Historical Max Drawdown**: 76.74% (Nov 2022)
- **RSI**: 9-14 period, 75/25 thresholds
- **ADX**: 25-30 threshold (higher needed; false trend signals common)
- **Trailing Stop**: 8-12% normal, **15-20% during earnings week**
- **Strategy**: Momentum/trend-following; avoid fading moves
- **Warning**: 8-20%+ post-earnings moves—reduce position 50% or exit completely
- **Sensitivity**: Social media sentiment, advertising revenue, Reality Labs losses

### NFLX (Netflix) — Event-Driven High Beta
- **Beta**: 1.08 (but exhibits "event-driven" high beta around subscriber data)
- **RSI**: 9-14 period, 75/25 thresholds
- **ADX**: 25-30 threshold; wait for strong trend confirmation
- **Trailing Stop**: 10-15% or 2.5-3.5x ATR
- **Strategy**: Momentum; wait for RSI oversold + fundamental catalyst for reversal entries
- **Key Metric**: Subscriber numbers drive 10-25% moves historically
- **Earnings Move**: 10-25% (one of the most volatile)

### PLTR (Palantir) — Retail-Driven, Meme Stock Characteristics
- **Beta**: 1.86-2.08 | **Weekly Volatility**: 7.31% | **P/E**: 395-570x (extreme)
- **RSI**: 9-10 period (shortened for rapid swings), 75-80/25-30 thresholds
- **ADX**: 30+ threshold (high readings common due to momentum persistence)
- **Trailing Stop**: 8-12% or 2.5-3.5x ATR
- **Strategy**: Momentum only; mean reversion fails on retail-driven stocks
- **Regime Filters**: Avoid when VIX >30 + declining PLTR RSI; avoid first 2 days post-earnings
- **Warning**: P/E of 395-570x leaves zero margin for fundamental error

### ORCL (Oracle) — Enterprise Tech with Cloud Transition Risk
- **Beta**: 1.48-1.65 | **Dividend**: 1.00%
- **RSI**: 14 period, standard 70/30 thresholds
- **ADX**: 25 threshold
- **Trailing Stop**: 5-7% or 2.0-2.5x ATR
- **Strategy**: Moderate mean reversion; cloud news can disrupt patterns
- **Comparison to MSFT**: Higher volatility (30% drop in 3 months vs MSFT 5.2%), higher debt (519% D/E)
- **Warning**: Frequently gaps on cloud contract announcements

### BA (Boeing) — Industrial Cyclical with Tail Risk
- **Beta**: 1.52 | **Altman Z-Score**: 1.12 (distress zone)
- **RSI**: 14 period, 65-70/30-35 thresholds (widened)
- **ADX**: 25 for entry, 35+ for strong trends
- **Trailing Stop**: 8-10% or 2.5-3.0x ATR
- **Strategy**: Trend-following; avoid mean reversion due to news-driven gaps
- **Position Size**: Maximum 3-5% (elevated bankruptcy risk)
- **Key Sensitivity**: FAA decisions, safety incidents, defense contracts
- **Warning**: EXIT during active FAA investigations

### KO (Coca-Cola) — Defensive Bond Proxy
- **Beta**: 0.11-0.39 (extremely low)
- **RSI**: 14-21 period, 65-68/32-35 thresholds (narrowed)
- **ADX**: 20 threshold (lower appropriate)
- **Trailing Stop**: 3-4% or 1.5x ATR
- **Strategy**: Mean reversion dominant
- **Position Size**: Can hold 1.5-2x normal position due to low volatility
- **Behavior**: Outperforms in market stress, underperforms in rallies
- **Dividend**: 2.8% yield provides downside cushion

---

## Implementation parameters for Claude Code

```python
STOCK_DEFAULTS = {
    "rsi_period": 5,
    "rsi_overbought": 90,
    "rsi_oversold": 10,
    "adx_period": 14,
    "adx_threshold": 25,
    "adx_ceiling": 50,
    "atr_period": 14,
    "atr_multiplier": 2.5,
    "trailing_stop_pct": 0.08,
    "risk_per_trade": 0.005,
    "max_positions": 6,
    "max_per_sector": 3,
    "trading_windows": [(9, 30, 11, 0), (14, 0, 15, 45)],
    "avoid_lunch": (11, 45, 12, 45),
    "vix_stop_threshold": 30,
    "vix_reduce_threshold": 25,
    "earnings_blackout_days": 14
}

HIGH_VOL_TECH = ["NVDA", "PLTR", "NFLX", "META"]
HIGH_VOL_OVERRIDES = {
    "rsi_period": 9,
    "rsi_overbought": 80,
    "rsi_oversold": 20,
    "atr_multiplier": 3.0,
    "trailing_stop_pct": 0.12,
    "strategy": "MOMENTUM"
}

STABLE_TECH = ["AAPL", "MSFT", "ORCL"]
STABLE_TECH_OVERRIDES = {
    "rsi_period": 14,
    "rsi_overbought": 70,
    "rsi_oversold": 30,
    "atr_multiplier": 2.25,
    "trailing_stop_pct": 0.06,
    "strategy": "MEAN_REVERSION"
}

INDUSTRIAL = ["BA"]
INDUSTRIAL_OVERRIDES = {
    "rsi_overbought": 65,
    "rsi_oversold": 35,
    "atr_multiplier": 2.75,
    "trailing_stop_pct": 0.09,
    "news_filter": True,
    "strategy": "TREND_FOLLOWING"
}

DEFENSIVE = ["KO"]
DEFENSIVE_OVERRIDES = {
    "rsi_period": 21,
    "rsi_overbought": 65,
    "rsi_oversold": 35,
    "adx_threshold": 20,
    "atr_multiplier": 1.5,
    "trailing_stop_pct": 0.04,
    "position_size_multiplier": 1.5,
    "strategy": "MEAN_REVERSION"
}
```

---

## Conclusion: Key implementation insights

The research reveals three critical insights for your stock trading implementation:

**First**, the RSI(14)/70-30 convention that dominates retail trading education dramatically underperforms on equities. Academic backtests consistently show RSI(2-5) with extreme thresholds (5/95 or 10/90) generates win rates exceeding 75% on stocks—a finding that should reshape your indicator configuration.

**Second**, your 9-stock universe divides cleanly into three behavioral clusters requiring distinct strategies: high-volatility tech (NVDA, PLTR, NFLX, META) demands momentum approaches with 3x ATR stops; stable tech (AAPL, MSFT, ORCL) works for mean reversion; and defensive stocks (KO) require narrowed thresholds with tighter stops. Applying uniform parameters across this volatility spectrum would guarantee suboptimal performance.

**Third**, the prop firm constraints (6%/3% drawdown limits) fundamentally alter position sizing math. With 0.5% risk per trade, you maintain 12 consecutive losing trades of runway before max drawdown—psychological capital that prevents revenge trading and account blow-up. The research strongly recommends avoiding overnight positions entirely given gap risk that bypasses stop-loss protection, which aligns with your prop firm's risk management philosophy.
