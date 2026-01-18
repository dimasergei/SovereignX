# Optimal parameters for algorithmic indices trading on MetaTrader 5

**RSI(2) combined with a 200-day moving average filter delivers 75% win rates on the S&P 500**—the strongest documented edge for equity index trading. This research synthesizes backtested parameters from Larry Connors, Quantified Strategies, and academic studies to provide specific, evidence-based settings for your automated trading bot operating on US500, NAS100, and US30 with 15-second scan intervals.

The core finding contradicts conventional wisdom: equity indices favor **mean reversion over trend following**, with short-period RSI (**RSI-2**) dramatically outperforming the standard RSI-14. Stop-losses typically hurt mean reversion strategies on indices, while **2x ATR** remains the gold standard for trend-following approaches. Session timing matters significantly—**62% of daily highs/lows occur in the first or last trading hour**, making 11:30 AM–1:00 PM EST the dead zone to avoid.

---

## RSI(2) dominates index trading with extreme thresholds

The most thoroughly documented edge for equity indices comes from Larry Connors and Cesar Alvarez's research spanning **77,000+ trades from 1995-2007**. RSI(2) significantly outperforms RSI(14) for short-term index trading, functioning as a mean reversion indicator rather than momentum.

**Optimal RSI settings for S&P 500 mean reversion:**

| Parameter | Setting | Evidence |
|-----------|---------|----------|
| RSI Period | **2 days** | Outperforms all alternatives in backtests |
| Buy Threshold | **RSI(2) < 5** (aggressive) or < 10 (conservative) | Lower readings = higher subsequent returns |
| Sell Threshold | **RSI(2) > 65** or close above 5-day SMA | Connors' validated exit |
| Trend Filter | Price > 200-day SMA | Essential—dramatically improves win rate |
| Expected Win Rate | **75-91%** | Documented across multiple backtests |
| Avg Gain Per Trade | **0.5-1.26%** | Depending on threshold used |
| Holding Period | **3-5 days** average | Mean reversion requires time |

**Critical finding on stops:** Connors' research explicitly found that "stop-losses, when added to short-term trading strategies, generally reduce their performance." Mean reversion requires time for price to revert; stops cut trades prematurely. Use time-based or price-based exits instead.

The **Cumulative RSI strategy**—summing RSI(2) readings over N days—achieved **88% accuracy** on SPY from 1993-2008 with 1.26% average gain per trade. The R3 variant (RSI(2) dropping 3 consecutive days starting from below 60, entering when RSI(2) < 10, exiting when > 70) delivered a **profit factor of 3.37** though with limited time in market.

For NASDAQ 100 and Dow Jones, slightly wider thresholds accommodate their volatility profiles: RSI(2) < 10 for entry remains effective, while NAS100's higher volatility suggests RSI(2) < 7 for more selective entries.

---

## ADX parameters require counterintuitive calibration

Standard ADX wisdom says trade only when ADX exceeds 25, but backtesting reveals a paradox: requiring **low ADX readings (< 20-25) before entry actually improved performance** for certain mean reversion strategies on S&P 500. The explanation: low ADX identifies ranging conditions where mean reversion thrives.

**ADX threshold framework for indices:**

| ADX Reading | Market Condition | Strategy Implication |
|-------------|------------------|---------------------|
| Below 20 | Weak/ranging | **Favor mean reversion**; avoid trend-following |
| 20-25 | Gray zone | Trend may be forming; cautious entries |
| **Above 25** | Strong trend | Primary threshold for trend-following strategies |
| Above 40 | Very strong trend | May signal approaching exhaustion |
| Above 50 | Extremely strong | Rare on S&P 500; highest reading since 1993 under 30 |

**Optimal ADX period settings:**

- **Short-term momentum (day trading):** 5-10 period with 30-40 ADX threshold; CAGR 7.3% on SPY with only 7% time in market, profit factor 2.6
- **Standard trend-following:** 14-period (Wilder's default)
- **Optimized for S&P 500:** 35-day DM / 15-day ADX produced best results in Quantified Strategies backtests

**Critical cross-asset insight:** Cryptocurrencies require ADX thresholds of **40-50** due to higher baseline volatility, while gold needs **ADX > 50** for strong trend confirmation. Using equity index thresholds (25) on crypto produces excessive false signals.

For lag compensation, consider the **Hull Moving Average DMI variant**, which applies HMA smoothing for "smoother, more responsive directional calculations that minimize whipsaws in choppy markets."

---

## Trading sessions show pronounced patterns worth exploiting

SPY sets its daily high or low **62% of the time in the first or last trading hour**—despite these representing only 31% of trading hours. This concentration of price discovery creates clear optimal windows for different strategy types.

**Intraday session characteristics:**

| Time (EST) | Volatility | Volume | Optimal Strategy |
|------------|-----------|--------|-----------------|
| **9:30-10:30 AM** | **Highest** | **Highest** | Momentum, breakouts, trend initiation |
| 10:30-11:30 AM | Medium-High | Medium | Trend continuation, emerging direction |
| **11:30 AM-1:00 PM** | **Low** | **Low** | **AVOID**—"lunchtime chop" erodes gains |
| 1:00-2:00 PM | Medium | Medium | Selective entries based on morning patterns |
| 2:00-3:00 PM | Medium-High | Medium-High | Reversal setups for power hour |
| **3:00-4:00 PM** | **High** | **High** | Institutional rebalancing, swing entries |

The **15-minute opening range** is the most popular timeframe for opening range breakout strategies, balancing early move capture with noise filtering. However, Quantified Strategies notes that simple ORB effectiveness has "diminished over time due to widespread adoption."

Academic research on SPY (2007-2024) found an intraday momentum strategy achieved **19.6% annualized return with Sharpe ratio of 1.33**—first 30-minute returns show statistically significant positive correlation with final 30-minute returns.

**Day-of-week effects remain measurable:**

| Day | Return Tendency | Volatility | Strategic Implication |
|-----|-----------------|------------|----------------------|
| Monday | **Lowest** | **Highest** | Mean reversion opportunities; VIX increases 2.16% on average |
| Wednesday | **Highest** | Lowest | Trend-following favored |
| Friday | Second-highest | Moderate | Position building, weekend positioning |

**Monthly patterns:** September is the only month with negative average returns (**-1.2%** since 1928, negative 56% of time). However, when S&P 500 is above 200-day MA entering September, average return jumps to **+1.3%** with 60% positive—trend context matters more than calendar.

---

## ATR-based stops with dynamic VIX adjustment

The **2x ATR multiplier** reduces maximum drawdowns by **32%** compared to static stops, making it the gold standard for index trading. However, mean reversion strategies present an exception—they may perform better without stops entirely.

**ATR multiplier framework:**

| Multiplier | Use Case | Context |
|------------|----------|---------|
| 1.5x ATR | Day trading, tight control | Risk of premature triggers in volatile conditions |
| **2x ATR** | **Standard recommendation** | Optimal balance across most conditions |
| 2.5x ATR | Swing trading, moderate volatility | More room for reversion trades |
| 3x ATR | Position trading, VIX > 25 | Fed announcements, earnings weeks |

**ATR period optimization:** Use **14-period** (standard) for swing trading, **7-10 period** for day trading responsiveness, or **20-25 period** for smoother position trading signals.

**VIX-based dynamic adjustment using the Rule of 16:**

VIX ÷ 16 = Expected daily S&P 500 percentage move

| VIX Level | Expected Daily Move | ATR Multiplier | Position Size |
|-----------|-------------------|----------------|---------------|
| Below 15 | < 0.94% | 1.5-2x | Standard or larger |
| 15-20 | 0.94-1.25% | 2x (standard) | Standard |
| 20-25 | 1.25-1.56% | 2.5x | Reduce 25% |
| Above 25 | > 1.56% | 3x | Reduce 50% |
| Above 30 | > 1.88% | 3-4x | Consider cash |

**Trailing stop comparison (Build Alpha backtest 2006-2022):** ATR trailing stops produced **45.16% profit** (10 winners/7 losers) versus fixed 3% trailing stops producing only **25.41% profit** (7 winners/10 losers)—ATR nearly doubled returns.

**Risk management parameters:**
- **Risk per trade:** 1% (maximum 2% for experienced traders)
- **Portfolio heat:** 5% maximum (sum of all open position risks)
- **Risk/reward minimum:** 1:2 for day trading, 1:3 for swing trading
- **Correlation warning:** Trading all three indices simultaneously at 1% each doesn't equal 3% risk—with 0.85 correlation, actual risk approaches 13.6%

---

## Moving average combinations with documented performance

The **10-day/50-day EMA crossover** (or 13/48.5 variant) shows the strongest backtested evidence across 300 years of data from 16 global indices, per ETF HQ research. Exponential MAs outperform Simple MAs for crossover signals, while SMAs work better for long-term trend filters.

**Best EMA combinations by trading style:**

| Style | EMA Pair | Performance Notes |
|-------|----------|-------------------|
| Day trading | 8/13/21 (Fibonacci) or 15/30 | 15/30 produced +18.32% on QQQ in TrendSpider testing |
| Swing trading | 5/20 | ~1:3 risk/reward, works in uptrends |
| **Trend trading** | **10/50 or 13/48.5** | Best overall across 300 years backtested data |
| Position trading | 50/200 | Golden/Death Cross framework |

**Golden Cross/Death Cross reality check:** Buying on Golden Cross and selling on Death Cross on S&P 500 delivers **CAGR of 7%** with 30% less time in market and much lower drawdowns—but 73.5% of death crosses since 1928 actually saw S&P realize gains while the signal was in effect. The signal works better as a **regime filter** than a standalone system.

**RSI + 200-day MA combination (validated):**
- RSI(5) < 35 with close > 200 MA: 258 trades, **81% win rate**, 0.85% average gain, CAGR 7.1%, max drawdown 14%
- The 200-day filter "adds value—total return is lower because of fewer trades, but you get much lower drawdown"

**Multi-timeframe alignment framework:**
- Daily/Weekly: 100 or 200 SMA (define major trend)
- 4-Hour: 20 or 50 EMA (confirm intermediate trend)
- 1-Hour/Entry: 8, 9, or 20 EMA (timing)

Trade only when all timeframes align in direction.

---

## NAS100, US500, and US30 require different parameters

Each index has distinct volatility characteristics requiring calibrated adjustments. NAS100's **2.8% higher annualized volatility** than S&P 500 demands tighter position sizing, while US30's mean-reverting nature favors different strategy types entirely.

**Volatility comparison:**

| Metric | NAS100 | US500 | US30 |
|--------|--------|-------|------|
| 14-Day ATR | ~333 points | ~71 points | ~423 points |
| ATR as % of Index | ~1.5% | ~1.2% | ~0.9% |
| Daily Range (avg) | ~1.1% | ~0.8-0.9% | ~0.8% |
| Strategy Fit | Trend-following | Both | Mean reversion |

**Correlation coefficients:**
- NAS100 vs US500: **0.93**
- US500 vs US30: **0.95**
- NAS100 vs US30: ~0.88-0.90

Correlations break down during tech earnings (NAS100 diverges ±5-10%), interest rate decisions (NAS100 more rate-sensitive at -0.34), and sector rotation (2022: NAS100 -30% vs S&P -18%).

**Recommended parameter adjustments by index:**

| Index | Stop-Loss | Position Size | Best Strategy |
|-------|-----------|---------------|---------------|
| NAS100 | 1.5x ATR | Reduce 20-25% | Trend-following, momentum |
| US500 | 1.0x ATR (baseline) | Baseline | Both approaches viable |
| US30 | 1.2x ATR | Reduce 10-15% | Mean reversion (70% win rate achievable) |

**CFD spread assumptions for realistic backtesting:**
- NAS100: Budget 1.5-2.0 points (IC Markets offers 1.0)
- US500: Budget 0.5-1.0 points (ActivTrades offers 0.23)
- US30: Budget 2.5-4.0 points (Plus500 offers 0.31)

Add **0.5-2 points slippage** during normal hours, **2-8 points around news/earnings**.

---

## Mean reversion edge is documented and reliable for S&P 500

Academic evidence strongly supports mean reversion in S&P 500. De Bondt & Thaler (1985) identified the pattern using NYSE data from 1926-1982. The S&P Dow Jones Indices created the "S&P 500 Systematic Mean Reversion Tactical Allocator (SMRT) Index"—institutional recognition of this documented edge.

**Counterintuitive finding: mean reversion works better in bear markets.** During the 2008-2009 crisis (S&P down 50%), mean reversion strategies made more money on the long side because volatility roughly **doubles below the 200-day MA** versus above. Bear market rallies are "very explosive" as short-sellers cover positions.

**IBS (Internal Bar Strength) strategy performance:**

IBS = (Close - Low) / (High - Low)

| Index | Entry | Exit | Win Ratio | Avg Gain |
|-------|-------|------|-----------|----------|
| SPY | IBS < 0.2 | IBS > 0.8 | **78%** | 0.8% |
| QQQ | IBS < 0.2 | IBS > 0.8 | 75% | 1.33% |

Cesar Alvarez research found adding IBS < 10 filter to RSI(2) strategy improved average P/L by **58%** while maintaining 71% win rate. The combination identifies the highest-probability mean reversion setups.

**RSI + IBS combined entry for optimal mean reversion:**
- Price > 200-day SMA (trend filter)
- RSI(2) < 10 AND IBS < 0.2
- Exit: Close above 5-day SMA or RSI(2) > 65

---

## Realistic performance benchmarks for automated strategies

Set expectations based on published evidence, not marketing claims. Strategies showing Sharpe ratios above 3.0 or profit factors above 4.0 in backtests are **almost certainly overfitted**.

**Realistic targets by metric:**

| Metric | Poor | Acceptable | Good | Excellent | Suspicious |
|--------|------|------------|------|-----------|------------|
| Win Rate (trend) | < 30% | 30-40% | 40-50% | > 50% | N/A |
| Win Rate (mean rev) | < 60% | 60-70% | 70-80% | > 80% | > 90% |
| Profit Factor | < 1.5 | 1.5-1.75 | 1.75-2.5 | 2.5-3.5 | **> 4.0** |
| Sharpe Ratio | < 0.5 | 0.75-1.0 | 1.0-1.5 | 1.5-2.0 | **> 3.0** |
| Max Drawdown | > 40% | 25-40% | 15-25% | 8-15% | < 5% |

**Published strategy performance:**
- Connors RSI(2): 75% win rate, 0.5% avg gain, profit factor ~2.0-3.37
- Connors Cumulative RSI: Sharpe 1.18, but 37% max drawdown
- AQR trend-following (1880-2016): 11.2% annualized returns, Sharpe ~1.15

**Strategy decay is real:** McLean & Pontiff research found portfolio returns **26% lower out-of-sample** and **58% lower post-publication**. Sharpe ratios decline approximately **50% after publication**. Budget for **25-50% performance degradation** from backtest to live trading.

**Minimum requirements for statistical significance:**
- **50-100 trades minimum** for basic reliability
- High profit factor on 5 trades is meaningless
- Require consistency across multiple walk-forward periods
- Parameter sensitivity analysis: nearby values should show similar performance

---

## Consolidated parameter recommendations

**For 15-second scanning on MetaTrader 5:**

| Parameter | US500 | NAS100 | US30 |
|-----------|-------|--------|------|
| Primary Strategy | Mean reversion | Trend-following | Mean reversion |
| RSI Period | 2 | 2 | 2 |
| RSI Buy Threshold | < 10 (or < 5) | < 10 | < 10 |
| RSI Sell Threshold | > 65 | > 70 | > 65 |
| Trend Filter | Above 200 SMA | Above 50 EMA | Above 200 SMA |
| ADX Filter (trend) | > 25 | > 25 | > 20 |
| ADX Filter (mean rev) | < 25 | < 30 | < 25 |
| ATR Period | 14 | 14 | 14 |
| Stop-Loss (trend) | 2x ATR | 1.5x ATR | 2x ATR |
| Stop-Loss (mean rev) | None or 3x ATR | None or 2.5x ATR | None or 3x ATR |
| Position Size vs Baseline | 100% | 75-80% | 85-90% |
| Risk Per Trade | 1% | 0.75% | 0.85% |

**Session filters:**
- Active trading: 9:30-11:30 AM EST, 2:00-4:00 PM EST
- Avoid: 11:30 AM-1:00 PM EST (midday lull)
- VIX > 25: Widen stops by 0.5x ATR, reduce position size 50%

**Best days:** Wednesday and Friday for trend-following; Monday for mean reversion opportunities

**Earnings season adjustment:** Reduce position size 30-50% around mega-cap tech earnings for NAS100; widen 30-minute opening ranges

These parameters represent synthesized evidence from Quantified Strategies, Larry Connors/Cesar Alvarez research, academic studies, and broker testing data spanning 1993-2025. All should be validated through your own forward testing before live deployment.