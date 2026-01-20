# V5 Multi-Alpha Strategy Backtesting Framework

## CRITICAL CONTEXT

The V5 system is currently running LIVE on 3× GFT $10K accounts with NO rigorous backtest proving edge exists. This is dangerous. Before continuing live trading, we must validate the strategy.

**IMPORTANT: The system is MORE COMPLEX than originally documented:**
- Asset-class specific parameters for EVERYTHING (risk, ATR, R:R, RSI, ADX, EMA, sessions)
- Different strategies per asset class (momentum, mean reversion, trend following, contextual)
- R:R ranges from 1:1.2 to 1:2 depending on asset class
- Risk per trade ranges from 0.25% (crypto) to 0.50% (forex/stocks)

**Current V5 Configuration (Verified Jan 19, 2026):**
- ML Ensemble: DISABLED (HireVAE, Mamba, DT, MetaLearner all OFF)
- Strategy: Multi-alpha rule-based (TREND, MEAN_REVERSION, BREAKOUT, LEAD_LAG)
- Regime Detection: ADX-based with asset-class specific thresholds
- Timeframe: H1
- Session filters: Asset-class specific (forex kill zones, crypto 24/7, metals London-NY overlap, etc.)
- All parameters vary by asset class — see config sections below

---

## TASK: Build Comprehensive Backtesting Framework

Create a backtesting system that tests the EXACT current V5 multi-alpha configuration on historical data.

### Phase 1: Data Preparation

```python
# Location: scripts/backtest/data_loader.py

"""
Load and prepare historical H1 data for backtesting.

Requirements:
1. Load H1 OHLCV data for all V5 symbols:
   - Forex majors: EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, USDCHF
   - Forex crosses: EURJPY, GBPJPY, CADJPY, AUDJPY, EURGBP, EURCHF
   - Crypto: BTCUSD, ETHUSD, SOLUSD, XRPUSD
   - Indices: US30, SPX500, NAS100
   - Metals: XAUUSD, XAGUSD

2. Data range: 2023-01-01 to 2024-12-31 (2 years)
   - Train/validation: 2023-01-01 to 2024-06-30 (18 months) - for parameter sensitivity only
   - Out-of-sample test: 2024-07-01 to 2024-12-31 (6 months) - FINAL RESULTS

3. Data source: MT5 historical data export or broker API

4. Preprocessing:
   - Remove weekends and holidays
   - Handle gaps (forward fill max 4 hours, else skip)
   - Calculate: ATR(14), ADX(14), RSI(14), EMA(20), EMA(50)
   - Flag session times (London, NY, Asian, dead zones)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime, timedelta

class BacktestDataLoader:
    def __init__(self, data_dir: str = "data/h1"):
        self.data_dir = Path(data_dir)
        self.symbols = [
            # Forex majors
            "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF",
            # Forex crosses
            "EURJPY", "GBPJPY", "CADJPY", "AUDJPY", "EURGBP", "EURCHF",
            # Crypto
            "BTCUSD", "ETHUSD", "SOLUSD", "XRPUSD",
            # Indices
            "US30", "SPX500", "NAS100",
            # Metals
            "XAUUSD", "XAGUSD"
        ]
    
    def load_symbol(self, symbol: str) -> pd.DataFrame:
        """Load and preprocess single symbol data."""
        # Implementation: Load CSV/parquet, add indicators
        pass
    
    def load_all(self) -> Dict[str, pd.DataFrame]:
        """Load all symbols into dictionary."""
        pass
    
    def add_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators matching V5 config."""
        # ATR(14)
        # ADX(14) 
        # RSI(14)
        # EMA(20), EMA(50)
        # Session flags
        pass
    
    def get_train_test_split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split into train (18mo) and test (6mo)."""
        pass
```

### Phase 2: Strategy Implementation (EXACT V5 Logic)

```python
# Location: scripts/backtest/multi_alpha_backtest.py

"""
Implement EXACT V5 multi-alpha strategy logic for backtesting.

CRITICAL: This must match the live system EXACTLY. 
Copy logic from signals/multi_alpha_engine.py - do not reinterpret.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, List, Tuple

class StrategyType(Enum):
    TREND = "trend"
    MEAN_REVERSION = "mean_reversion"
    BREAKOUT = "breakout"
    LEAD_LAG = "lead_lag"

class Regime(Enum):
    STRONG_TREND_UP = "strong_trend_up"
    STRONG_TREND_DOWN = "strong_trend_down"
    TRENDING_UP = "trending_up"
    TRENDING_DOWN = "trending_down"
    RANGING = "ranging"
    VOLATILE = "volatile"

@dataclass
class Signal:
    timestamp: datetime
    symbol: str
    direction: int  # 1 = long, -1 = short
    strategy: StrategyType
    entry_price: float
    stop_loss: float
    take_profit: float
    confidence: float
    regime: Regime
    reason: str

class MultiAlphaBacktest:
    """
    Backtest implementation of V5 multi-alpha strategy.
    
    VERIFIED VALUES FROM CONFIG FILES (Jan 19, 2026)
    """
    
    # =========================================================================
    # RISK PER TRADE (by asset class)
    # =========================================================================
    RISK_CONFIG = {
        'forex_major': 0.0050,   # 0.50%
        'forex_cross': 0.0040,   # 0.40%
        'crypto': 0.0025,        # 0.25%
        'stock': 0.0050,         # 0.50%
        'index': 0.0050,         # 0.50%
        'commodity': 0.0040,     # 0.40%
        'metal': 0.0030,         # 0.30%
    }
    
    # =========================================================================
    # ATR MULTIPLIERS (by asset class)
    # =========================================================================
    ATR_CONFIG = {
        'crypto': {'sl': 2.0, 'tp': 4.0},
        'forex': {'sl': 2.0, 'tp': 4.0},  # Default, R:R = 1:2
        'metals': {'sl': 2.0, 'tp': 4.0},
        'metals_silver': {'sl': 3.0, 'tp': 6.0},
        'indices_mean_rev': {'sl': 3.0, 'tp': 6.0},
        'indices_trend': {'sl': 1.5, 'tp': 3.0},
        'stocks_high_vol': {'sl': 3.0, 'tp': 6.0},
        'stocks_stable': {'sl': 2.25, 'tp': 4.5},
        'stocks_industrial': {'sl': 2.75, 'tp': 5.5},
        'stocks_defensive': {'sl': 1.5, 'tp': 3.0},
    }
    
    # Pair-specific overrides
    ATR_PAIR_OVERRIDE = {
        'GBPJPY': 2.5,
        'EURJPY': 2.0,
        'XAGUSD': 3.0,
    }
    
    # =========================================================================
    # MIN R:R RATIO (by asset class)
    # =========================================================================
    MIN_RR_CONFIG = {
        'forex': 2.0,
        'crypto': 1.5,
        'crypto_momentum': 2.0,
        'stock': 1.2,
        'index': 1.2,
        'commodity': 2.0,
        'metal': 2.0,
    }
    
    # =========================================================================
    # ADX THRESHOLDS (by asset class)
    # =========================================================================
    ADX_CONFIG = {
        'default': {'period': 10, 'ranging': 20, 'trending': 30, 'strong': 45},
        'crypto': {'ranging': 20, 'trending': 30, 'ceiling': None},
        'forex': {'ranging': 20, 'trending': 25, 'ceiling': None},
        'metals': {'ranging': 20, 'trending': 25, 'ceiling': 60},
        'indices': {'ranging': 20, 'trending': 25, 'ceiling': None},
        'stocks_high_vol': {'ranging': 20, 'trending': 25, 'ceiling': 50},
        'stocks_stable': {'ranging': 20, 'trending': 20, 'ceiling': 45},
        'stocks_industrial': {'ranging': 20, 'trending': 25, 'ceiling': 50},
        'stocks_defensive': {'ranging': 15, 'trending': 20, 'ceiling': 40},
    }
    
    # =========================================================================
    # RSI THRESHOLDS (by asset class)
    # =========================================================================
    RSI_CONFIG = {
        'crypto': {'period': 5, 'oversold': 30, 'overbought': 70, 'strategy': 'momentum'},
        'forex': {'period': 9, 'oversold': 30, 'overbought': 70, 'strategy': 'momentum_50'},
        'forex_loose': {'period': 9, 'oversold': 40, 'overbought': 60},  # Loosened
        'metals': {'period': 14, 'oversold': 35, 'overbought': 65, 'strategy': 'contextual'},
        'indices_mean_rev': {'period': 2, 'entry_below': 10, 'exit_above': 65},
        'indices_trend': {'period': 14, 'oversold': 30, 'overbought': 70},
        'stocks_high_vol': {'period': 9, 'oversold': 20, 'overbought': 80},
        'stocks_stable': {'period': 14, 'oversold': 30, 'overbought': 70},
        'stocks_industrial': {'period': 14, 'oversold': 35, 'overbought': 65},
        'stocks_defensive': {'period': 21, 'oversold': 35, 'overbought': 65},
    }
    
    # =========================================================================
    # EMA PERIODS
    # =========================================================================
    EMA_CONFIG = {
        'default': {'fast': 8, 'medium': 21, 'slow': 55, 'trend': 200},
        'forex': {'fast': 8, 'slow': 21},
        'commodity': {'fast': 9, 'slow': 21, 'trend': 50},
        'metal': {'fast': 9, 'slow': 21, 'trend': 50},
        'index': {'fast': 10, 'slow': 30},
    }
    
    # =========================================================================
    # SESSION WINDOWS (UTC)
    # =========================================================================
    SESSION_CONFIG = {
        'crypto': {
            'primary': (9, 13),  # 09:00-13:00 UTC
            'blackout': None,
            'penalty_outside_primary': 0.85,  # 0.85x confidence
        },
        'forex': {
            'primary': (7, 17),   # 07:00-17:00 UTC
            'blackout': (21, 24), # 21:00-00:00 UTC
            'kill_zones_est': {
                'asian_range': (19, 0),   # 19:00-00:00 EST (no trades, marks range)
                'london': (2, 7),         # 02:00-07:00 EST
                'ny': (8, 15),            # 08:00-15:00 EST
            }
        },
        'metals': {
            'primary': (13, 17),     # 13:00-17:00 UTC (London-NY overlap)
            'secondary': (7, 10),    # 07:00-10:00 UTC (London open)
            'blackout': (21, 23),    # 21:00-23:00 UTC
        },
        'indices': {
            'primary': (14.5, 16),   # 14:30-16:00 UTC (9:30-11:00 EST)
            'secondary': (20, 21),   # 20:00-21:00 UTC (3:00-4:00 EST)
            'blackout': (16.5, 19),  # 16:30-19:00 UTC (midday lull)
        },
        'stocks': {
            'primary': (14.5, 21),   # 14:30-21:00 UTC (market hours)
            'force_close': 20.75,    # 20:45 UTC
        },
    }
    
    # =========================================================================
    # RANGE/FILTER PARAMETERS
    # =========================================================================
    RANGE_CONFIG = {
        'forex': {
            'breakout_buffer_pips': 2,
            'min_range_pips': 8,
            'max_range_pips': 100,
        },
        'lookback_bars': 50,
        'min_touches': 3,
        'entry_percentile': 0.15,
        'min_width_atr_mult': 1.5,
        'volume_threshold_mult': 2.0,
    }
    
    def __init__(self):
        self.signals: List[Signal] = []
    
    def detect_regime(self, row: pd.Series) -> Regime:
        """
        Detect market regime using ADX.
        MUST MATCH: signals/multi_alpha_engine.py detect_regime()
        """
        adx = row['adx']
        close = row['close']
        ema20 = row['ema20']
        ema50 = row['ema50']
        
        if adx >= self.ADX_STRONG_TREND:
            if close > ema20 > ema50:
                return Regime.STRONG_TREND_UP
            elif close < ema20 < ema50:
                return Regime.STRONG_TREND_DOWN
        elif adx >= self.ADX_TREND:
            if close > ema50:
                return Regime.TRENDING_UP
            else:
                return Regime.TRENDING_DOWN
        elif adx < self.ADX_RANGING:
            return Regime.RANGING
        else:
            return Regime.VOLATILE
    
    def check_trend_signal(self, row: pd.Series, regime: Regime) -> Optional[Signal]:
        """
        TREND strategy: Trade with momentum in trending markets.
        
        LONG: ADX > 25, price > EMA20 > EMA50, RSI crosses above 50
        SHORT: ADX > 25, price < EMA20 < EMA50, RSI crosses below 50
        
        MUST MATCH: signals/multi_alpha_engine.py trend logic
        """
        pass
    
    def check_mean_reversion_signal(self, row: pd.Series, regime: Regime) -> Optional[Signal]:
        """
        MEAN REVERSION strategy: Fade extremes in ranging markets.
        
        LONG: ADX < 20, RSI < 30, reversal candle
        SHORT: ADX < 20, RSI > 70, reversal candle
        
        MUST MATCH: signals/multi_alpha_engine.py mean_reversion logic
        """
        pass
    
    def check_breakout_signal(self, row: pd.Series, regime: Regime) -> Optional[Signal]:
        """
        BREAKOUT strategy: Enter on range expansion.
        
        LONG: Price breaks above recent high with volume
        SHORT: Price breaks below recent low with volume
        
        MUST MATCH: signals/multi_alpha_engine.py breakout logic
        """
        pass
    
    def check_lead_lag_signal(self, row: pd.Series, related_data: Dict) -> Optional[Signal]:
        """
        LEAD-LAG strategy: Trade correlation divergences.
        
        Example: If EURUSD moves but GBPUSD lags, expect catch-up
        
        MUST MATCH: signals/multi_alpha_engine.py lead_lag logic
        """
        pass
    
    def is_valid_session(self, timestamp: datetime, symbol: str, asset_class: str) -> Tuple[bool, str]:
        """
        Session filter matching V5 config - ASSET CLASS SPECIFIC.
        
        Uses SESSION_CONFIG values from actual config files.
        """
        hour_utc = timestamp.hour + timestamp.minute / 60
        
        config = self.SESSION_CONFIG.get(asset_class, self.SESSION_CONFIG.get('forex'))
        
        # Check blackout first
        if config.get('blackout'):
            start, end = config['blackout']
            if start <= hour_utc < end:
                return False, f"blackout_{asset_class}"
        
        # Check primary window
        if config.get('primary'):
            start, end = config['primary']
            if start <= hour_utc < end:
                return True, f"primary_{asset_class}"
        
        # Check secondary window
        if config.get('secondary'):
            start, end = config['secondary']
            if start <= hour_utc < end:
                return True, f"secondary_{asset_class}"
        
        # Crypto allows 24/7 with penalty
        if asset_class == 'crypto':
            return True, "crypto_off_hours"  # Apply 0.85x confidence penalty
        
        return False, f"outside_session_{asset_class}"
    
    def get_confidence_penalty(self, asset_class: str, session_status: str) -> float:
        """Return confidence multiplier based on session."""
        if session_status == "crypto_off_hours":
            return 0.85
        return 1.0
    
    def calculate_sl_tp(self, entry: float, direction: int, atr: float, 
                        symbol: str, asset_class: str) -> Tuple[float, float]:
        """
        Calculate SL/TP using asset-class specific ATR multipliers.
        
        Uses ATR_CONFIG and ATR_PAIR_OVERRIDE from actual config files.
        """
        # Check pair-specific override first
        if symbol in self.ATR_PAIR_OVERRIDE:
            sl_mult = self.ATR_PAIR_OVERRIDE[symbol]
            tp_mult = sl_mult * 2  # Maintain R:R ratio
        else:
            # Get asset-class config
            config_key = self._get_atr_config_key(symbol, asset_class)
            config = self.ATR_CONFIG.get(config_key, self.ATR_CONFIG['forex'])
            sl_mult = config['sl']
            tp_mult = config['tp']
        
        if direction == 1:  # Long
            sl = entry - (atr * sl_mult)
            tp = entry + (atr * tp_mult)
        else:  # Short
            sl = entry + (atr * sl_mult)
            tp = entry - (atr * tp_mult)
        
        return sl, tp
    
    def _get_atr_config_key(self, symbol: str, asset_class: str) -> str:
        """Map symbol/asset class to ATR config key."""
        if 'XAG' in symbol:
            return 'metals_silver'
        if asset_class == 'index':
            # Would need regime detection to choose mean_rev vs trend
            return 'indices_trend'  # Default
        if asset_class == 'stock':
            # Would need symbol classification
            return 'stocks_stable'  # Default
        return asset_class
    
    def generate_signals(self, data: Dict[str, pd.DataFrame]) -> List[Signal]:
        """
        Generate all signals for backtest period.
        """
        signals = []
        
        for symbol, df in data.items():
            for i in range(50, len(df)):  # Start after warmup
                row = df.iloc[i]
                prev_row = df.iloc[i-1]
                
                # Check session filter
                is_valid, session = self.is_valid_session(row.name)
                if not is_valid:
                    continue
                
                # Detect regime
                regime = self.detect_regime(row)
                
                # Check each strategy based on regime
                signal = None
                
                if regime in [Regime.STRONG_TREND_UP, Regime.STRONG_TREND_DOWN, 
                              Regime.TRENDING_UP, Regime.TRENDING_DOWN]:
                    signal = self.check_trend_signal(row, regime)
                
                if regime == Regime.RANGING:
                    signal = self.check_mean_reversion_signal(row, regime)
                
                if signal is None:
                    signal = self.check_breakout_signal(row, regime)
                
                if signal:
                    signals.append(signal)
        
        return signals
```

### Phase 3: Execution Simulation

```python
# Location: scripts/backtest/execution_sim.py

"""
Simulate trade execution with realistic costs.

CRITICAL: Include ALL costs that eat into edge:
- Spread (per symbol, per session)
- Slippage (0.5 pip estimate)
- Commission (if applicable)
- Swap/financing (for overnight holds)
"""

@dataclass
class Trade:
    signal: Signal
    entry_time: datetime
    entry_price: float
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None  # "TP", "SL", "TIMEOUT"
    pnl: Optional[float] = None
    pnl_pct: Optional[float] = None
    costs: Optional[float] = None

class ExecutionSimulator:
    """
    Simulate realistic trade execution.
    """
    
    # Realistic spreads by symbol (in pips)
    SPREADS = {
        "EURUSD": 1.0, "GBPUSD": 1.2, "USDJPY": 1.0, "AUDUSD": 1.2,
        "USDCAD": 1.5, "USDCHF": 1.5, "EURJPY": 1.5, "GBPJPY": 2.0,
        "CADJPY": 2.0, "AUDJPY": 2.0, "EURGBP": 1.5, "EURCHF": 2.0,
        "BTCUSD": 50.0, "ETHUSD": 3.0, "SOLUSD": 0.5, "XRPUSD": 0.01,
        "US30": 3.0, "SPX500": 0.5, "NAS100": 1.5,
        "XAUUSD": 3.0, "XAGUSD": 3.0
    }
    
    SLIPPAGE_PIPS = 0.5
    
    def __init__(self, initial_balance: float = 10000.0, risk_per_trade: float = 0.005):
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.risk_per_trade = risk_per_trade
        self.trades: List[Trade] = []
        self.equity_curve: List[Tuple[datetime, float]] = []
    
    def get_spread_cost(self, symbol: str, direction: int) -> float:
        """Get spread cost in price terms."""
        pass
    
    def calculate_position_size(self, entry: float, sl: float, symbol: str) -> float:
        """
        Calculate position size based on risk.
        Risk = 0.5% of balance
        """
        risk_amount = self.balance * self.risk_per_trade
        sl_distance = abs(entry - sl)
        # Convert to lots based on symbol pip value
        pass
    
    def simulate_trade(self, signal: Signal, future_data: pd.DataFrame) -> Trade:
        """
        Simulate single trade execution.
        
        1. Apply spread to entry
        2. Apply slippage
        3. Walk forward through data
        4. Exit on TP, SL, or timeout
        5. Calculate P&L after costs
        """
        pass
    
    def run_backtest(self, signals: List[Signal], data: Dict[str, pd.DataFrame]) -> List[Trade]:
        """
        Run full backtest simulation.
        """
        for signal in sorted(signals, key=lambda s: s.timestamp):
            trade = self.simulate_trade(signal, data[signal.symbol])
            self.trades.append(trade)
            self.balance += trade.pnl
            self.equity_curve.append((trade.exit_time, self.balance))
        
        return self.trades
```

### Phase 4: Performance Analysis

```python
# Location: scripts/backtest/analysis.py

"""
Comprehensive performance analysis.

OUTPUT MUST INCLUDE:
1. Overall metrics (win rate, profit factor, Sharpe, max DD)
2. Per-strategy breakdown
3. Per-symbol breakdown
4. Per-session breakdown
5. Monthly return distribution
6. Drawdown analysis
7. Statistical significance tests
"""

@dataclass
class PerformanceReport:
    # Overall
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    profit_factor: float
    total_return: float
    total_return_pct: float
    max_drawdown: float
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    avg_trade_pnl: float
    avg_winner: float
    avg_loser: float
    largest_winner: float
    largest_loser: float
    avg_holding_period: timedelta
    
    # By strategy
    strategy_breakdown: Dict[str, Dict]
    
    # By symbol
    symbol_breakdown: Dict[str, Dict]
    
    # By session
    session_breakdown: Dict[str, Dict]
    
    # Time series
    monthly_returns: List[float]
    equity_curve: List[Tuple[datetime, float]]
    drawdown_series: List[Tuple[datetime, float]]

class PerformanceAnalyzer:
    def __init__(self, trades: List[Trade], initial_balance: float):
        self.trades = trades
        self.initial_balance = initial_balance
    
    def calculate_metrics(self) -> PerformanceReport:
        """Calculate all performance metrics."""
        pass
    
    def calculate_sharpe(self, returns: List[float], risk_free: float = 0.0) -> float:
        """Annualized Sharpe ratio."""
        pass
    
    def calculate_max_drawdown(self, equity_curve: List[float]) -> Tuple[float, float]:
        """Max drawdown in $ and %."""
        pass
    
    def test_statistical_significance(self) -> Dict:
        """
        Test if results are statistically significant.
        
        - t-test: Is mean return significantly > 0?
        - Minimum trades for significance
        - Confidence intervals
        """
        pass
    
    def generate_report(self) -> str:
        """Generate human-readable report."""
        pass
```

### Phase 5: Main Runner

```python
# Location: scripts/backtest/run_backtest.py

"""
Main backtest runner script.

Usage:
    python scripts/backtest/run_backtest.py --config config/gft_account_2.py

Output:
    - Console summary
    - Detailed CSV of all trades
    - Equity curve chart
    - Performance report markdown
"""

import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/h1")
    parser.add_argument("--output-dir", default="backtest_results")
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default="2024-12-31")
    parser.add_argument("--initial-balance", type=float, default=10000)
    parser.add_argument("--risk-per-trade", type=float, default=0.005)
    args = parser.parse_args()
    
    # 1. Load data
    print("Loading data...")
    loader = BacktestDataLoader(args.data_dir)
    data = loader.load_all()
    
    # 2. Generate signals
    print("Generating signals...")
    strategy = MultiAlphaBacktest()
    signals = strategy.generate_signals(data)
    print(f"Generated {len(signals)} signals")
    
    # 3. Simulate execution
    print("Simulating trades...")
    simulator = ExecutionSimulator(args.initial_balance, args.risk_per_trade)
    trades = simulator.run_backtest(signals, data)
    print(f"Executed {len(trades)} trades")
    
    # 4. Analyze performance
    print("Analyzing performance...")
    analyzer = PerformanceAnalyzer(trades, args.initial_balance)
    report = analyzer.calculate_metrics()
    
    # 5. Output results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Console summary
    print("\n" + "="*60)
    print("BACKTEST RESULTS - V5 MULTI-ALPHA STRATEGY")
    print("="*60)
    print(f"Period: {args.start_date} to {args.end_date}")
    print(f"Initial Balance: ${args.initial_balance:,.2f}")
    print()
    print(f"Total Trades: {report.total_trades}")
    print(f"Win Rate: {report.win_rate:.1%}")
    print(f"Profit Factor: {report.profit_factor:.2f}")
    print(f"Total Return: ${report.total_return:,.2f} ({report.total_return_pct:.1%})")
    print(f"Max Drawdown: ${report.max_drawdown:,.2f} ({report.max_drawdown_pct:.1%})")
    print(f"Sharpe Ratio: {report.sharpe_ratio:.2f}")
    print()
    
    # Strategy breakdown
    print("BY STRATEGY:")
    for strat, metrics in report.strategy_breakdown.items():
        print(f"  {strat}: {metrics['trades']} trades, {metrics['win_rate']:.1%} WR, {metrics['pf']:.2f} PF")
    print()
    
    # Symbol breakdown
    print("TOP 5 SYMBOLS:")
    sorted_symbols = sorted(report.symbol_breakdown.items(), key=lambda x: x[1]['pnl'], reverse=True)
    for symbol, metrics in sorted_symbols[:5]:
        print(f"  {symbol}: ${metrics['pnl']:,.2f}, {metrics['win_rate']:.1%} WR")
    print()
    
    print("BOTTOM 5 SYMBOLS:")
    for symbol, metrics in sorted_symbols[-5:]:
        print(f"  {symbol}: ${metrics['pnl']:,.2f}, {metrics['win_rate']:.1%} WR")
    print()
    
    # Statistical significance
    sig = analyzer.test_statistical_significance()
    print(f"Statistical Significance: p-value = {sig['p_value']:.4f}")
    if sig['p_value'] < 0.05:
        print("✓ Results are statistically significant (p < 0.05)")
    else:
        print("✗ Results are NOT statistically significant")
    print()
    
    # Save outputs
    # ... save CSVs, charts, report

    # DECISION LOGIC
    print("="*60)
    print("DECISION:")
    print("="*60)
    
    if report.profit_factor > 1.2 and report.win_rate > 0.50 and sig['p_value'] < 0.05:
        print("✓ EDGE CONFIRMED - Continue live validation")
        print("  Next step: Run on single GFT account for 20-30 more trades")
    elif report.profit_factor > 1.0:
        print("⚠ MARGINAL EDGE - Proceed with caution")
        print("  Consider: Reduce position size, tighten filters")
    else:
        print("✗ NO EDGE DETECTED - STOP LIVE TRADING")
        print("  Action required: Redesign strategy before risking more capital")

if __name__ == "__main__":
    main()
```

---

## CRITICAL VALIDATION REQUIREMENTS

Before trusting backtest results:

### 1. Logic Verification
- [ ] Compare signal generation to live system output
- [ ] Verify regime detection matches live logs
- [ ] Confirm session filter blocks same hours
- [ ] Check SL/TP calculations match live trades

### 2. Data Verification
- [ ] No lookahead bias (using only past data at each timestamp)
- [ ] Proper handling of gaps and missing data
- [ ] Correct timezone handling
- [ ] Accurate spread estimates per symbol

### 3. Execution Verification
- [ ] Spread applied correctly (full spread on entry)
- [ ] Slippage realistic (0.5 pip)
- [ ] Position sizing matches V5 logic
- [ ] Exit logic handles TP/SL correctly

### 4. Results Verification
- [ ] Minimum 500 trades for statistical significance
- [ ] Out-of-sample period is truly untouched
- [ ] No optimization on test data
- [ ] Results stable across different time windows

---

## EXPECTED OUTPUT

After running backtest, you will have:

1. **Clear answer**: Does the multi-alpha strategy have edge?
2. **Strategy breakdown**: Which strategies work? Which lose?
3. **Symbol selection**: Which symbols to keep/drop?
4. **Session analysis**: Are session filters helping?
5. **Risk metrics**: Is drawdown acceptable for prop firm rules?

**If edge confirmed**: Continue live validation toward go-live criteria
**If no edge**: STOP live trading immediately, redesign strategy

---

## SEND TO CLAUDE CODE

Copy this entire document to Claude Code with:

```
Build the V5 backtesting framework as specified. Start with Phase 1 (data loading), 
then implement each phase in order. The goal is to validate whether the current 
multi-alpha strategy has provable edge before continuing live trading.

CRITICAL: The strategy logic MUST match the live V5 system EXACTLY. 
Copy from signals/multi_alpha_engine.py and scripts/start_paper_trading.py.
Do not reinterpret or "improve" the logic - we need to test what's actually running.

After building, run on available historical data and report results.
```
