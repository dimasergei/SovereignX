"""
V5 Multi-Alpha Strategy Backtesting Framework

CRITICAL: Uses M5 timeframe to match live production exactly.
Live system: bots/gft_bot.py fetches 500 M5 bars for strategy decisions.

This module provides comprehensive backtesting for the V5 trading system.

Components:
- data_loader: Load and prepare historical M5 data with indicators
- multi_alpha_backtest: Strategy implementation (Trend, Mean Reversion, Breakout, Lead-Lag)
- execution_sim: Realistic trade execution simulation with costs
- analysis: Performance analysis and statistical significance testing
- run_backtest: Main runner script

Usage:
    python -m scripts.backtest.run_backtest --data-dir data/m5

    Or programmatically:
    >>> from scripts.backtest import BacktestDataLoader, MultiAlphaBacktest, ExecutionSimulator
    >>> loader = BacktestDataLoader("data/m5")
    >>> data = loader.load_all()
    >>> engine = MultiAlphaBacktest()
    >>> signals = engine.generate_signals(data)
    >>> simulator = ExecutionSimulator()
    >>> trades = simulator.run_backtest(signals, data)
"""

from scripts.backtest.data_loader import BacktestDataLoader
from scripts.backtest.multi_alpha_backtest import MultiAlphaBacktest, Signal, StrategyType, Regime
from scripts.backtest.execution_sim import ExecutionSimulator, Trade
from scripts.backtest.analysis import PerformanceAnalyzer, PerformanceReport, save_trades_to_csv

__all__ = [
    'BacktestDataLoader',
    'MultiAlphaBacktest',
    'ExecutionSimulator',
    'PerformanceAnalyzer',
    'Signal',
    'Trade',
    'StrategyType',
    'Regime',
    'PerformanceReport',
    'save_trades_to_csv',
]
