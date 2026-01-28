#!/usr/bin/env python3
"""
Test 7: Fine-tuning to break 1.0 PF

Best so far: Test 6e (ADX>50, Session, EMA) = 0.91 PF
Try variations to push over 1.0
"""

import logging
import sys
import json
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Dict, Optional
import pandas as pd
import numpy as np

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from scripts.backtest.data_loader import BacktestDataLoader
from scripts.backtest.multi_alpha_backtest import MultiAlphaBacktest, Signal, StrategyType, Regime
from scripts.backtest.execution_sim import ExecutionSimulator
from scripts.backtest.analysis import PerformanceAnalyzer
from config.asset_class_params import get_asset_class, get_atr_multiplier

logger = logging.getLogger(__name__)


@dataclass
class TestConfig:
    name: str
    adx_min: float = 50.0
    session_filter: bool = True
    ema_alignment: bool = True
    # R:R adjustment
    sl_mult: float = 1.0  # SL = ATR * mult
    tp_mult: float = 2.0  # TP = ATR * mult
    # Additional filters
    require_ema_stacked: bool = False  # EMA8 > EMA21 > EMA55 for longs
    min_atr_ratio: float = 0.0  # ATR must be > this ratio of 20-period average


class TunedTrendBacktest(MultiAlphaBacktest):
    """Tuned trend backtest."""

    def __init__(self, config: TestConfig, **kwargs):
        super().__init__(**kwargs)
        self.config = config
        self.stats = {'passed': 0, 'filtered': 0}

    def _in_session(self, ts: datetime) -> bool:
        hour = ts.hour
        return 7 <= hour < 21  # London + NY combined

    def _check_ema_alignment(self, row: pd.Series, direction: int) -> bool:
        close = row['close']
        ema20 = row.get('ema_20', row.get('ema20', close))
        ema50 = row.get('ema_50', row.get('ema50', close))

        if direction == 1:
            return close > ema20 and close > ema50
        else:
            return close < ema20 and close < ema50

    def _check_ema_stacked(self, row: pd.Series, direction: int) -> bool:
        """Check if EMAs are properly stacked (strong trend)."""
        ema8 = row.get('ema_8', row.get('ema8', row['close']))
        ema21 = row.get('ema_21', row.get('ema21', row['close']))
        ema55 = row.get('ema_55', row.get('ema55', row['close']))

        if direction == 1:  # Long: 8 > 21 > 55
            return ema8 > ema21 > ema55
        else:  # Short: 8 < 21 < 55
            return ema8 < ema21 < ema55

    def generate_signals(self, data: Dict[str, pd.DataFrame]) -> List[Signal]:
        all_signals = []
        self.stats = {'passed': 0, 'filtered': 0}

        for symbol in data.keys():
            df = data[symbol]
            if len(df) < 60:
                continue

            for i in range(60, len(df)):
                row = df.iloc[i]
                prev_row = df.iloc[i-1]

                # ADX filter
                adx = row.get('adx', 25)
                if adx < self.config.adx_min:
                    self.stats['filtered'] += 1
                    continue

                # Session filter
                if self.config.session_filter:
                    ts = row.name if hasattr(row, 'name') else datetime.now()
                    if not self._in_session(ts):
                        self.stats['filtered'] += 1
                        continue

                # Get trend signal
                regime, _ = self.detect_regime(row, symbol)
                signal = self.check_trend_signal(row, prev_row, symbol, regime)

                if signal is None:
                    continue

                # EMA alignment
                if self.config.ema_alignment:
                    if not self._check_ema_alignment(row, signal.direction):
                        self.stats['filtered'] += 1
                        continue

                # EMA stacked (stronger filter)
                if self.config.require_ema_stacked:
                    if not self._check_ema_stacked(row, signal.direction):
                        self.stats['filtered'] += 1
                        continue

                # ATR ratio filter
                if self.config.min_atr_ratio > 0:
                    atr = row.get('atr', 0)
                    atr_avg = row.get('atr_sma', atr)
                    if atr_avg > 0 and atr / atr_avg < self.config.min_atr_ratio:
                        self.stats['filtered'] += 1
                        continue

                # Adjust SL/TP based on config
                atr = row.get('atr', row['close'] * 0.01)
                atr_mult = get_atr_multiplier(symbol)
                close = signal.entry_price

                if signal.direction == 1:
                    signal.stop_loss = close - atr * atr_mult * self.config.sl_mult
                    signal.take_profit = close + atr * atr_mult * self.config.tp_mult
                else:
                    signal.stop_loss = close + atr * atr_mult * self.config.sl_mult
                    signal.take_profit = close - atr * atr_mult * self.config.tp_mult

                self.stats['passed'] += 1
                all_signals.append(signal)

        all_signals.sort(key=lambda s: s.timestamp)
        return all_signals


def run_test(config: TestConfig, data: Dict[str, pd.DataFrame]) -> Dict:
    strategy = TunedTrendBacktest(config, enable_all_strategies=True)
    signals = strategy.generate_signals(data)

    if not signals:
        return {'name': config.name, 'total_trades': 0, 'win_rate': 0, 'profit_factor': 0,
                'total_return_pct': 0, 'max_drawdown_pct': 0, 'stats': strategy.stats}

    simulator = ExecutionSimulator(initial_balance=10000.0, risk_per_trade=0.005)
    trades = simulator.run_backtest(signals, data)

    if not trades:
        return {'name': config.name, 'total_trades': 0, 'win_rate': 0, 'profit_factor': 0,
                'total_return_pct': 0, 'max_drawdown_pct': 0, 'stats': strategy.stats}

    analyzer = PerformanceAnalyzer(trades, 10000.0, simulator.equity_curve)
    report = analyzer.calculate_metrics()

    return {
        'name': config.name,
        'total_trades': report.total_trades,
        'win_rate': round(report.win_rate * 100, 1),
        'profit_factor': round(report.profit_factor, 2),
        'total_return_pct': round(report.total_return_pct, 1),
        'max_drawdown_pct': round(report.max_drawdown_pct, 1),
        'stats': strategy.stats,
    }


def main():
    logging.basicConfig(level=logging.WARNING)

    print("\n" + "="*80)
    print("TEST 7: FINE-TUNING TO BREAK 1.0 PROFIT FACTOR")
    print("="*80)

    # Load and prepare data
    loader = BacktestDataLoader("data/m5")
    m5_data = loader.load_all("2025-01-14", "2026-01-31")

    target_symbols = ["USDJPY", "EURJPY", "GBPJPY", "CADJPY", "AUDJPY", "US30", "NAS100"]

    h1_data = {}
    for symbol in target_symbols:
        if symbol in m5_data:
            df = m5_data[symbol]['2025-10-31':].resample('1h').agg({
                'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'
            }).dropna()
            df = loader.add_indicators(df, symbol)
            if 'atr' in df.columns:
                df['atr_sma'] = df['atr'].rolling(20).mean()
            h1_data[symbol] = df

    print(f"Symbols: {list(h1_data.keys())}")

    # Test configurations
    tests = [
        # Baseline from Test 6e
        TestConfig(name="Baseline (ADX>50, Session, EMA)", adx_min=50, sl_mult=1.0, tp_mult=2.0),

        # Try higher ADX
        TestConfig(name="ADX>55", adx_min=55, sl_mult=1.0, tp_mult=2.0),
        TestConfig(name="ADX>60", adx_min=60, sl_mult=1.0, tp_mult=2.0),

        # Try 1:1 R:R (need higher win rate)
        TestConfig(name="ADX>50, 1:1 R:R", adx_min=50, sl_mult=1.0, tp_mult=1.0),

        # Try 1.5:1 R:R
        TestConfig(name="ADX>50, 1.5:1 R:R", adx_min=50, sl_mult=1.0, tp_mult=1.5),

        # Try tighter stops (0.75 ATR)
        TestConfig(name="ADX>50, Tight SL (0.75 ATR)", adx_min=50, sl_mult=0.75, tp_mult=1.5),

        # EMA stacked requirement
        TestConfig(name="ADX>50, EMA Stacked", adx_min=50, require_ema_stacked=True, sl_mult=1.0, tp_mult=2.0),

        # High ATR (volatility filter)
        TestConfig(name="ADX>50, ATR>1.2x avg", adx_min=50, min_atr_ratio=1.2, sl_mult=1.0, tp_mult=2.0),

        # Combination: ADX>55 + Tight SL + 1.5 TP
        TestConfig(name="ADX>55, SL=0.75, TP=1.5", adx_min=55, sl_mult=0.75, tp_mult=1.5),

        # Best combo attempt
        TestConfig(name="ADX>55, EMA Stacked, 1.5:1", adx_min=55, require_ema_stacked=True, sl_mult=1.0, tp_mult=1.5),
    ]

    results = []
    for config in tests:
        result = run_test(config, h1_data)
        results.append(result)

    # Results table
    print("\n" + "="*90)
    print("RESULTS - TEST 7 VARIATIONS")
    print("="*90)
    print(f"{'Test':<45} {'Trades':>7} {'Win%':>7} {'PF':>6} {'Ret%':>8} {'DD%':>7}")
    print("-"*90)

    for r in results:
        pf = r['profit_factor']
        marker = " <-- PROFITABLE!" if pf >= 1.0 else (" *close*" if pf >= 0.95 else "")
        print(f"{r['name'][:45]:<45} {r['total_trades']:>7} {r['win_rate']:>6.1f}% {pf:>5.2f}{marker:>15} {r['total_return_pct']:>7.1f}% {r['max_drawdown_pct']:>6.1f}%")

    print("-"*90)

    # Summary
    profitable = [r for r in results if r['profit_factor'] >= 1.0]
    close_to_profitable = [r for r in results if 0.95 <= r['profit_factor'] < 1.0]

    if profitable:
        print(f"\n*** PROFITABLE CONFIGURATIONS FOUND: {len(profitable)} ***")
        for p in sorted(profitable, key=lambda x: -x['profit_factor']):
            print(f"  {p['name']}: PF={p['profit_factor']:.2f}, WR={p['win_rate']:.1f}%, {p['total_trades']} trades")
    else:
        print("\nNo profitable configuration found yet.")

    if close_to_profitable:
        print(f"\nClose to profitable (PF 0.95-0.99): {len(close_to_profitable)}")
        for c in close_to_profitable:
            print(f"  {c['name']}: PF={c['profit_factor']:.2f}")

    best = max(results, key=lambda x: x['profit_factor'])
    print(f"\nBest overall: {best['name']} (PF: {best['profit_factor']:.2f})")

    # Save
    output = Path("backtest_results/test7_fine_tuning.json")
    with open(output, 'w') as f:
        json.dump({'results': results, 'profitable': len(profitable)}, f, indent=2, default=str)
    print(f"\nSaved to {output}")

    return 0 if profitable else 1


if __name__ == "__main__":
    sys.exit(main())
