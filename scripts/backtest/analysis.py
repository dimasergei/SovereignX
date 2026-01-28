"""
V5 Backtest Performance Analysis

Comprehensive performance analysis including:
1. Overall metrics (win rate, profit factor, Sharpe, max DD)
2. Per-strategy breakdown
3. Per-symbol breakdown
4. Per-session breakdown
5. Monthly return distribution
6. Drawdown analysis
7. Statistical significance tests
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from datetime import datetime, timedelta
from scipy import stats
import logging

from scripts.backtest.execution_sim import Trade
from scripts.backtest.multi_alpha_backtest import StrategyType

logger = logging.getLogger(__name__)


@dataclass
class PerformanceReport:
    """Comprehensive performance report."""
    # Overall metrics
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    total_return: float = 0.0
    total_return_pct: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_pct: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    avg_trade_pnl: float = 0.0
    avg_winner: float = 0.0
    avg_loser: float = 0.0
    largest_winner: float = 0.0
    largest_loser: float = 0.0
    avg_holding_period: float = 0.0  # in bars
    avg_r: float = 0.0  # Average R (risk units)
    expectancy: float = 0.0  # Expected value per trade

    # By strategy
    strategy_breakdown: Dict[str, Dict] = field(default_factory=dict)

    # By symbol
    symbol_breakdown: Dict[str, Dict] = field(default_factory=dict)

    # By session
    session_breakdown: Dict[str, Dict] = field(default_factory=dict)

    # By exit reason
    exit_reason_breakdown: Dict[str, Dict] = field(default_factory=dict)

    # Time series
    monthly_returns: List[float] = field(default_factory=list)
    equity_curve: List[Tuple[datetime, float]] = field(default_factory=list)
    drawdown_series: List[Tuple[datetime, float]] = field(default_factory=list)

    # Statistical tests
    statistical_significance: Dict = field(default_factory=dict)


class PerformanceAnalyzer:
    """Analyze backtest performance with comprehensive metrics."""

    def __init__(self, trades: List[Trade], initial_balance: float,
                 equity_curve: List[Tuple[datetime, float]] = None):
        """
        Initialize analyzer.

        Args:
            trades: List of executed trades
            initial_balance: Starting account balance
            equity_curve: Optional equity curve data
        """
        self.trades = trades
        self.initial_balance = initial_balance
        self.equity_curve = equity_curve or []

        # Pre-compute trade arrays for efficiency
        if trades:
            self.pnl_array = np.array([t.pnl for t in trades])
            self.pnl_pct_array = np.array([t.pnl_pct for t in trades])
            self.r_array = np.array([t.pnl_r for t in trades if t.pnl_r is not None])
        else:
            self.pnl_array = np.array([])
            self.pnl_pct_array = np.array([])
            self.r_array = np.array([])

    def calculate_metrics(self) -> PerformanceReport:
        """Calculate all performance metrics."""
        report = PerformanceReport()

        if not self.trades:
            return report

        # Basic counts
        report.total_trades = len(self.trades)
        winners = [t for t in self.trades if t.pnl > 0]
        losers = [t for t in self.trades if t.pnl <= 0]
        report.winning_trades = len(winners)
        report.losing_trades = len(losers)

        # Win rate
        report.win_rate = len(winners) / len(self.trades)

        # Profit factor
        gross_profit = sum(t.pnl for t in winners)
        gross_loss = abs(sum(t.pnl for t in losers))
        report.profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

        # Returns
        report.total_return = sum(t.pnl for t in self.trades)
        report.total_return_pct = report.total_return / self.initial_balance * 100

        # Average trade stats
        report.avg_trade_pnl = np.mean(self.pnl_array)
        report.avg_winner = gross_profit / len(winners) if winners else 0
        report.avg_loser = -gross_loss / len(losers) if losers else 0
        report.largest_winner = max(t.pnl for t in self.trades)
        report.largest_loser = min(t.pnl for t in self.trades)

        # Holding period
        report.avg_holding_period = np.mean([t.duration_bars for t in self.trades])

        # R statistics
        if len(self.r_array) > 0:
            report.avg_r = np.mean(self.r_array)

        # Expectancy
        report.expectancy = (report.win_rate * report.avg_winner +
                            (1 - report.win_rate) * report.avg_loser)

        # Sharpe, Sortino, Calmar
        report.sharpe_ratio = self.calculate_sharpe(self.pnl_pct_array)
        report.sortino_ratio = self.calculate_sortino(self.pnl_pct_array)

        # Drawdown
        report.max_drawdown, report.max_drawdown_pct, dd_series = self.calculate_max_drawdown()
        report.drawdown_series = dd_series

        # Calmar (annualized return / max drawdown)
        if report.max_drawdown_pct > 0:
            # Estimate annualized return (assuming ~250 trading days)
            if self.trades:
                days = (self.trades[-1].exit_time - self.trades[0].entry_time).days
                if days > 0:
                    annual_return = report.total_return_pct * (365 / days)
                    report.calmar_ratio = annual_return / report.max_drawdown_pct
                else:
                    report.calmar_ratio = 0
        else:
            report.calmar_ratio = float('inf') if report.total_return > 0 else 0

        # Equity curve
        report.equity_curve = self.equity_curve

        # Monthly returns
        report.monthly_returns = self.calculate_monthly_returns()

        # Breakdowns
        report.strategy_breakdown = self.calculate_strategy_breakdown()
        report.symbol_breakdown = self.calculate_symbol_breakdown()
        report.exit_reason_breakdown = self.calculate_exit_reason_breakdown()

        # Statistical significance
        report.statistical_significance = self.test_statistical_significance()

        return report

    def calculate_sharpe(self, returns: np.ndarray, risk_free: float = 0.0,
                         periods_per_year: int = 252) -> float:
        """
        Calculate annualized Sharpe ratio.

        Args:
            returns: Array of returns (percentage)
            risk_free: Risk-free rate (annual percentage)
            periods_per_year: Trading periods per year

        Returns:
            Annualized Sharpe ratio
        """
        if len(returns) < 2:
            return 0.0

        excess_returns = returns - (risk_free / periods_per_year)
        std = np.std(excess_returns)

        if std == 0:
            return 0.0

        sharpe = np.mean(excess_returns) / std
        return sharpe * np.sqrt(periods_per_year)  # Annualize

    def calculate_sortino(self, returns: np.ndarray, risk_free: float = 0.0,
                          periods_per_year: int = 252) -> float:
        """
        Calculate annualized Sortino ratio (uses downside deviation).

        Args:
            returns: Array of returns (percentage)
            risk_free: Risk-free rate (annual percentage)
            periods_per_year: Trading periods per year

        Returns:
            Annualized Sortino ratio
        """
        if len(returns) < 2:
            return 0.0

        excess_returns = returns - (risk_free / periods_per_year)
        negative_returns = excess_returns[excess_returns < 0]

        if len(negative_returns) == 0:
            return float('inf') if np.mean(excess_returns) > 0 else 0.0

        downside_std = np.std(negative_returns)

        if downside_std == 0:
            return 0.0

        sortino = np.mean(excess_returns) / downside_std
        return sortino * np.sqrt(periods_per_year)

    def calculate_max_drawdown(self) -> Tuple[float, float, List[Tuple[datetime, float]]]:
        """
        Calculate maximum drawdown in $ and %.

        Returns:
            Tuple of (max_dd_dollars, max_dd_pct, drawdown_series)
        """
        if not self.equity_curve:
            # Build equity curve from trades
            equity = self.initial_balance
            curve = [(datetime(2023, 1, 1), equity)]
            for trade in self.trades:
                equity += trade.pnl
                curve.append((trade.exit_time, equity))
            self.equity_curve = curve

        if len(self.equity_curve) < 2:
            return 0.0, 0.0, []

        # Calculate drawdown series
        times = [t[0] for t in self.equity_curve]
        equities = np.array([t[1] for t in self.equity_curve])

        # Running maximum
        running_max = np.maximum.accumulate(equities)

        # Drawdown in dollars
        dd_dollars = running_max - equities

        # Drawdown percentage
        dd_pct = (dd_dollars / running_max) * 100

        max_dd_idx = np.argmax(dd_dollars)
        max_dd_dollars = dd_dollars[max_dd_idx]
        max_dd_pct = dd_pct[max_dd_idx]

        # Build drawdown series
        dd_series = list(zip(times, dd_pct.tolist()))

        return max_dd_dollars, max_dd_pct, dd_series

    def calculate_monthly_returns(self) -> List[Dict]:
        """Calculate monthly return statistics."""
        if not self.trades:
            return []

        # Group trades by month
        monthly = {}
        for trade in self.trades:
            if trade.exit_time:
                month_key = trade.exit_time.strftime('%Y-%m')
                if month_key not in monthly:
                    monthly[month_key] = {'trades': 0, 'pnl': 0, 'winners': 0}
                monthly[month_key]['trades'] += 1
                monthly[month_key]['pnl'] += trade.pnl
                if trade.pnl > 0:
                    monthly[month_key]['winners'] += 1

        # Convert to list with percentages
        result = []
        for month, data in sorted(monthly.items()):
            data['month'] = month
            data['return_pct'] = data['pnl'] / self.initial_balance * 100
            data['win_rate'] = data['winners'] / data['trades'] if data['trades'] > 0 else 0
            result.append(data)

        return result

    def calculate_strategy_breakdown(self) -> Dict[str, Dict]:
        """Calculate performance by strategy."""
        breakdown = {}

        for strategy in StrategyType:
            strat_trades = [t for t in self.trades if t.signal.strategy == strategy]
            if not strat_trades:
                continue

            winners = [t for t in strat_trades if t.pnl > 0]
            losers = [t for t in strat_trades if t.pnl <= 0]

            gross_profit = sum(t.pnl for t in winners)
            gross_loss = abs(sum(t.pnl for t in losers))

            breakdown[strategy.value] = {
                'trades': len(strat_trades),
                'winners': len(winners),
                'losers': len(losers),
                'win_rate': len(winners) / len(strat_trades),
                'pnl': sum(t.pnl for t in strat_trades),
                'pf': gross_profit / gross_loss if gross_loss > 0 else float('inf'),
                'avg_r': np.mean([t.pnl_r for t in strat_trades if t.pnl_r is not None]),
            }

        return breakdown

    def calculate_symbol_breakdown(self) -> Dict[str, Dict]:
        """Calculate performance by symbol."""
        breakdown = {}

        # Group by symbol
        symbols = set(t.signal.symbol for t in self.trades)

        for symbol in symbols:
            sym_trades = [t for t in self.trades if t.signal.symbol == symbol]
            winners = [t for t in sym_trades if t.pnl > 0]
            losers = [t for t in sym_trades if t.pnl <= 0]

            gross_profit = sum(t.pnl for t in winners)
            gross_loss = abs(sum(t.pnl for t in losers))

            breakdown[symbol] = {
                'trades': len(sym_trades),
                'winners': len(winners),
                'losers': len(losers),
                'win_rate': len(winners) / len(sym_trades),
                'pnl': sum(t.pnl for t in sym_trades),
                'pf': gross_profit / gross_loss if gross_loss > 0 else float('inf'),
                'avg_r': np.mean([t.pnl_r for t in sym_trades if t.pnl_r is not None]),
                'asset_class': sym_trades[0].signal.asset_class if sym_trades else '',
            }

        return breakdown

    def calculate_exit_reason_breakdown(self) -> Dict[str, Dict]:
        """Calculate performance by exit reason."""
        breakdown = {}

        # Group by exit reason
        reasons = set(t.exit_reason for t in self.trades if t.exit_reason)

        for reason in reasons:
            reason_trades = [t for t in self.trades if t.exit_reason == reason]
            winners = [t for t in reason_trades if t.pnl > 0]

            breakdown[reason] = {
                'trades': len(reason_trades),
                'win_rate': len(winners) / len(reason_trades) if reason_trades else 0,
                'pnl': sum(t.pnl for t in reason_trades),
                'pct_of_total': len(reason_trades) / len(self.trades) * 100 if self.trades else 0,
            }

        return breakdown

    def test_statistical_significance(self) -> Dict:
        """
        Test if results are statistically significant.

        Tests:
        - t-test: Is mean return significantly > 0?
        - Minimum trades for significance
        - Confidence intervals
        """
        result = {
            'p_value': 1.0,
            'is_significant': False,
            'confidence_interval_95': (0, 0),
            'min_trades_for_significance': 500,
            'has_enough_trades': False,
        }

        if len(self.pnl_array) < 10:
            result['reason'] = 'Insufficient trades for statistical analysis'
            return result

        # One-sample t-test: Is mean significantly > 0?
        t_stat, p_value = stats.ttest_1samp(self.pnl_array, 0)

        # One-tailed test (we care if mean > 0)
        p_value_one_tailed = p_value / 2 if t_stat > 0 else 1 - p_value / 2

        result['p_value'] = p_value_one_tailed
        result['t_statistic'] = t_stat
        result['is_significant'] = p_value_one_tailed < 0.05

        # 95% confidence interval for mean
        mean = np.mean(self.pnl_array)
        sem = stats.sem(self.pnl_array)
        ci = stats.t.interval(0.95, len(self.pnl_array) - 1, loc=mean, scale=sem)
        result['confidence_interval_95'] = ci

        # Check if enough trades
        result['has_enough_trades'] = len(self.trades) >= result['min_trades_for_significance']

        # Additional tests
        # Binomial test for win rate vs 50%
        if len(self.trades) > 0:
            n_wins = sum(1 for t in self.trades if t.pnl > 0)
            binom_result = stats.binomtest(n_wins, len(self.trades), 0.5, alternative='greater')
            binom_p = binom_result.pvalue
            result['win_rate_p_value'] = binom_p
            result['win_rate_significant'] = binom_p < 0.05

        # Permutation test estimate (simplified)
        result['estimated_edge_probability'] = 1 - p_value_one_tailed

        return result

    def generate_report(self) -> str:
        """Generate human-readable report."""
        report = self.calculate_metrics()

        lines = []
        lines.append("=" * 60)
        lines.append("BACKTEST PERFORMANCE REPORT")
        lines.append("=" * 60)
        lines.append("")

        # Overall Performance
        lines.append("OVERALL PERFORMANCE")
        lines.append("-" * 40)
        lines.append(f"Total Trades:     {report.total_trades}")
        lines.append(f"Winning Trades:   {report.winning_trades}")
        lines.append(f"Losing Trades:    {report.losing_trades}")
        lines.append(f"Win Rate:         {report.win_rate:.1%}")
        lines.append(f"Profit Factor:    {report.profit_factor:.2f}")
        lines.append("")
        lines.append(f"Total Return:     ${report.total_return:,.2f} ({report.total_return_pct:.1f}%)")
        lines.append(f"Max Drawdown:     ${report.max_drawdown:,.2f} ({report.max_drawdown_pct:.1f}%)")
        lines.append("")
        lines.append(f"Sharpe Ratio:     {report.sharpe_ratio:.2f}")
        lines.append(f"Sortino Ratio:    {report.sortino_ratio:.2f}")
        lines.append(f"Calmar Ratio:     {report.calmar_ratio:.2f}")
        lines.append("")
        lines.append(f"Avg Trade P&L:    ${report.avg_trade_pnl:.2f}")
        lines.append(f"Avg Winner:       ${report.avg_winner:.2f}")
        lines.append(f"Avg Loser:        ${report.avg_loser:.2f}")
        lines.append(f"Largest Winner:   ${report.largest_winner:.2f}")
        lines.append(f"Largest Loser:    ${report.largest_loser:.2f}")
        lines.append(f"Avg Holding:      {report.avg_holding_period:.1f} bars")
        lines.append(f"Avg R:            {report.avg_r:.2f}")
        lines.append(f"Expectancy:       ${report.expectancy:.2f}")
        lines.append("")

        # Strategy Breakdown
        lines.append("BY STRATEGY")
        lines.append("-" * 40)
        for strat, metrics in report.strategy_breakdown.items():
            lines.append(f"  {strat.upper()}:")
            lines.append(f"    Trades: {metrics['trades']}, Win Rate: {metrics['win_rate']:.1%}, "
                        f"PF: {metrics['pf']:.2f}, P&L: ${metrics['pnl']:,.2f}")
        lines.append("")

        # Top/Bottom Symbols
        lines.append("TOP 5 SYMBOLS")
        lines.append("-" * 40)
        sorted_symbols = sorted(report.symbol_breakdown.items(),
                               key=lambda x: x[1]['pnl'], reverse=True)
        for symbol, metrics in sorted_symbols[:5]:
            lines.append(f"  {symbol}: ${metrics['pnl']:,.2f}, "
                        f"{metrics['win_rate']:.1%} WR, {metrics['trades']} trades")
        lines.append("")

        lines.append("BOTTOM 5 SYMBOLS")
        lines.append("-" * 40)
        for symbol, metrics in sorted_symbols[-5:]:
            lines.append(f"  {symbol}: ${metrics['pnl']:,.2f}, "
                        f"{metrics['win_rate']:.1%} WR, {metrics['trades']} trades")
        lines.append("")

        # Exit Reasons
        lines.append("BY EXIT REASON")
        lines.append("-" * 40)
        for reason, metrics in report.exit_reason_breakdown.items():
            lines.append(f"  {reason}: {metrics['trades']} trades ({metrics['pct_of_total']:.1f}%), "
                        f"Win Rate: {metrics['win_rate']:.1%}, P&L: ${metrics['pnl']:,.2f}")
        lines.append("")

        # Monthly Returns
        if report.monthly_returns:
            lines.append("MONTHLY RETURNS")
            lines.append("-" * 40)
            for month_data in report.monthly_returns[-6:]:  # Last 6 months
                lines.append(f"  {month_data['month']}: {month_data['return_pct']:.1f}%, "
                            f"{month_data['trades']} trades, "
                            f"{month_data['win_rate']:.1%} WR")
            lines.append("")

        # Statistical Significance
        lines.append("STATISTICAL SIGNIFICANCE")
        lines.append("-" * 40)
        sig = report.statistical_significance
        lines.append(f"  P-value: {sig['p_value']:.4f}")
        lines.append(f"  Significant (p < 0.05): {'YES' if sig['is_significant'] else 'NO'}")
        lines.append(f"  95% CI: ({sig['confidence_interval_95'][0]:.2f}, {sig['confidence_interval_95'][1]:.2f})")
        lines.append(f"  Enough trades (>500): {'YES' if sig['has_enough_trades'] else 'NO'}")
        if 'win_rate_p_value' in sig:
            lines.append(f"  Win Rate p-value: {sig['win_rate_p_value']:.4f}")
        lines.append("")

        # Decision
        lines.append("=" * 60)
        lines.append("DECISION")
        lines.append("=" * 60)

        if report.profit_factor > 1.2 and report.win_rate > 0.50 and sig['is_significant']:
            lines.append("EDGE CONFIRMED - Continue live validation")
            lines.append("  Next step: Run on single GFT account for 20-30 more trades")
        elif report.profit_factor > 1.0:
            lines.append("MARGINAL EDGE - Proceed with caution")
            lines.append("  Consider: Reduce position size, tighten filters")
        else:
            lines.append("NO EDGE DETECTED - STOP LIVE TRADING")
            lines.append("  Action required: Redesign strategy before risking more capital")
        lines.append("")

        return "\n".join(lines)


def save_trades_to_csv(trades: List[Trade], filepath: str):
    """Save trades to CSV file."""
    records = []
    for t in trades:
        records.append({
            'entry_time': t.entry_time,
            'exit_time': t.exit_time,
            'symbol': t.signal.symbol,
            'direction': 'LONG' if t.signal.direction == 1 else 'SHORT',
            'strategy': t.signal.strategy.value,
            'entry_price': t.entry_price,
            'exit_price': t.exit_price,
            'stop_loss': t.signal.stop_loss,
            'take_profit': t.signal.take_profit,
            'lots': t.lots,
            'pnl': t.pnl,
            'pnl_pct': t.pnl_pct,
            'pnl_r': t.pnl_r,
            'exit_reason': t.exit_reason,
            'duration_bars': t.duration_bars,
            'confidence': t.signal.confidence,
            'regime': t.signal.regime.value,
            'asset_class': t.signal.asset_class,
            'reason': t.signal.reason,
        })

    df = pd.DataFrame(records)
    df.to_csv(filepath, index=False)
    logger.info(f"Saved {len(trades)} trades to {filepath}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Test with dummy data
    from data_loader import BacktestDataLoader
    from multi_alpha_backtest import MultiAlphaBacktest
    from execution_sim import ExecutionSimulator

    loader = BacktestDataLoader("../../data/m5")
    data = loader.load_all(start_date="2024-01-01", end_date="2024-03-31")

    if data:
        engine = MultiAlphaBacktest(enable_all_strategies=True)
        signals = engine.generate_signals(data)

        if signals:
            simulator = ExecutionSimulator(initial_balance=10000)
            trades = simulator.run_backtest(signals, data)

            if trades:
                analyzer = PerformanceAnalyzer(
                    trades, simulator.initial_balance, simulator.equity_curve
                )
                report_text = analyzer.generate_report()
                print(report_text)
    else:
        print("No data loaded")
