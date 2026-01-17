"""
Session Report - Trading session analytics and reporting.

Tracks all trades, signals, and risk metrics during a trading session.
Generates reports on shutdown, daily reset, or manual command.
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, date
from pathlib import Path
from typing import Dict, List, Optional, Any

logger = logging.getLogger(__name__)


@dataclass
class TradeRecord:
    """Record of a single trade."""
    symbol: str
    direction: str  # buy/sell
    entry_time: datetime
    entry_price: float
    lot_size: float
    sl: float
    tp: float
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    pnl: float = 0.0
    pnl_pct: float = 0.0
    duration_minutes: int = 0
    exit_reason: Optional[str] = None  # tp_hit, sl_hit, manual, expired
    strategy: Optional[str] = None  # crypto_range, forex_breakout, etc.
    regime: Optional[str] = None  # trending_up, ranging, choppy
    adx: Optional[float] = None
    ticket: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dict."""
        d = asdict(self)
        # Convert datetime to ISO string
        if d['entry_time']:
            d['entry_time'] = d['entry_time'].isoformat()
        if d['exit_time']:
            d['exit_time'] = d['exit_time'].isoformat()
        return d


@dataclass
class SignalRecord:
    """Record of a generated signal."""
    timestamp: datetime
    symbol: str
    direction: str
    entry_price: float
    strategy: str
    regime: str
    adx: float
    outcome: str  # placed, rejected_price, rejected_trend, filled, expired
    rejection_reason: Optional[str] = None
    lot_size: Optional[float] = None
    sl: Optional[float] = None
    tp: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dict."""
        d = asdict(self)
        if d['timestamp']:
            d['timestamp'] = d['timestamp'].isoformat()
        return d


@dataclass
class SessionReport:
    """Complete session report with all metrics."""
    account: str
    session_start: datetime
    session_end: datetime
    starting_balance: float
    ending_balance: float
    net_pnl: float
    net_pnl_pct: float

    # Trade stats
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    largest_win: float = 0.0
    largest_loss: float = 0.0
    avg_duration_minutes: float = 0.0

    # Signal stats
    total_signals: int = 0
    signals_placed: int = 0
    signals_rejected: int = 0
    signals_filled: int = 0
    signals_expired: int = 0
    rejection_breakdown: Dict[str, int] = field(default_factory=dict)

    # By strategy
    strategy_breakdown: Dict[str, Dict] = field(default_factory=dict)

    # By symbol
    symbol_breakdown: Dict[str, Dict] = field(default_factory=dict)

    # Risk metrics
    max_drawdown_pct: float = 0.0
    max_concurrent_positions: int = 0
    avg_position_size_pct: float = 0.0

    # Raw data
    trades: List[TradeRecord] = field(default_factory=list)
    signals: List[SignalRecord] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dict."""
        d = {
            'account': self.account,
            'session_start': self.session_start.isoformat() if self.session_start else None,
            'session_end': self.session_end.isoformat() if self.session_end else None,
            'starting_balance': self.starting_balance,
            'ending_balance': self.ending_balance,
            'net_pnl': self.net_pnl,
            'net_pnl_pct': self.net_pnl_pct,
            'total_trades': self.total_trades,
            'winning_trades': self.winning_trades,
            'losing_trades': self.losing_trades,
            'win_rate': self.win_rate,
            'profit_factor': self.profit_factor,
            'avg_win': self.avg_win,
            'avg_loss': self.avg_loss,
            'largest_win': self.largest_win,
            'largest_loss': self.largest_loss,
            'avg_duration_minutes': self.avg_duration_minutes,
            'total_signals': self.total_signals,
            'signals_placed': self.signals_placed,
            'signals_rejected': self.signals_rejected,
            'signals_filled': self.signals_filled,
            'signals_expired': self.signals_expired,
            'rejection_breakdown': self.rejection_breakdown,
            'strategy_breakdown': self.strategy_breakdown,
            'symbol_breakdown': self.symbol_breakdown,
            'max_drawdown_pct': self.max_drawdown_pct,
            'max_concurrent_positions': self.max_concurrent_positions,
            'avg_position_size_pct': self.avg_position_size_pct,
            'trades': [t.to_dict() for t in self.trades],
            'signals': [s.to_dict() for s in self.signals],
        }
        return d


class SessionReporter:
    """
    Tracks session activity and generates reports.

    Usage:
        reporter = SessionReporter(account_name="GFT_10K_1", starting_balance=10000.0)
        reporter.log_signal(...)
        reporter.log_trade_open(...)
        reporter.log_trade_close(...)
        report = reporter.generate_report()
    """

    def __init__(
        self,
        account_name: str,
        starting_balance: float,
        reports_dir: str = "reports"
    ):
        """
        Initialize session reporter.

        Args:
            account_name: Account identifier (e.g., GFT_10K_1)
            starting_balance: Account balance at session start
            reports_dir: Directory to save report files
        """
        self.account_name = account_name
        self.starting_balance = starting_balance
        self.current_balance = starting_balance
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        self.session_start = datetime.now()
        self.trades: List[TradeRecord] = []
        self.open_trades: Dict[str, TradeRecord] = {}  # symbol -> TradeRecord
        self.signals: List[SignalRecord] = []

        # Tracking metrics
        self.max_drawdown_pct = 0.0
        self.peak_balance = starting_balance
        self.max_concurrent_positions = 0
        self.position_sizes: List[float] = []  # Track position sizes as % of balance

        logger.info(f"SessionReporter initialized for {account_name} with ${starting_balance:.2f}")

    def log_signal(
        self,
        symbol: str,
        direction: str,
        entry_price: float,
        strategy: str,
        regime: str,
        adx: float,
        outcome: str,
        rejection_reason: Optional[str] = None,
        lot_size: Optional[float] = None,
        sl: Optional[float] = None,
        tp: Optional[float] = None
    ):
        """
        Log a generated signal.

        Args:
            symbol: Trading symbol
            direction: buy/sell
            entry_price: Intended entry price
            strategy: Strategy that generated signal
            regime: Market regime at signal time
            adx: ADX value at signal time
            outcome: placed, rejected_price, rejected_trend, etc.
            rejection_reason: If rejected, why
            lot_size: Calculated lot size (if placed)
            sl: Stop loss price (if placed)
            tp: Take profit price (if placed)
        """
        record = SignalRecord(
            timestamp=datetime.now(),
            symbol=symbol,
            direction=direction,
            entry_price=entry_price,
            strategy=strategy,
            regime=regime,
            adx=adx,
            outcome=outcome,
            rejection_reason=rejection_reason,
            lot_size=lot_size,
            sl=sl,
            tp=tp
        )
        self.signals.append(record)

        if outcome == 'placed':
            logger.debug(f"Signal logged: {symbol} {direction} @ {entry_price:.5f} - PLACED")
        else:
            logger.debug(f"Signal logged: {symbol} {direction} @ {entry_price:.5f} - {outcome}: {rejection_reason}")

    def log_trade_open(
        self,
        symbol: str,
        direction: str,
        entry_price: float,
        lot_size: float,
        sl: float,
        tp: float,
        strategy: Optional[str] = None,
        regime: Optional[str] = None,
        adx: Optional[float] = None,
        ticket: Optional[int] = None
    ):
        """
        Log a trade open.

        Args:
            symbol: Trading symbol
            direction: buy/sell
            entry_price: Actual entry price
            lot_size: Position size
            sl: Stop loss price
            tp: Take profit price
            strategy: Strategy that generated the trade
            regime: Market regime
            adx: ADX value
            ticket: MT5 ticket number
        """
        record = TradeRecord(
            symbol=symbol,
            direction=direction,
            entry_time=datetime.now(),
            entry_price=entry_price,
            lot_size=lot_size,
            sl=sl,
            tp=tp,
            strategy=strategy,
            regime=regime,
            adx=adx,
            ticket=ticket
        )
        self.open_trades[symbol] = record

        # Track position size as % of balance
        position_value = lot_size * entry_price
        position_pct = (position_value / self.current_balance) * 100 if self.current_balance > 0 else 0
        self.position_sizes.append(position_pct)

        # Update max concurrent positions
        if len(self.open_trades) > self.max_concurrent_positions:
            self.max_concurrent_positions = len(self.open_trades)

        logger.info(f"Trade opened: {symbol} {direction} {lot_size} lots @ {entry_price:.5f}")

    def log_trade_close(
        self,
        symbol: str,
        exit_price: float,
        pnl: float,
        exit_reason: str,
        ticket: Optional[int] = None
    ):
        """
        Log a trade close.

        Args:
            symbol: Trading symbol
            exit_price: Actual exit price
            pnl: Realized PnL
            exit_reason: tp_hit, sl_hit, manual, expired
            ticket: MT5 ticket number (to match with open trade)
        """
        # Find the open trade
        trade = self.open_trades.pop(symbol, None)

        if trade is None:
            # Trade wasn't tracked (maybe opened before reporter started)
            logger.warning(f"Trade close for {symbol} but no open trade found")
            trade = TradeRecord(
                symbol=symbol,
                direction="unknown",
                entry_time=datetime.now(),
                entry_price=exit_price,
                lot_size=0,
                sl=0,
                tp=0,
                ticket=ticket
            )

        # Update trade record
        trade.exit_time = datetime.now()
        trade.exit_price = exit_price
        trade.pnl = pnl
        trade.pnl_pct = (pnl / self.current_balance) * 100 if self.current_balance > 0 else 0
        trade.duration_minutes = int((trade.exit_time - trade.entry_time).total_seconds() / 60)
        trade.exit_reason = exit_reason
        if ticket:
            trade.ticket = ticket

        self.trades.append(trade)

        # Update balance tracking
        self.current_balance += pnl
        if self.current_balance > self.peak_balance:
            self.peak_balance = self.current_balance

        # Update drawdown
        if self.peak_balance > 0:
            current_dd = ((self.peak_balance - self.current_balance) / self.peak_balance) * 100
            if current_dd > self.max_drawdown_pct:
                self.max_drawdown_pct = current_dd

        logger.info(f"Trade closed: {symbol} @ {exit_price:.5f} | PnL: ${pnl:+.2f} ({exit_reason})")

    def update_balance(self, balance: float):
        """Update current balance (for tracking drawdown)."""
        old_balance = self.current_balance
        self.current_balance = balance

        if balance > self.peak_balance:
            self.peak_balance = balance

        # Update drawdown
        if self.peak_balance > 0:
            current_dd = ((self.peak_balance - balance) / self.peak_balance) * 100
            if current_dd > self.max_drawdown_pct:
                self.max_drawdown_pct = current_dd

    def update_signal_outcome(self, symbol: str, outcome: str):
        """
        Update outcome of the most recent signal for a symbol.

        Args:
            symbol: Trading symbol
            outcome: New outcome (filled, expired, cancelled)
        """
        # Find most recent signal for this symbol
        for signal in reversed(self.signals):
            if signal.symbol == symbol and signal.outcome == 'placed':
                signal.outcome = outcome
                logger.debug(f"Signal outcome updated: {symbol} -> {outcome}")
                return

    def generate_report(self) -> SessionReport:
        """Generate complete session report."""
        session_end = datetime.now()
        net_pnl = self.current_balance - self.starting_balance
        net_pnl_pct = (net_pnl / self.starting_balance) * 100 if self.starting_balance > 0 else 0

        # Calculate trade stats
        closed_trades = [t for t in self.trades if t.exit_time is not None]
        winning_trades = [t for t in closed_trades if t.pnl > 0]
        losing_trades = [t for t in closed_trades if t.pnl < 0]

        total_wins = sum(t.pnl for t in winning_trades)
        total_losses = abs(sum(t.pnl for t in losing_trades))

        # Calculate signal stats
        signals_placed = sum(1 for s in self.signals if s.outcome == 'placed')
        signals_rejected = sum(1 for s in self.signals if s.outcome.startswith('rejected'))
        signals_filled = sum(1 for s in self.signals if s.outcome == 'filled')
        signals_expired = sum(1 for s in self.signals if s.outcome == 'expired')

        # Rejection breakdown
        rejection_breakdown: Dict[str, int] = {}
        for s in self.signals:
            if s.rejection_reason:
                rejection_breakdown[s.rejection_reason] = rejection_breakdown.get(s.rejection_reason, 0) + 1

        # Strategy breakdown
        strategy_breakdown: Dict[str, Dict] = {}
        for t in closed_trades:
            strategy = t.strategy or 'unknown'
            if strategy not in strategy_breakdown:
                strategy_breakdown[strategy] = {'trades': 0, 'pnl': 0.0, 'wins': 0}
            strategy_breakdown[strategy]['trades'] += 1
            strategy_breakdown[strategy]['pnl'] += t.pnl
            if t.pnl > 0:
                strategy_breakdown[strategy]['wins'] += 1

        # Calculate win rates for strategies
        for strategy, data in strategy_breakdown.items():
            data['win_rate'] = (data['wins'] / data['trades'] * 100) if data['trades'] > 0 else 0
            data['pnl'] = round(data['pnl'], 2)
            data['win_rate'] = round(data['win_rate'], 1)

        # Symbol breakdown
        symbol_breakdown: Dict[str, Dict] = {}
        for t in closed_trades:
            if t.symbol not in symbol_breakdown:
                symbol_breakdown[t.symbol] = {'trades': 0, 'pnl': 0.0, 'wins': 0}
            symbol_breakdown[t.symbol]['trades'] += 1
            symbol_breakdown[t.symbol]['pnl'] += t.pnl
            if t.pnl > 0:
                symbol_breakdown[t.symbol]['wins'] += 1

        # Calculate win rates for symbols
        for symbol, data in symbol_breakdown.items():
            data['win_rate'] = (data['wins'] / data['trades'] * 100) if data['trades'] > 0 else 0
            data['pnl'] = round(data['pnl'], 2)
            data['win_rate'] = round(data['win_rate'], 1)

        # Average position size
        avg_position_size_pct = sum(self.position_sizes) / len(self.position_sizes) if self.position_sizes else 0

        report = SessionReport(
            account=self.account_name,
            session_start=self.session_start,
            session_end=session_end,
            starting_balance=self.starting_balance,
            ending_balance=self.current_balance,
            net_pnl=round(net_pnl, 2),
            net_pnl_pct=round(net_pnl_pct, 2),
            total_trades=len(closed_trades),
            winning_trades=len(winning_trades),
            losing_trades=len(losing_trades),
            win_rate=round((len(winning_trades) / len(closed_trades) * 100) if closed_trades else 0, 1),
            profit_factor=round(total_wins / total_losses, 2) if total_losses > 0 else (999.99 if total_wins > 0 else 0),
            avg_win=round(total_wins / len(winning_trades), 2) if winning_trades else 0,
            avg_loss=round(total_losses / len(losing_trades), 2) if losing_trades else 0,
            largest_win=round(max((t.pnl for t in closed_trades), default=0), 2),
            largest_loss=round(min((t.pnl for t in closed_trades), default=0), 2),
            avg_duration_minutes=round(sum(t.duration_minutes for t in closed_trades) / len(closed_trades), 1) if closed_trades else 0,
            total_signals=len(self.signals),
            signals_placed=signals_placed,
            signals_rejected=signals_rejected,
            signals_filled=signals_filled,
            signals_expired=signals_expired,
            rejection_breakdown=rejection_breakdown,
            strategy_breakdown=strategy_breakdown,
            symbol_breakdown=symbol_breakdown,
            max_drawdown_pct=round(self.max_drawdown_pct, 2),
            max_concurrent_positions=self.max_concurrent_positions,
            avg_position_size_pct=round(avg_position_size_pct, 2),
            trades=self.trades,
            signals=self.signals
        )

        return report

    def save_report(self, report: Optional[SessionReport] = None) -> str:
        """
        Save report to JSON file.

        Args:
            report: Report to save (generates if not provided)

        Returns:
            Path to saved report file
        """
        if report is None:
            report = self.generate_report()

        # Generate filename
        timestamp = report.session_end.strftime("%Y%m%d_%H%M%S")
        filename = f"session_{self.account_name}_{timestamp}.json"
        filepath = self.reports_dir / filename

        # Save to file
        with open(filepath, 'w') as f:
            json.dump(report.to_dict(), f, indent=2)

        logger.info(f"Session report saved to {filepath}")
        return str(filepath)

    def print_summary(self, report: Optional[SessionReport] = None):
        """Print formatted summary to console."""
        if report is None:
            report = self.generate_report()

        # Format time range
        start_str = report.session_start.strftime("%H:%M")
        end_str = report.session_end.strftime("%H:%M")
        date_str = report.session_start.strftime("%Y-%m-%d")

        # Build summary
        lines = [
            "=" * 80,
            f"SESSION REPORT: {report.account} | {date_str} {start_str} - {end_str} EST",
            f"Balance: ${report.starting_balance:,.2f} -> ${report.ending_balance:,.2f} | "
            f"Net: ${report.net_pnl:+,.2f} ({report.net_pnl_pct:+.2f}%)",
            f"TRADES: {report.total_trades} total | {report.winning_trades} win ({report.win_rate:.0f}%) | "
            f"{report.losing_trades} loss | PF: {report.profit_factor:.2f}",
            f"Avg Win: +${report.avg_win:.2f} | Avg Loss: -${report.avg_loss:.2f} | "
            f"Avg Duration: {report.avg_duration_minutes:.0f} min",
            f"SIGNALS: {report.total_signals} generated | {report.signals_placed} placed | "
            f"{report.signals_rejected} rejected",
        ]

        # Rejection breakdown
        if report.rejection_breakdown:
            rejections = ", ".join(f"{k} ({v})" for k, v in sorted(
                report.rejection_breakdown.items(), key=lambda x: -x[1]
            ))
            lines.append(f"Rejections: {rejections}")

        # Strategy breakdown
        if report.strategy_breakdown:
            lines.append("BY STRATEGY:")
            for strategy, data in sorted(report.strategy_breakdown.items(), key=lambda x: x[1]['pnl']):
                lines.append(
                    f"  {strategy}: {data['trades']} trades, ${data['pnl']:+.2f}, "
                    f"{data['win_rate']:.0f}% win rate"
                )

        # Symbol breakdown
        if report.symbol_breakdown:
            lines.append("BY SYMBOL:")
            for symbol, data in sorted(report.symbol_breakdown.items(), key=lambda x: x[1]['pnl']):
                lines.append(f"  {symbol}: {data['trades']} trades, ${data['pnl']:+.2f}")

        # Risk metrics
        lines.append(
            f"RISK: Max DD {report.max_drawdown_pct:.1f}% | "
            f"Max positions: {report.max_concurrent_positions} | "
            f"Avg size: {report.avg_position_size_pct:.1f}%"
        )
        lines.append("=" * 80)

        # Print to console
        summary = "\n".join(lines)
        print(summary)

        # Also log it
        logger.info(f"\n{summary}")

        return summary

    def reset_session(self, new_starting_balance: Optional[float] = None):
        """
        Reset for new session (e.g., at 5 PM EST daily reset).

        Args:
            new_starting_balance: New starting balance (uses current if not provided)
        """
        # Generate and save report for current session first
        report = self.generate_report()
        self.save_report(report)
        self.print_summary(report)

        # Reset tracking
        self.starting_balance = new_starting_balance or self.current_balance
        self.peak_balance = self.starting_balance
        self.session_start = datetime.now()
        self.trades = []
        self.open_trades = {}
        self.signals = []
        self.max_drawdown_pct = 0.0
        self.max_concurrent_positions = 0
        self.position_sizes = []

        logger.info(f"Session reset. New starting balance: ${self.starting_balance:.2f}")
