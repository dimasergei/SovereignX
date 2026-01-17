"""
Session Report - Trading session analytics and reporting.

Tracks all trades, signals, and risk metrics during a trading session.
Generates reports on shutdown, daily reset, or manual command.

Reports are designed to be paste-able into Claude for analysis:
- Comprehensive debug data (errors, warnings, regime changes)
- Order lifecycle tracking
- Price snapshots at key moments
- Auto-generated summary_for_claude field
"""

import json
import logging
import time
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
    # Additional context for debugging
    entry_bid: Optional[float] = None
    entry_ask: Optional[float] = None
    entry_spread: Optional[float] = None
    exit_bid: Optional[float] = None
    exit_ask: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dict."""
        d = asdict(self)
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
    # Price context at signal time
    bid: Optional[float] = None
    ask: Optional[float] = None
    spread: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dict."""
        d = asdict(self)
        if d['timestamp']:
            d['timestamp'] = d['timestamp'].isoformat()
        return d


@dataclass
class SessionReport:
    """Complete session report with all metrics and debug data."""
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

    # Debug/diagnostic data
    errors: List[Dict] = field(default_factory=list)  # {timestamp, symbol, error_type, message, context}
    warnings: List[Dict] = field(default_factory=list)  # {timestamp, symbol, warning_type, message}

    # Market conditions during session
    regime_changes: List[Dict] = field(default_factory=list)  # {timestamp, symbol, old_regime, new_regime, adx}

    # Order lifecycle events
    order_events: List[Dict] = field(default_factory=list)  # {timestamp, symbol, event_type, ticket, details}

    # Price snapshots at key moments
    price_snapshots: List[Dict] = field(default_factory=list)  # {timestamp, symbol, bid, ask, spread, context}

    # System health
    scan_times_ms: List[int] = field(default_factory=list)
    mt5_reconnects: int = 0
    telegram_failures: int = 0
    total_scan_cycles: int = 0
    avg_scan_time_ms: float = 0.0

    # Configuration snapshot for reproducibility
    config_used: Dict = field(default_factory=dict)

    # Auto-generated summary for Claude analysis
    summary_for_claude: str = ""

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
            # Debug data
            'errors': self.errors,
            'warnings': self.warnings,
            'regime_changes': self.regime_changes,
            'order_events': self.order_events,
            'price_snapshots': self.price_snapshots,
            # System health
            'scan_times_ms': self.scan_times_ms[-100:] if len(self.scan_times_ms) > 100 else self.scan_times_ms,
            'mt5_reconnects': self.mt5_reconnects,
            'telegram_failures': self.telegram_failures,
            'total_scan_cycles': self.total_scan_cycles,
            'avg_scan_time_ms': self.avg_scan_time_ms,
            # Config
            'config_used': self.config_used,
            # Claude summary (at top for easy reading)
            'summary_for_claude': self.summary_for_claude,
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
        reports_dir: str = "reports",
        config: Optional[Dict] = None
    ):
        """
        Initialize session reporter.

        Args:
            account_name: Account identifier (e.g., GFT_10K_1)
            starting_balance: Account balance at session start
            reports_dir: Directory to save report files
            config: Configuration dict to store for reproducibility
        """
        self.account_name = account_name
        self.starting_balance = starting_balance
        self.current_balance = starting_balance
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or {}

        self.session_start = datetime.now()
        self.trades: List[TradeRecord] = []
        self.open_trades: Dict[str, TradeRecord] = {}  # symbol -> TradeRecord
        self.signals: List[SignalRecord] = []

        # Tracking metrics
        self.max_drawdown_pct = 0.0
        self.peak_balance = starting_balance
        self.max_concurrent_positions = 0
        self.position_sizes: List[float] = []

        # Debug data
        self.errors: List[Dict] = []
        self.warnings: List[Dict] = []
        self.regime_changes: List[Dict] = []
        self.order_events: List[Dict] = []
        self.price_snapshots: List[Dict] = []

        # System health
        self.scan_times_ms: List[int] = []
        self.mt5_reconnects = 0
        self.telegram_failures = 0

        # Regime tracking (for detecting changes)
        self._last_regimes: Dict[str, str] = {}

        # Track repeated SL hits for cooldown detection
        self._recent_sl_hits: Dict[str, List[datetime]] = {}

        logger.info(f"SessionReporter initialized for {account_name} with ${starting_balance:.2f}")

    def set_config(self, config: Dict):
        """Store configuration for reproducibility."""
        self.config = config

    def log_error(
        self,
        error_type: str,
        message: str,
        symbol: Optional[str] = None,
        context: Optional[Dict] = None
    ):
        """Log an error for debugging."""
        self.errors.append({
            'timestamp': datetime.now().isoformat(),
            'symbol': symbol,
            'error_type': error_type,
            'message': message,
            'context': context or {}
        })
        logger.error(f"[{symbol or 'SYSTEM'}] {error_type}: {message}")

    def log_warning(
        self,
        warning_type: str,
        message: str,
        symbol: Optional[str] = None
    ):
        """Log a warning for debugging."""
        self.warnings.append({
            'timestamp': datetime.now().isoformat(),
            'symbol': symbol,
            'warning_type': warning_type,
            'message': message
        })
        logger.warning(f"[{symbol or 'SYSTEM'}] {warning_type}: {message}")

    def log_regime_change(
        self,
        symbol: str,
        old_regime: str,
        new_regime: str,
        adx: float
    ):
        """Log a regime change for debugging."""
        self.regime_changes.append({
            'timestamp': datetime.now().isoformat(),
            'symbol': symbol,
            'old_regime': old_regime,
            'new_regime': new_regime,
            'adx': adx
        })
        logger.info(f"[{symbol}] Regime change: {old_regime} -> {new_regime} (ADX={adx:.1f})")

    def check_regime_change(self, symbol: str, regime: str, adx: float):
        """Check if regime changed and log if so."""
        old_regime = self._last_regimes.get(symbol)
        if old_regime and old_regime != regime:
            self.log_regime_change(symbol, old_regime, regime, adx)
        self._last_regimes[symbol] = regime

    def log_order_event(
        self,
        symbol: str,
        event_type: str,
        ticket: Optional[int] = None,
        details: Optional[Dict] = None
    ):
        """
        Log an order lifecycle event.

        event_type: placed, filled, rejected, cancelled, expired, sl_hit, tp_hit
        """
        self.order_events.append({
            'timestamp': datetime.now().isoformat(),
            'symbol': symbol,
            'event_type': event_type,
            'ticket': ticket,
            'details': details or {}
        })
        logger.debug(f"[{symbol}] Order event: {event_type} (ticket={ticket})")

        # Track SL hits for cooldown detection
        if event_type == 'sl_hit':
            if symbol not in self._recent_sl_hits:
                self._recent_sl_hits[symbol] = []
            self._recent_sl_hits[symbol].append(datetime.now())
            # Keep only last hour
            cutoff = datetime.now()
            self._recent_sl_hits[symbol] = [
                t for t in self._recent_sl_hits[symbol]
                if (cutoff - t).total_seconds() < 3600
            ]

    def log_price_snapshot(
        self,
        symbol: str,
        bid: float,
        ask: float,
        context: str
    ):
        """
        Log price snapshot at key moments.

        context: signal_generated, order_placed, order_filled, trade_closed
        """
        self.price_snapshots.append({
            'timestamp': datetime.now().isoformat(),
            'symbol': symbol,
            'bid': bid,
            'ask': ask,
            'spread': ask - bid,
            'context': context
        })

    def log_scan_time(self, duration_ms: int):
        """Log how long a scan cycle took."""
        self.scan_times_ms.append(duration_ms)

    def log_mt5_reconnect(self):
        """Log an MT5 reconnection."""
        self.mt5_reconnects += 1
        self.log_warning('mt5_reconnect', 'MT5 connection was restored')

    def log_telegram_failure(self, error: str):
        """Log a Telegram send failure."""
        self.telegram_failures += 1
        self.log_error('telegram_failure', error)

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
        tp: Optional[float] = None,
        bid: Optional[float] = None,
        ask: Optional[float] = None
    ):
        """Log a generated signal."""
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
            tp=tp,
            bid=bid,
            ask=ask,
            spread=(ask - bid) if bid and ask else None
        )
        self.signals.append(record)

        # Check regime change
        self.check_regime_change(symbol, regime, adx)

        # Log price snapshot
        if bid and ask:
            self.log_price_snapshot(symbol, bid, ask, 'signal_generated')

        if outcome == 'placed':
            self.log_order_event(symbol, 'placed', details={
                'direction': direction,
                'entry_price': entry_price,
                'strategy': strategy
            })
            logger.debug(f"Signal logged: {symbol} {direction} @ {entry_price:.5f} - PLACED")
        else:
            self.log_order_event(symbol, 'rejected', details={
                'reason': rejection_reason,
                'direction': direction,
                'entry_price': entry_price
            })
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
        ticket: Optional[int] = None,
        bid: Optional[float] = None,
        ask: Optional[float] = None
    ):
        """Log a trade open."""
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
            ticket=ticket,
            entry_bid=bid,
            entry_ask=ask,
            entry_spread=(ask - bid) if bid and ask else None
        )
        self.open_trades[symbol] = record

        # Track position size as % of balance
        position_value = lot_size * entry_price
        position_pct = (position_value / self.current_balance) * 100 if self.current_balance > 0 else 0
        self.position_sizes.append(position_pct)

        # Update max concurrent positions
        if len(self.open_trades) > self.max_concurrent_positions:
            self.max_concurrent_positions = len(self.open_trades)

        # Log order event
        self.log_order_event(symbol, 'filled', ticket, {
            'direction': direction,
            'entry_price': entry_price,
            'lot_size': lot_size,
            'strategy': strategy
        })

        # Log price snapshot
        if bid and ask:
            self.log_price_snapshot(symbol, bid, ask, 'order_filled')

        logger.info(f"Trade opened: {symbol} {direction} {lot_size} lots @ {entry_price:.5f}")

    def log_trade_close(
        self,
        symbol: str,
        exit_price: float,
        pnl: float,
        exit_reason: str,
        ticket: Optional[int] = None,
        bid: Optional[float] = None,
        ask: Optional[float] = None
    ):
        """Log a trade close."""
        trade = self.open_trades.pop(symbol, None)

        if trade is None:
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
        trade.exit_bid = bid
        trade.exit_ask = ask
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

        # Log order event
        self.log_order_event(symbol, exit_reason, ticket, {
            'exit_price': exit_price,
            'pnl': pnl,
            'duration_minutes': trade.duration_minutes
        })

        # Log price snapshot
        if bid and ask:
            self.log_price_snapshot(symbol, bid, ask, 'trade_closed')

        logger.info(f"Trade closed: {symbol} @ {exit_price:.5f} | PnL: ${pnl:+.2f} ({exit_reason})")

    def update_balance(self, balance: float):
        """Update current balance (for tracking drawdown)."""
        self.current_balance = balance
        if balance > self.peak_balance:
            self.peak_balance = balance
        if self.peak_balance > 0:
            current_dd = ((self.peak_balance - balance) / self.peak_balance) * 100
            if current_dd > self.max_drawdown_pct:
                self.max_drawdown_pct = current_dd

    def update_signal_outcome(self, symbol: str, outcome: str):
        """Update outcome of the most recent signal for a symbol."""
        for signal in reversed(self.signals):
            if signal.symbol == symbol and signal.outcome == 'placed':
                signal.outcome = outcome
                self.log_order_event(symbol, outcome)
                logger.debug(f"Signal outcome updated: {symbol} -> {outcome}")
                return

    def _generate_summary_for_claude(self, report: 'SessionReport') -> str:
        """Generate natural language summary for Claude analysis."""
        lines = []

        # Session overview
        duration_hours = (report.session_end - report.session_start).total_seconds() / 3600
        lines.append(
            f"Session ran {duration_hours:.1f} hours on {report.account}. "
            f"{report.total_trades} trades taken, {report.winning_trades} win {report.losing_trades} losses, "
            f"net ${report.net_pnl:+.2f} ({report.net_pnl_pct:+.2f}%)."
        )

        # Main issues
        issues = []

        # Check for high rejection rate
        if report.signals_placed > 0:
            rejection_rate = report.signals_rejected / (report.signals_placed + report.signals_rejected) * 100
            if rejection_rate > 50:
                top_rejections = sorted(report.rejection_breakdown.items(), key=lambda x: -x[1])[:3]
                rejection_str = ", ".join(f"{r[0]} ({r[1]})" for r in top_rejections)
                issues.append(
                    f"High rejection rate ({rejection_rate:.0f}%): {rejection_str}"
                )

        # Check for losing strategies
        for strategy, data in report.strategy_breakdown.items():
            if data['pnl'] < 0 and data['trades'] >= 2:
                issues.append(
                    f"Strategy '{strategy}' lost ${abs(data['pnl']):.2f} on {data['trades']} trades "
                    f"({data['win_rate']:.0f}% win rate)"
                )

        # Check for repeated SL hits on same symbol
        sl_hits_by_symbol: Dict[str, int] = {}
        for event in report.order_events:
            if event['event_type'] == 'sl_hit':
                sym = event['symbol']
                sl_hits_by_symbol[sym] = sl_hits_by_symbol.get(sym, 0) + 1

        for sym, count in sl_hits_by_symbol.items():
            if count >= 2:
                issues.append(f"{sym} hit SL {count} times (potential re-entry issue)")

        # Check for trades during high ADX
        high_adx_range_trades = []
        for t in report.trades:
            if t.strategy and 'range' in t.strategy.lower() and t.adx and t.adx >= 25 and t.pnl < 0:
                high_adx_range_trades.append(t)

        if high_adx_range_trades:
            adx_values = [t.adx for t in high_adx_range_trades]
            issues.append(
                f"{len(high_adx_range_trades)} range trades lost during trending markets "
                f"(ADX {min(adx_values):.0f}-{max(adx_values):.0f})"
            )

        # Check for errors
        if report.errors:
            error_types = {}
            for e in report.errors:
                et = e['error_type']
                error_types[et] = error_types.get(et, 0) + 1
            error_str = ", ".join(f"{k} ({v})" for k, v in error_types.items())
            issues.append(f"Errors encountered: {error_str}")

        # Check system health
        if report.mt5_reconnects > 0:
            issues.append(f"MT5 reconnected {report.mt5_reconnects} times")

        if issues:
            lines.append("\nMain issues:")
            for issue in issues:
                lines.append(f"- {issue}")

        # Potential fixes
        fixes = []

        # Suggest ADX threshold increase if range trading during trends
        if high_adx_range_trades:
            fixes.append("Increase ADX threshold for range trading from 25 to 30")

        # Suggest cooldown if repeated SL hits
        for sym, count in sl_hits_by_symbol.items():
            if count >= 2:
                fixes.append(f"Add cooldown after SL hit for {sym}, not just rejection")
                break

        # Suggest price recalculation if many price rejections
        price_rejections = report.rejection_breakdown.get('price_invalid', 0) + \
                          report.rejection_breakdown.get('rejected_price', 0)
        if price_rejections > 5:
            fixes.append("Recalculate entry zone each scan instead of using stale price")

        if fixes:
            lines.append("\nPotential fixes needed:")
            for fix in fixes:
                lines.append(f"- {fix}")

        return "\n".join(lines)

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
                strategy_breakdown[strategy] = {'trades': 0, 'pnl': 0.0, 'wins': 0, 'losses': 0, 'avg_adx': []}
            strategy_breakdown[strategy]['trades'] += 1
            strategy_breakdown[strategy]['pnl'] += t.pnl
            if t.pnl > 0:
                strategy_breakdown[strategy]['wins'] += 1
            else:
                strategy_breakdown[strategy]['losses'] += 1
            if t.adx:
                strategy_breakdown[strategy]['avg_adx'].append(t.adx)

        for strategy, data in strategy_breakdown.items():
            data['win_rate'] = (data['wins'] / data['trades'] * 100) if data['trades'] > 0 else 0
            data['pnl'] = round(data['pnl'], 2)
            data['win_rate'] = round(data['win_rate'], 1)
            data['avg_adx'] = round(sum(data['avg_adx']) / len(data['avg_adx']), 1) if data['avg_adx'] else 0

        # Symbol breakdown
        symbol_breakdown: Dict[str, Dict] = {}
        for t in closed_trades:
            if t.symbol not in symbol_breakdown:
                symbol_breakdown[t.symbol] = {'trades': 0, 'pnl': 0.0, 'wins': 0}
            symbol_breakdown[t.symbol]['trades'] += 1
            symbol_breakdown[t.symbol]['pnl'] += t.pnl
            if t.pnl > 0:
                symbol_breakdown[t.symbol]['wins'] += 1

        for symbol, data in symbol_breakdown.items():
            data['win_rate'] = (data['wins'] / data['trades'] * 100) if data['trades'] > 0 else 0
            data['pnl'] = round(data['pnl'], 2)
            data['win_rate'] = round(data['win_rate'], 1)

        # Average position size
        avg_position_size_pct = sum(self.position_sizes) / len(self.position_sizes) if self.position_sizes else 0

        # System health stats
        total_scan_cycles = len(self.scan_times_ms)
        avg_scan_time_ms = sum(self.scan_times_ms) / len(self.scan_times_ms) if self.scan_times_ms else 0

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
            signals=self.signals,
            # Debug data
            errors=self.errors,
            warnings=self.warnings,
            regime_changes=self.regime_changes,
            order_events=self.order_events,
            price_snapshots=self.price_snapshots,
            # System health
            scan_times_ms=self.scan_times_ms,
            mt5_reconnects=self.mt5_reconnects,
            telegram_failures=self.telegram_failures,
            total_scan_cycles=total_scan_cycles,
            avg_scan_time_ms=round(avg_scan_time_ms, 1),
            # Config
            config_used=self.config,
        )

        # Generate Claude summary
        report.summary_for_claude = self._generate_summary_for_claude(report)

        return report

    def save_report(self, report: Optional[SessionReport] = None) -> str:
        """Save report to JSON file."""
        if report is None:
            report = self.generate_report()

        timestamp = report.session_end.strftime("%Y%m%d_%H%M%S")
        filename = f"session_{self.account_name}_{timestamp}.json"
        filepath = self.reports_dir / filename

        with open(filepath, 'w') as f:
            json.dump(report.to_dict(), f, indent=2)

        logger.info(f"Session report saved to {filepath}")
        return str(filepath)

    def print_summary(self, report: Optional[SessionReport] = None):
        """Print formatted summary to console."""
        if report is None:
            report = self.generate_report()

        start_str = report.session_start.strftime("%H:%M")
        end_str = report.session_end.strftime("%H:%M")
        date_str = report.session_start.strftime("%Y-%m-%d")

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

        if report.rejection_breakdown:
            rejections = ", ".join(f"{k} ({v})" for k, v in sorted(
                report.rejection_breakdown.items(), key=lambda x: -x[1]
            ))
            lines.append(f"Rejections: {rejections}")

        if report.strategy_breakdown:
            lines.append("BY STRATEGY:")
            for strategy, data in sorted(report.strategy_breakdown.items(), key=lambda x: x[1]['pnl']):
                lines.append(
                    f"  {strategy}: {data['trades']} trades, ${data['pnl']:+.2f}, "
                    f"{data['win_rate']:.0f}% win rate"
                )

        if report.symbol_breakdown:
            lines.append("BY SYMBOL:")
            for symbol, data in sorted(report.symbol_breakdown.items(), key=lambda x: x[1]['pnl']):
                lines.append(f"  {symbol}: {data['trades']} trades, ${data['pnl']:+.2f}")

        lines.append(
            f"RISK: Max DD {report.max_drawdown_pct:.1f}% | "
            f"Max positions: {report.max_concurrent_positions} | "
            f"Avg size: {report.avg_position_size_pct:.1f}%"
        )

        # System health
        if report.errors or report.mt5_reconnects or report.telegram_failures:
            lines.append(
                f"HEALTH: {len(report.errors)} errors | {report.mt5_reconnects} MT5 reconnects | "
                f"{report.telegram_failures} telegram failures"
            )

        lines.append("=" * 80)

        # Add Claude summary
        if report.summary_for_claude:
            lines.append("\nSUMMARY FOR ANALYSIS:")
            lines.append(report.summary_for_claude)
            lines.append("=" * 80)

        summary = "\n".join(lines)
        print(summary)
        logger.info(f"\n{summary}")

        return summary

    def reset_session(self, new_starting_balance: Optional[float] = None):
        """Reset for new session (e.g., at 5 PM EST daily reset)."""
        report = self.generate_report()
        self.save_report(report)
        self.print_summary(report)

        self.starting_balance = new_starting_balance or self.current_balance
        self.peak_balance = self.starting_balance
        self.session_start = datetime.now()
        self.trades = []
        self.open_trades = {}
        self.signals = []
        self.max_drawdown_pct = 0.0
        self.max_concurrent_positions = 0
        self.position_sizes = []
        self.errors = []
        self.warnings = []
        self.regime_changes = []
        self.order_events = []
        self.price_snapshots = []
        self.scan_times_ms = []
        self.mt5_reconnects = 0
        self.telegram_failures = 0
        self._last_regimes = {}
        self._recent_sl_hits = {}

        logger.info(f"Session reset. New starting balance: ${self.starting_balance:.2f}")
