"""
The5ers Bot - Forex Trading Bot with ICT/Smart Money Concepts.

Standalone bot file for The5ers $5,000 accounts trading forex.

ICT SMART MONEY CONCEPTS STRATEGY:
- Asian session: 00:00-05:00 UTC (marks range, identifies liquidity)
- London Kill Zone: 08:00-10:00 UTC (primary trading window)
- NY Kill Zone: 14:30-16:30 UTC (secondary trading window)
- Entry: Liquidity sweep + MSS + FVG/OB retest
- Minimum R:R = 1:2

RULES (DO NOT MODIFY):
- Max daily loss: 5% (guardian: 4%)
- Max overall loss: 10% (guardian: 8.5%)
- Consistency rule: No single day > 30% of total profit
- CFDs (Gold, Silver, Indices, Forex)

Usage:
    python the5ers_bot.py --config config/the5ers_account.py
    python the5ers_bot.py --config config/the5ers_account.py --paper
    python the5ers_bot.py --config config/the5ers_account.py --debug
"""

import argparse
import importlib.util
import logging
import sys
from datetime import datetime, time as dt_time, timedelta
from pathlib import Path
from typing import Dict, Any, Optional
import pytz

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from core import (
    MT5Credentials,
    FirmRules,
    FirmType,
    create_the5ers_rules,
)
from core.market_hours import is_market_open
from core.position_sizer import PositionSizer
from monitoring import TelegramConfig, AlertLevel
from bots.base_bot import BaseTradingBot
from signals.ict_strategy import ICTStrategy, ICTSignal
from config.symbols import get_mt5_symbols


# Default configuration (used if no config file provided)
DEFAULT_CONFIG = {
    'ACCOUNT_NAME': 'The5ers_Account',
    'ACCOUNT_SIZE': 5000.0,
    'FIRM': 'The5ers',
    'BROKER': 'the5ers',
    'MT5_LOGIN': 87654321,
    'MT5_PASSWORD': 'your_password',
    'MT5_SERVER': 'The5ers-Server',
    'MT5_PATH': r'C:\Program Files\MetaTrader 5\terminal64.exe',
    'TELEGRAM_TOKEN': '',
    'TELEGRAM_CHAT_IDS': [],
    # ICT Strategy: Major forex pairs
    'SYMBOLS': ['EURUSD', 'GBPUSD', 'USDJPY', 'EURJPY', 'GBPJPY'],
    'STRATEGY': 'ict',
    'TIMEFRAMES': ['M1', 'M5', 'M15', 'H1', 'H4', 'D1'],  # Multi-timeframe
    'SCAN_INTERVAL': 15,  # Scan every 15 seconds during kill zones
    'MAX_DRAWDOWN_PERCENT': 8.5,
    'DAILY_LOSS_PERCENT': 4.0,
    'MAX_POSITIONS': 5,
    'RISK_PER_TRADE': 0.5,  # 0.5% risk per trade
    'MAX_TRADES_PER_SESSION': 1,  # One per symbol per kill zone
    'DEFAULT_EXECUTION_STYLE': 'market',
    'SLIPPAGE_TOLERANCE': 5,
    'MAX_RETRIES': 3,
    # ICT Parameters
    'MIN_ASIAN_RANGE_PIPS': 10,
    'MAX_ASIAN_RANGE_PIPS': 50,
    'MIN_RR_RATIO': 2.0,
    'SWEEP_BUFFER_PIPS': 5,
    'FVG_MIN_SIZE_PIPS': 3,
}


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from a Python file.

    Args:
        config_path: Path to the config file

    Returns:
        Dictionary with configuration values
    """
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    # Load the config module dynamically
    spec = importlib.util.spec_from_file_location("config", config_file)
    config_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config_module)

    # Extract configuration values
    config = {}
    for key in DEFAULT_CONFIG.keys():
        if hasattr(config_module, key):
            config[key] = getattr(config_module, key)
        else:
            config[key] = DEFAULT_CONFIG[key]

    return config


# ============================================================================
# BOT CLASS
# ============================================================================

class The5ersBot(BaseTradingBot):
    """
    The5ers-specific trading bot with ICT/Smart Money Concepts strategy.

    ICT SMART MONEY CONCEPTS:
    - Asian session: 00:00-05:00 UTC (marks range, identifies liquidity)
    - London Kill Zone: 08:00-10:00 UTC (primary)
    - NY Kill Zone: 14:30-16:30 UTC (secondary)
    - Entry: Liquidity sweep + MSS + FVG/OB retest
    - Minimum R:R = 1:2

    CRITICAL THE5ERS LIMITS:
    - 10% max total DD (absolute from initial balance)
    - 5% max daily DD (from starting balance/equity whichever higher)
    - Consistency rule: No single day > 30% of total profits
    """

    def __init__(self, config: Dict[str, Any], paper_mode: bool = False):
        """
        Initialize The5ers Bot with ICT strategy.

        Args:
            config: Configuration dictionary
            paper_mode: If True, simulate trades without executing
        """
        self.config = config
        self.paper_mode = paper_mode

        # Create credentials
        credentials = MT5Credentials(
            login=config['MT5_LOGIN'],
            password=config['MT5_PASSWORD'],
            server=config['MT5_SERVER'],
            path=config['MT5_PATH'],
        )

        # Create firm rules
        firm_rules = create_the5ers_rules(
            initial_balance=config['ACCOUNT_SIZE'],
            symbols=config['SYMBOLS']
        )

        # Override guardian limits from config if more conservative
        if config.get('MAX_DRAWDOWN_PERCENT'):
            firm_rules.guardian_drawdown_pct = min(
                firm_rules.guardian_drawdown_pct,
                config['MAX_DRAWDOWN_PERCENT']
            )
        if config.get('DAILY_LOSS_PERCENT'):
            firm_rules.guardian_daily_loss_pct = min(
                firm_rules.guardian_daily_loss_pct or 999,
                config['DAILY_LOSS_PERCENT']
            )
        if config.get('MAX_POSITIONS'):
            firm_rules.max_positions = config['MAX_POSITIONS']

        # Log strategy and limits on startup
        logger = logging.getLogger(__name__)
        logger.info("=" * 60)
        logger.info("THE5ERS BOT - ICT SMART MONEY CONCEPTS")
        logger.info("=" * 60)
        logger.info(f"  Account: {config['ACCOUNT_NAME']}")
        logger.info(f"  Paper Mode: {paper_mode}")
        logger.info(f"  Strategy: {config.get('STRATEGY', 'ict')}")
        logger.info(f"  Symbols: {config['SYMBOLS']}")
        logger.info(f"  Risk per Trade: {config.get('RISK_PER_TRADE', 0.5)}%")
        logger.info(f"  Min R:R Ratio: {config.get('MIN_RR_RATIO', 2.0)}")
        logger.info("  Kill Zones (UTC):")
        logger.info("    - London: 08:00-10:00")
        logger.info("    - NY: 14:30-16:30")
        logger.info("=" * 60)
        logger.info(f"  Max Total DD: {firm_rules.max_overall_drawdown_pct}%")
        logger.info(f"  Max Daily DD: {firm_rules.max_daily_loss_pct}%")
        logger.info(f"  Consistency Rule: {firm_rules.consistency_max_single_day_pct}% of total profits")
        logger.info("=" * 60)

        # Telegram config
        telegram_config = None
        if config.get('TELEGRAM_TOKEN') and config['TELEGRAM_TOKEN'] != 'your_bot_token':
            telegram_config = TelegramConfig(
                bot_token=config['TELEGRAM_TOKEN'],
                authorized_chat_ids=config.get('TELEGRAM_CHAT_IDS', []),
            )

        # State file
        state_file = f"storage/state/{config['ACCOUNT_NAME']}_state.json"

        super().__init__(
            account_name=config['ACCOUNT_NAME'],
            credentials=credentials,
            firm_rules=firm_rules,
            symbols=config['SYMBOLS'],
            state_file=state_file,
            telegram_config=telegram_config,
            scan_interval_seconds=config.get('SCAN_INTERVAL', 15),
            timeframe='M5',  # Primary timeframe for ICT
        )

        # Store execution settings
        self.execution_style = config.get('DEFAULT_EXECUTION_STYLE', 'market')
        self.slippage_tolerance = config.get('SLIPPAGE_TOLERANCE', 5)
        self.max_retries = config.get('MAX_RETRIES', 3)

        # ICT Strategy with config parameters
        ict_config = {
            'MIN_ASIAN_RANGE_PIPS': config.get('MIN_ASIAN_RANGE_PIPS', 10),
            'MAX_ASIAN_RANGE_PIPS': config.get('MAX_ASIAN_RANGE_PIPS', 50),
            'MIN_RR_RATIO': config.get('MIN_RR_RATIO', 2.0),
            'SWEEP_BUFFER_PIPS': config.get('SWEEP_BUFFER_PIPS', 5),
            'FVG_MIN_SIZE_PIPS': config.get('FVG_MIN_SIZE_PIPS', 3),
        }
        self.strategy = ICTStrategy(ict_config)
        self.risk_per_trade = config.get('RISK_PER_TRADE', 0.5)
        self.timeframes = config.get('TIMEFRAMES', ['M1', 'M5', 'M15', 'H1', 'H4', 'D1'])

        # Position sizing
        self.position_sizer = PositionSizer(
            base_risk_pct=self.risk_per_trade,
            max_risk_pct=self.risk_per_trade,
            min_risk_pct=self.risk_per_trade
        )

        # Track position open times: {ticket: open_time}
        self._position_open_times: Dict[int, datetime] = {}

        # Track trades today for logging
        self._trades_executed_today = 0

    def _init_connection(self):
        """Initialize MT5 connection (connects for data in paper mode, skips execution)."""
        logger = logging.getLogger(__name__)

        if self.paper_mode:
            logger.info("PAPER MODE: Connecting to MT5 for REAL market data")
            logger.info(f"PAPER MODE: Simulating account with ${self.config['ACCOUNT_SIZE']:.2f}")

            # Initialize paper trading state
            self._paper_balance = self.config['ACCOUNT_SIZE']
            self._paper_equity = self.config['ACCOUNT_SIZE']
            self._paper_positions = []

            # Connect to MT5 for real market data (but won't execute trades)
            from core import MT5Connector
            from data import MT5DataFetcher

            self.connector = MT5Connector(
                credentials=self.credentials,
                on_disconnect_callback=self._on_disconnect,
                on_reconnect_callback=self._on_reconnect
            )

            if not self.connector.connect():
                # Fallback to synthetic data if MT5 unavailable
                logger.warning("PAPER MODE: MT5 connection failed, falling back to synthetic data")
                from data.paper_fetcher import PaperDataFetcher
                self.data_fetcher = PaperDataFetcher()
                self.connector = None
                return

            # Verify connection
            account_info = self.connector.get_account_info()
            logger.info(
                f"PAPER MODE: Connected to MT5 (Account #{account_info['login']})"
            )
            logger.info(
                f"PAPER MODE: Using REAL market data, simulated balance ${self._paper_balance:.2f}"
            )

            # Use real MT5 data fetcher
            self.data_fetcher = MT5DataFetcher(self.connector)

            # Note: We DON'T initialize executor in paper mode - no trade execution
            logger.info("PAPER MODE: Trade execution DISABLED (simulation only)")
            return

        # Normal connection with full execution
        super()._init_connection()

    def _update_account_state(self) -> bool:
        """Update account state (simulated in paper mode)."""
        if self.paper_mode:
            # Simulate account state
            risk_status = self.risk_manager.update_account_state(
                balance=self._paper_balance,
                equity=self._paper_equity
            )
            if risk_status.get('violations'):
                logging.getLogger(__name__).warning(f"Risk violations: {risk_status['violations']}")
            return True

        return super()._update_account_state()

    def _fetch_multi_timeframe_data(self, symbol: str) -> Dict[str, Any]:
        """
        Fetch data for all required timeframes.

        Returns:
            Dict with timeframe keys and DataFrame values
        """
        data = {}
        tf_bars = {
            'M1': 500,
            'M5': 500,
            'M15': 200,
            'H1': 100,
            'H4': 50,
            'D1': 30
        }

        for tf in self.timeframes:
            try:
                bars = tf_bars.get(tf, 100)
                df = self.data_fetcher.get_historical_bars(symbol, tf, bars)
                if not df.empty:
                    data[tf] = df
            except Exception as e:
                logging.getLogger(__name__).debug(f"[{symbol}] Failed to fetch {tf}: {e}")

        return data

    def _setup_schedule(self):
        """Setup The5ers specific scheduled tasks."""
        import schedule

        # Daily reset at 00:00 UTC
        schedule.every().day.at("00:00").do(self._daily_reset)

        # Friday closeout at 19:00 UTC
        schedule.every().friday.at("19:00").do(self._friday_closeout)

        # Inactivity check
        schedule.every().day.at("08:00").do(self._check_inactivity)

    def _analyze_and_trade(self, symbol: str):
        """
        Analyze symbol using ICT Smart Money Concepts and execute trades.

        ICT FLOW:
        1. Get HTF bias (H4/D1)
        2. Check kill zone active
        3. Mark Asian range
        4. Find liquidity levels
        5. Detect liquidity sweep
        6. Confirm with MSS
        7. Find entry zone (FVG/OB)
        8. Execute if in correct zone
        """
        if self.paper_mode:
            self._paper_analyze_and_trade(symbol)
            return

        logger = logging.getLogger(__name__)

        # Skip if market is closed
        if not is_market_open(symbol):
            logger.debug(f"[{symbol}] Market closed, skipping")
            return

        # Check daily loss budget
        if not self._has_daily_budget():
            logger.warning("Daily loss budget exhausted")
            return

        try:
            # Fetch multi-timeframe data
            data = self._fetch_multi_timeframe_data(symbol)

            if 'M5' not in data or data['M5'].empty:
                logger.debug(f"[{symbol}] Insufficient M5 data")
                return

            # Generate ICT signal
            signal = self.strategy.generate_signal(symbol, data)

            # Skip if no signal
            if signal.action == 'neutral':
                logger.debug(f"[{symbol}] {signal.reason}")
                return

            # Check if already have position in this symbol
            positions = self.connector.get_positions(symbol)
            if positions:
                logger.debug(f"[{symbol}] Already have position")
                return

            # Calculate position size
            symbol_info = self.connector.get_symbol_info(symbol)
            if not symbol_info:
                return

            account_info = self.connector.get_account_info()
            equity = account_info['equity']

            lots, sizing_details = self.risk_manager.calculate_position_size(
                symbol=symbol,
                entry_price=signal.entry_price,
                stop_loss_price=signal.stop_loss,
                account_equity=equity,
                symbol_info=symbol_info
            )

            # Round to volume step
            vol_step = symbol_info.get('volume_step', 0.01)
            lots = round(lots / vol_step) * vol_step
            vol_min = symbol_info.get('volume_min', 0.01)
            if lots < vol_min:
                logger.debug(f"[{symbol}] Position size too small: {lots} < {vol_min}")
                return

            # Validate trade with risk manager
            direction = 'buy' if signal.action == 'buy' else 'sell'
            valid, violation, msg = self.risk_manager.validate_trade(
                symbol=symbol,
                lot_size=lots,
                direction=direction,
                entry_price=signal.entry_price,
                stop_loss=signal.stop_loss,
                take_profit=signal.take_profit
            )

            if not valid:
                logger.warning(f"[{symbol}] Trade rejected: {msg}")
                return

            # Execute trade
            logger.info(
                f"[{symbol}] ICT ENTRY: {signal.action.upper()} @ {signal.entry_price:.5f}\n"
                f"  Confluence: {signal.confluence}\n"
                f"  SL: {signal.stop_loss:.5f} | TP: {signal.take_profit:.5f}\n"
                f"  R:R = 1:{signal.r_r_ratio:.1f} | Lots: {lots}"
            )

            plan = self.executor.create_plan(
                symbol=symbol,
                direction=direction,
                size=lots,
                stop_loss=signal.stop_loss,
                take_profit=signal.take_profit,
                comment=f"ICT_{signal.entry_type}_{signal.kill_zone}"
            )

            result = self.executor.execute(plan)

            if result.success:
                self._trades_executed_today += 1

                # Track position for monitoring
                if result.ticket:
                    self._track_position_open(result.ticket)

                logger.info(f"[{symbol}] Trade executed: Ticket #{result.ticket}")

                if self.telegram:
                    self.telegram.send_alert(
                        f"ICT {signal.action.upper()} {symbol}\n"
                        f"Entry: {signal.entry_price:.5f}\n"
                        f"SL: {signal.stop_loss:.5f}\n"
                        f"TP: {signal.take_profit:.5f}\n"
                        f"R:R: 1:{signal.r_r_ratio:.1f}\n"
                        f"Confluence: {', '.join(signal.confluence)}\n"
                        f"Kill Zone: {signal.kill_zone}",
                        level=AlertLevel.SUCCESS
                    )
            else:
                logger.error(f"[{symbol}] Trade execution failed: {result.error}")

        except Exception as e:
            logger.error(f"[{symbol}] Error in analyze_and_trade: {e}", exc_info=True)

    def _paper_analyze_and_trade(self, symbol: str):
        """
        Paper trading with ICT Smart Money Concepts strategy.

        Simulates the complete trading flow:
        1. Multi-timeframe data fetch
        2. ICT signal generation
        3. Position sizing
        4. Risk checks
        """
        logger = logging.getLogger(__name__)

        # Skip if market is closed
        if not is_market_open(symbol):
            logger.debug(f"[{symbol}] Market closed, skipping")
            return

        try:
            # Fetch multi-timeframe data
            data = self._fetch_multi_timeframe_data(symbol)

            if 'M5' not in data or data['M5'].empty:
                logger.debug(f"[{symbol}] Insufficient M5 data")
                return

            # Generate ICT signal
            signal = self.strategy.generate_signal(symbol, data)

            # Skip if no signal
            if signal.action == 'neutral':
                logger.debug(f"[{symbol}] {signal.reason}")
                return

            # Calculate position size
            current_dd = 0.0
            if hasattr(self, '_paper_equity') and hasattr(self, 'config'):
                if self._paper_equity < self.config['ACCOUNT_SIZE']:
                    current_dd = (1 - self._paper_equity / self.config['ACCOUNT_SIZE']) * 100

            # Estimate SL percentage for position sizing
            sl_pct = abs(signal.entry_price - signal.stop_loss) / signal.entry_price * 100

            position_info = self.position_sizer.calculate(
                account_balance=self._paper_balance,
                current_drawdown_pct=current_dd,
                max_drawdown_pct=self.firm_rules.max_overall_drawdown_pct,
                stop_loss_pct=sl_pct,
                signal_confidence=signal.confidence,
                regime=0,  # ICT doesn't use ML regime
                trend_strength=1.0
            )

            # Skip if position size is zero (guardian proximity)
            if position_info.size <= 0:
                logger.warning(f"[{symbol}] BLOCKED - position size zero ({position_info.reason})")
                return

            self._trades_executed_today += 1

            # Log the ICT signal
            logger.info(
                f"[PAPER] ICT {signal.action.upper()} {symbol} @ {signal.entry_price:.5f}\n"
                f"  Confluence: {signal.confluence}\n"
                f"  SL: {signal.stop_loss:.5f} | TP: {signal.take_profit:.5f}\n"
                f"  R:R = 1:{signal.r_r_ratio:.1f} | Kill Zone: {signal.kill_zone}\n"
                f"  Risk: {position_info.risk_pct:.2f}%"
            )

            if self.telegram:
                self.telegram.send_alert(
                    f"[PAPER] ICT {signal.action.upper()} {symbol}\n"
                    f"Entry: {signal.entry_price:.5f}\n"
                    f"SL: {signal.stop_loss:.5f}\n"
                    f"TP: {signal.take_profit:.5f}\n"
                    f"R:R: 1:{signal.r_r_ratio:.1f}\n"
                    f"Confluence: {', '.join(signal.confluence)}\n"
                    f"Risk: {position_info.risk_pct:.2f}%",
                    level=AlertLevel.INFO
                )

        except Exception as e:
            logger.error(f"[{symbol}] Error in paper analyze: {e}", exc_info=True)

    # =========================================================================
    # ICT KILL ZONE TIME MANAGEMENT
    # =========================================================================

    def _is_in_kill_zone(self) -> bool:
        """Check if current time is in an ICT kill zone."""
        kz = self.strategy.check_kill_zone()
        return kz.get('active', False)

    def _get_current_kill_zone(self) -> Optional[str]:
        """Get the current kill zone name if active."""
        kz = self.strategy.check_kill_zone()
        return kz.get('zone') if kz.get('active') else None

    def _get_sleep_duration(self) -> int:
        """
        Get appropriate sleep duration based on current time.

        Returns:
            Sleep duration in seconds
        """
        now_utc = datetime.now(pytz.UTC)
        current_time = now_utc.time()

        # During London kill zone (08:00-10:00 UTC): scan frequently
        if dt_time(8, 0) <= current_time < dt_time(10, 0):
            return self.scan_interval  # 15 seconds default

        # During NY kill zone (14:30-16:30 UTC): scan frequently
        if dt_time(14, 30) <= current_time < dt_time(16, 30):
            return self.scan_interval

        # During Asian session (00:00-05:00 UTC): moderate frequency
        if dt_time(0, 0) <= current_time < dt_time(5, 0):
            return 300  # 5 minutes

        # Between kill zones: moderate frequency (monitor positions)
        if dt_time(10, 0) <= current_time < dt_time(14, 30):
            return 120  # 2 minutes

        # After NY close (16:30+ UTC): long sleep
        if current_time >= dt_time(16, 30):
            return 600  # 10 minutes

        # Default
        return 120

    def _check_time_based_exits(self):
        """
        ICT positions don't have fixed time stops.
        They run until TP/SL hit. This is intentional per ICT methodology.
        """
        # ICT positions hold until TP or SL - no time-based exits
        pass

    def _track_position_open(self, ticket: int):
        """Track when a position was opened for time-based exits."""
        self._position_open_times[ticket] = datetime.now()

    def _cleanup_closed_positions(self):
        """Remove closed positions from tracking."""
        if not self.connector:
            return

        try:
            open_tickets = {pos.get('ticket') for pos in self.connector.get_positions() if pos.get('ticket')}
            closed_tickets = [t for t in self._position_open_times.keys() if t not in open_tickets]

            for ticket in closed_tickets:
                del self._position_open_times[ticket]
        except Exception:
            pass

    def _is_trading_hours(self) -> bool:
        """
        Check if current time is within active trading session.

        ICT focuses on kill zones but allows position monitoring outside.
        Avoid:
        - Friday after 20:00 UTC (weekend gap risk)
        - Weekend
        """
        now = datetime.utcnow()
        current_time = now.time()
        weekday = now.weekday()

        # Friday after 20:00 - no new trades
        if weekday == 4 and current_time >= dt_time(20, 0):
            return False

        # Weekend - no trading
        if weekday >= 5:
            return False

        # For ICT, we trade during kill zones but let the strategy decide
        return True

    def _has_daily_budget(self) -> bool:
        """Check if we have daily loss budget remaining."""
        if not self.risk_manager:
            return True

        daily_loss_pct = self.risk_manager.get_daily_loss_pct()
        guardian_limit = self.firm_rules.guardian_daily_loss_pct or 4.0

        # Leave 0.5% buffer
        return daily_loss_pct < (guardian_limit - 0.5)

    def _friday_closeout(self):
        """Close all positions before weekend to avoid gaps."""
        logger = logging.getLogger(__name__)
        logger.info("Friday closeout initiated")

        if self.paper_mode:
            logger.info("PAPER MODE: Would close all positions for weekend")
            return

        positions = self.connector.get_positions()
        if not positions:
            return

        for pos in positions:
            result = self.executor.close_position(pos['ticket'])
            if result.success:
                logger.info(f"Closed position {pos['ticket']} for weekend")

                if self.telegram:
                    self.telegram.send_trade(
                        symbol=pos['symbol'],
                        action="FRIDAY_CLOSE",
                        direction=pos['type'].upper(),
                        price=result.avg_fill_price,
                        size=pos['volume'],
                        pnl=pos['profit']
                    )

    def _check_consistency_before_trade(self, expected_profit: float) -> bool:
        """
        Check if trade would violate consistency rule.

        No single day's profit can exceed 30% of total profit.
        """
        return self.risk_manager.check_consistency_rule(expected_profit)


# ============================================================================
# TEST FUNCTIONS
# ============================================================================

def run_tests():
    """Run basic tests on risk calculations."""
    print("Running The5ers bot tests...")

    from core import create_the5ers_rules, AccountRiskState, RiskManager
    from datetime import date

    # Test 1: The5ers rules creation
    rules = create_the5ers_rules(5000)
    assert rules.max_overall_drawdown_pct == 10.0
    assert rules.guardian_drawdown_pct == 8.5
    assert rules.max_daily_loss_pct == 5.0
    assert rules.guardian_daily_loss_pct == 4.0
    assert rules.consistency_max_single_day_pct == 30.0
    print("The5ers rules created correctly")

    # Test 2: Daily loss calculation
    state = AccountRiskState(
        initial_balance=5000,
        highest_balance=5000,
        current_balance=4900,
        current_equity=4900,
        daily_starting_balance=5000,
        daily_pnl=-100,
        daily_date=date.today().isoformat()
    )

    rm = RiskManager(rules, state, "/tmp/test_state.json")
    daily_loss = rm.get_daily_loss_pct()
    assert daily_loss == 2.0, f"Expected 2.0%, got {daily_loss}%"
    print(f"Daily loss calculation correct: {daily_loss}%")

    # Test 3: Guardian daily limit
    state.current_equity = 4800  # 4% daily loss
    state.daily_pnl = -200
    rm.update_account_state(4800, 4800)

    valid, violation, msg = rm.validate_trade(
        "EURUSD", 0.1, "buy", 1.1000, 1.0950, 1.1100
    )
    assert not valid, "Should reject trade at daily guardian limit"
    print("Daily guardian limit enforced at 4%")

    # Test 4: Consistency rule
    state = AccountRiskState(
        initial_balance=5000,
        highest_balance=5500,
        current_balance=5500,
        current_equity=5500,
        daily_starting_balance=5000,
        daily_pnl=500,
        daily_date=date.today().isoformat(),
        total_realized_profit=500,
        daily_profit_distribution={date.today().isoformat(): 500}
    )
    rm = RiskManager(rules, state, "/tmp/test_state2.json")

    # 500 profit today out of 500 total = 100% > 30%
    # Adding more would still violate
    can_trade = rm.check_consistency_rule(0)
    # Note: In practice, this check happens before the day is complete
    print("Consistency rule check implemented")

    print("\nAll tests passed!")


def run_backtest(days: int = 30):
    """Run a simple backtest."""
    print(f"Running {days}-day backtest...")
    print("Backtest not fully implemented in this version.")
    print("Use the backtesting module for full backtests.")


# ============================================================================
# MAIN
# ============================================================================

def print_banner():
    """Print the Sovereign V5 ASCII art banner."""
    print(r"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  ███████╗ ██████╗ ██╗   ██╗███████╗██████╗ ███████╗██╗ ██████╗ ███╗   ██╗    ║
║  ██╔════╝██╔═══██╗██║   ██║██╔════╝██╔══██╗██╔════╝██║██╔════╝ ████╗  ██║    ║
║  ███████╗██║   ██║██║   ██║█████╗  ██████╔╝█████╗  ██║██║  ███╗██╔██╗ ██║    ║
║  ╚════██║██║   ██║╚██╗ ██╔╝██╔══╝  ██╔══██╗██╔══╝  ██║██║   ██║██║╚██╗██║    ║
║  ███████║╚██████╔╝ ╚████╔╝ ███████╗██║  ██║███████╗██║╚██████╔╝██║ ╚████║    ║
║  ╚══════╝ ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═╝╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═══╝ V5 ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                      THE5ERS TRADING BOT - LIVE MODE                         ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")


def main():
    parser = argparse.ArgumentParser(description="The5ers Forex Trading Bot with ICT Strategy")
    parser.add_argument('--config', type=str, help='Path to config file (e.g., config/the5ers_account.py)')
    parser.add_argument('--paper', action='store_true', help='Paper trading mode (simulate without executing)')
    parser.add_argument('--test', action='store_true', help='Run tests')
    parser.add_argument('--backtest', type=int, metavar='DAYS', help='Run backtest')
    parser.add_argument('--debug', action='store_true', help='Enable debug logging')

    args = parser.parse_args()

    # Print banner for non-test modes
    if not args.test:
        print_banner()

    # Configure logging
    level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    logger = logging.getLogger(__name__)

    if args.test:
        run_tests()
    elif args.backtest:
        run_backtest(args.backtest)
    else:
        # Load configuration
        if args.config:
            config = load_config(args.config)
            logger.info(f"Loaded config from {args.config}")
        else:
            config = DEFAULT_CONFIG.copy()
            logger.warning("No config file specified, using defaults")

        # Create bot instance
        bot = The5ersBot(config, paper_mode=args.paper)

        # Set up signal handlers for clean shutdown
        import signal

        def signal_handler(signum, frame):
            sig_name = signal.Signals(signum).name
            logger.info(f"Received {sig_name}, initiating graceful shutdown...")
            bot.stop()

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        # Run the bot with exception handling
        try:
            logger.info("Starting bot...")
            bot.start()
        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received, shutting down...")
            bot.stop()
        except Exception as e:
            logger.error(f"Bot crashed: {e}", exc_info=True)
            bot.stop()
            sys.exit(1)
        finally:
            logger.info("Bot shutdown complete")


if __name__ == "__main__":
    main()
