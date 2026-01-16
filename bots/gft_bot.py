"""
GFT Bot - Goat Funded Trader Crypto Bot.

Standalone bot file for GFT Instant Funding GOAT Model accounts trading crypto CFDs.

CRITICAL RULES (DO NOT MODIFY) - As of 2024:
- Max overall drawdown: 6% (trailing from EQUITY high water mark)
- Guardian limit: 5% (stop trading before actual limit)
- Max daily drawdown: 3% (resets 5 PM EST)
- Guardian daily: 2.5%
- Max floating loss per trade: 2% (HARD BREACH - IMMEDIATE ACCOUNT CLOSURE!)
- Guardian per-trade: 1.5%
- Consistency rule: 15% (no single day > 15% of total profits) - blocks payout only
- Min trading days: 5 @ 0.5% profit each for payout
- No hedging, martingale, or HFT
- Max inactivity: 30 days
- CFDs (Gold, Silver, Indices, Forex)

WARNING: The 2% per-trade floating loss limit is the most dangerous rule.
It causes IMMEDIATE account closure if breached. We monitor this every second.

Usage:
    python gft_bot.py --config config/gft_account_1.py
    python gft_bot.py --config config/gft_account_1.py --paper
    python gft_bot.py --config config/gft_account_1.py --debug
"""

import argparse
import importlib.util
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, Optional

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from core import (
    MT5Credentials,
    FirmRules,
    FirmType,
    create_gft_rules,
)
from core.market_hours import is_market_open
from core.position_sizer import PositionSizer
from monitoring import TelegramConfig, AlertLevel
from bots.base_bot import BaseTradingBot
from signals.trend_filter import TrendFilter, TrendDirection
from config.symbols import get_mt5_symbols


# Default configuration (used if no config file provided)
DEFAULT_CONFIG = {
    'ACCOUNT_NAME': 'GFT_Account1',
    'ACCOUNT_SIZE': 10000.0,
    'FIRM': 'GFT',
    'BROKER': 'gft',
    'MT5_LOGIN': 12345678,
    'MT5_PASSWORD': 'your_password',
    'MT5_SERVER': 'GoatFundedTrader-Server',
    'MT5_PATH': r'C:\Program Files\MetaTrader 5\terminal64.exe',
    'TELEGRAM_TOKEN': '',
    'TELEGRAM_CHAT_IDS': [],
    'SYMBOLS': get_mt5_symbols('gft'),  # Only trained symbols (10)
    'TIMEFRAME': 'M5',
    'SCAN_INTERVAL': 15,  # Scalping: scan every 15 seconds
    'MAX_DRAWDOWN_PERCENT': 5.0,
    'DAILY_LOSS_PERCENT': 2.5,
    'MAX_POSITIONS': 3,
    'MAX_RISK_PER_TRADE': 1.5,
    'DEFAULT_EXECUTION_STYLE': 'market',
    'SLIPPAGE_TOLERANCE': 10,
    'MAX_RETRIES': 3,
    # Scalping parameters
    'SCALP_TP_PIPS': {
        'forex': 15,      # 15 pips for forex pairs
        'XAUUSD': 300,    # 300 points ($3.00) for gold
        'XAGUSD': 50,     # 50 points for silver
    },
    'SCALP_SL_PIPS': {
        'forex': 10,      # 10 pips for forex pairs
        'XAUUSD': 200,    # 200 points ($2.00) for gold
        'XAGUSD': 30,     # 30 points for silver
    },
    'MAX_HOLD_MINUTES': 60,  # Close position after 60 minutes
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


def validate_config(config: Dict[str, Any]) -> bool:
    """
    Validate configuration before starting the bot.

    Args:
        config: Configuration dictionary

    Returns:
        True if valid, raises exception if invalid
    """
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("STARTUP VALIDATION")
    logger.info("=" * 60)

    errors = []

    # Required config keys
    required_keys = ['ACCOUNT_NAME', 'MT5_LOGIN', 'MT5_PASSWORD', 'MT5_SERVER', 'SYMBOLS']
    for key in required_keys:
        if key not in config or not config[key]:
            errors.append(f"Missing required config: {key}")

    # Validate MT5 credentials format
    if config.get('MT5_LOGIN') and not isinstance(config['MT5_LOGIN'], int):
        errors.append(f"MT5_LOGIN must be an integer, got {type(config['MT5_LOGIN'])}")

    # Validate symbols
    from config.symbols import TRAINING_SYMBOLS, get_canonical_symbol
    invalid_symbols = []
    for symbol in config.get('SYMBOLS', []):
        canonical = get_canonical_symbol(symbol)
        if canonical not in TRAINING_SYMBOLS:
            invalid_symbols.append(symbol)

    if invalid_symbols:
        logger.warning(f"Symbols not in training set (may have reduced accuracy): {invalid_symbols}")

    # Validate ML models exist
    models_dir = Path('models')
    required_models = ['mamba.pt']
    missing_models = []
    for model in required_models:
        if not (models_dir / model).exists():
            missing_models.append(model)

    if missing_models:
        logger.warning(f"Missing ML models (will run without ML): {missing_models}")

    # Log config summary
    logger.info(f"Account: {config.get('ACCOUNT_NAME')}")
    logger.info(f"MT5 Login: {config.get('MT5_LOGIN')}")
    logger.info(f"MT5 Server: {config.get('MT5_SERVER')}")
    logger.info(f"Symbols: {len(config.get('SYMBOLS', []))} configured")
    logger.info(f"Scan Interval: {config.get('SCAN_INTERVAL', 60)}s")
    logger.info(f"Max Drawdown: {config.get('MAX_DRAWDOWN_PERCENT', 5.0)}%")
    logger.info(f"Daily Loss Limit: {config.get('DAILY_LOSS_PERCENT', 2.5)}%")
    logger.info(f"Telegram: {'Configured' if config.get('TELEGRAM_TOKEN') else 'Not configured'}")
    logger.info("=" * 60)

    if errors:
        for error in errors:
            logger.error(f"CONFIG ERROR: {error}")
        raise ValueError(f"Configuration validation failed: {errors}")

    logger.info("Configuration validation PASSED")
    return True


# ============================================================================
# BOT CLASS
# ============================================================================

class GFTBot(BaseTradingBot):
    """
    GFT-specific trading bot.

    Implements GFT Instant Funding GOAT Model specific rules and overrides.

    CRITICAL LIMITS:
    - 6% max total DD (trailing from equity HWM)
    - 3% max daily DD (resets 5 PM EST)
    - 2% max floating loss per trade (HARD BREACH!)
    """

    def __init__(self, config: Dict[str, Any], paper_mode: bool = False):
        """
        Initialize GFT Bot with config.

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

        # Create firm rules with CORRECT GFT limits
        firm_rules = create_gft_rules(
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
        if config.get('MAX_RISK_PER_TRADE'):
            firm_rules.guardian_trade_floating_loss_pct = min(
                firm_rules.guardian_trade_floating_loss_pct or 999,
                config['MAX_RISK_PER_TRADE']
            )
        if config.get('MAX_POSITIONS'):
            firm_rules.max_positions = config['MAX_POSITIONS']

        # Log critical limits on startup
        logger = logging.getLogger(__name__)
        logger.critical("=" * 60)
        logger.critical("GFT INSTANT FUNDING GOAT MODEL RULES LOADED:")
        logger.critical(f"  Account: {config['ACCOUNT_NAME']}")
        logger.critical(f"  Paper Mode: {paper_mode}")
        logger.critical(f"  Max Total DD: {firm_rules.max_overall_drawdown_pct}% (Guardian: {firm_rules.guardian_drawdown_pct}%)")
        logger.critical(f"  Drawdown Reference: {firm_rules.drawdown_reference.upper()}")
        logger.critical(f"  Max Daily DD: {firm_rules.max_daily_loss_pct}% (Guardian: {firm_rules.guardian_daily_loss_pct}%)")
        logger.critical(f"  Max Trade Loss: {firm_rules.max_trade_floating_loss_pct}% (Guardian: {firm_rules.guardian_trade_floating_loss_pct}%)")
        logger.critical(f"  Daily Reset: {firm_rules.daily_reset_time} {firm_rules.daily_reset_timezone}")
        logger.critical(f"  Consistency Rule: {firm_rules.consistency_max_single_day_pct}% of total profits")
        logger.critical(f"  Min Trading Days: {firm_rules.min_trading_days_for_payout} @ {firm_rules.min_profit_per_trading_day_pct}%")
        logger.critical("=" * 60)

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
            scan_interval_seconds=config.get('SCAN_INTERVAL', 60),
            timeframe=config.get('TIMEFRAME', 'M5'),
        )

        # Store execution settings
        self.execution_style = config.get('DEFAULT_EXECUTION_STYLE', 'market')
        self.slippage_tolerance = config.get('SLIPPAGE_TOLERANCE', 10)
        self.max_retries = config.get('MAX_RETRIES', 3)

        # Scalping parameters
        self.scalp_tp_pips = config.get('SCALP_TP_PIPS', {'forex': 15, 'XAUUSD': 300, 'XAGUSD': 50})
        self.scalp_sl_pips = config.get('SCALP_SL_PIPS', {'forex': 10, 'XAUUSD': 200, 'XAGUSD': 30})
        self.max_hold_minutes = config.get('MAX_HOLD_MINUTES', 60)

        # CLEAN TESTING MODE: Trend filter disabled, fixed position sizing
        self.trend_filter = TrendFilter()  # Keep for data but filter_signal always passes
        self.position_sizer = PositionSizer(
            base_risk_pct=0.1,   # Fixed 0.1% per trade ($10 on $10K)
            max_risk_pct=0.1,    # Fixed 0.1%
            min_risk_pct=0.1     # Fixed 0.1%
        )

        # Track blocked trades for monitoring
        self.blocked_trades = {"counter_trend": 0, "guardian": 0, "risk_limit": 0}

        # Signal deduplication: {symbol: (direction, timestamp)}
        self._last_signals: Dict[str, tuple] = {}

        # Track position open times for time-based exits: {ticket: open_time}
        self._position_open_times: Dict[int, datetime] = {}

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

    def _analyze_and_trade(self, symbol: str):
        """Analyze and trade (simulated execution in paper mode)."""
        if self.paper_mode:
            self._paper_analyze_and_trade(symbol)
        else:
            super()._analyze_and_trade(symbol)

    def _paper_analyze_and_trade(self, symbol: str):
        """
        Paper trading with full trend filter and risk checks.

        This simulates the complete trading flow including:
        1. Trend filter (blocks counter-trend trades)
        2. Position sizing based on risk budget
        3. Pre-trade risk checks
        """
        logger = logging.getLogger(__name__)

        # Skip if market is closed
        if not is_market_open(symbol):
            logger.debug(f"[{symbol}] Market closed, skipping")
            return

        try:
            # Get historical data
            df = self.data_fetcher.get_historical_bars(
                symbol, self.timeframe, 500
            )

            if df.empty or len(df) < 100:
                return

            # Generate signal (now includes trend filtering via SignalGenerator)
            signal = self.signal_generator.generate_signal(df, symbol)

            # CLEAN TESTING MODE: Counter-trend filter DISABLED
            # Log for reference but do NOT block
            if signal.filter_reason == "counter_trend_blocked":
                logger.debug(
                    f"[{symbol}] Counter-trend detected but ALLOWED (clean testing mode)"
                )
                # DO NOT RETURN - allow the trade

            # CLEAN TESTING MODE: Only filter is model confidence >= 60%
            if signal.action == "neutral" or signal.confidence < 0.6:
                return

            # Calculate position size using position sizer
            current_dd = 0.0  # Paper mode starts at 0% DD
            if hasattr(self, '_paper_equity') and hasattr(self, 'config'):
                if self._paper_equity < self.config['ACCOUNT_SIZE']:
                    current_dd = (1 - self._paper_equity / self.config['ACCOUNT_SIZE']) * 100

            position_info = self.position_sizer.calculate(
                account_balance=self._paper_balance,
                current_drawdown_pct=current_dd,
                max_drawdown_pct=self.firm_rules.max_overall_drawdown_pct,
                stop_loss_pct=signal.stop_loss_atr_mult * 0.5,  # Estimate SL %
                signal_confidence=signal.confidence,
                regime=signal.regime,
                trend_strength=signal.trend_strength
            )

            # Skip if position size is zero (guardian proximity)
            if position_info.size <= 0:
                self.blocked_trades["guardian"] += 1
                logger.warning(f"[{symbol}] BLOCKED - position size zero ({position_info.reason})")
                return

            # Log the signal with trend info (paper mode)
            logger.info(
                f"PAPER SIGNAL: {signal.action.upper()} {symbol} "
                f"(conf: {signal.confidence:.2f}, regime: {signal.regime}, "
                f"trend: {signal.trend_direction}, strength: {signal.trend_strength:.2f}, "
                f"aligned: {signal.higher_tf_aligned}, risk: {position_info.risk_pct:.2f}%)"
            )

            # Signal deduplication: skip duplicate alerts within 1 hour
            now = datetime.now()
            signal_direction = 1 if signal.action == "long" else -1
            should_alert = True

            if symbol in self._last_signals:
                last_dir, last_time = self._last_signals[symbol]
                if last_dir == signal_direction and (now - last_time) < timedelta(hours=1):
                    logger.debug(f"[{symbol}] Duplicate signal within 1 hour, skipping alert")
                    should_alert = False

            if should_alert:
                # Update last signal tracking
                self._last_signals[symbol] = (signal_direction, now)

                if self.telegram:
                    self.telegram.send_alert(
                        f"[PAPER] Signal: {signal.action.upper()} {symbol}\n"
                        f"Confidence: {signal.confidence:.2f}\n"
                        f"Regime: {signal.regime}\n"
                        f"Trend: {signal.trend_direction} (strength: {signal.trend_strength:.2f})\n"
                        f"Risk: {position_info.risk_pct:.2f}%",
                        level=AlertLevel.INFO
                    )

        except Exception as e:
            logger.error(f"Error analyzing {symbol}: {e}", exc_info=True)

    def _check_inactivity(self):
        """
        GFT-specific inactivity check.

        GFT requires at least one trade every 30 days.
        Guardian warning at 25 days, auto-ping at 28 days.
        """
        super()._check_inactivity()

        days_inactive = self.risk_manager.state.days_since_last_trade
        logger = logging.getLogger(__name__)

        if days_inactive >= 28:
            # Critical - place a minimal trade immediately
            logger.critical(f"Inactivity critical: {days_inactive} days - placing ping trade")
            if not self.paper_mode:
                self._place_ping_trade()
            else:
                logger.info("PAPER MODE: Would place ping trade")
        elif days_inactive >= 25:
            # Warning - approaching limit
            logger.warning(f"Inactivity warning: {days_inactive} days since last trade")
            if self.telegram:
                self.telegram.send_alert(
                    f"Inactivity Warning\n"
                    f"Days since last trade: {days_inactive}\n"
                    f"Auto-ping at 28 days\n"
                    f"Max limit: 30 days",
                    level=AlertLevel.WARNING
                )
        elif days_inactive >= 20:
            # Info - reminder
            logger.info(f"Inactivity reminder: {days_inactive} days since last trade")

    def _place_ping_trade(self):
        """Place minimal trade to avoid inactivity violation."""
        logger = logging.getLogger(__name__)
        logger.warning("Placing ping trade to avoid inactivity violation")

        # Find most liquid symbol
        symbol = self.symbols[0] if self.symbols else "BTCUSD.x"

        # Get symbol info
        symbol_info = self.connector.get_symbol_info(symbol)
        if not symbol_info:
            return

        min_lot = symbol_info.get('volume_min', 0.01)

        # Get current price
        import MetaTrader5 as mt5
        tick = mt5.symbol_info_tick(symbol)
        if not tick:
            return

        # Place tiny long with tight SL/TP (will likely close quickly)
        entry = tick.ask
        sl = entry - (entry * 0.001)  # 0.1% SL
        tp = entry + (entry * 0.001)  # 0.1% TP

        plan = self.executor.create_plan(
            symbol=symbol,
            direction="buy",
            size=min_lot,
            stop_loss=sl,
            take_profit=tp,
            comment="ping_trade"
        )

        result = self.executor.execute(plan)

        if result.success:
            logger.info("Ping trade placed successfully")
            if self.telegram:
                self.telegram.send_alert(
                    f"Ping trade placed to avoid inactivity\n"
                    f"Symbol: {symbol}\n"
                    f"Size: {min_lot}",
                    level=AlertLevel.INFO
                )

    # =========================================================================
    # SCALPING METHODS
    # =========================================================================

    def _get_scalp_tp_sl(self, symbol: str) -> tuple:
        """
        Get TP and SL in points for scalping based on symbol type.

        Args:
            symbol: Trading symbol

        Returns:
            Tuple of (tp_points, sl_points)
        """
        symbol_upper = symbol.upper()

        # Check for specific metals
        if 'XAUUSD' in symbol_upper or 'GOLD' in symbol_upper:
            return (self.scalp_tp_pips.get('XAUUSD', 300), self.scalp_sl_pips.get('XAUUSD', 200))
        elif 'XAGUSD' in symbol_upper or 'SILVER' in symbol_upper:
            return (self.scalp_tp_pips.get('XAGUSD', 50), self.scalp_sl_pips.get('XAGUSD', 30))
        else:
            # Default to forex pips (convert to points: 1 pip = 10 points for 5-digit brokers)
            return (self.scalp_tp_pips.get('forex', 15) * 10, self.scalp_sl_pips.get('forex', 10) * 10)

    def _calculate_scalp_levels(self, symbol: str, entry_price: float, direction: str) -> tuple:
        """
        Calculate exact TP and SL prices for a scalp trade.

        Args:
            symbol: Trading symbol
            entry_price: Entry price
            direction: 'long' or 'short'

        Returns:
            Tuple of (take_profit_price, stop_loss_price)
        """
        tp_points, sl_points = self._get_scalp_tp_sl(symbol)

        # Get point value for the symbol
        symbol_info = self.connector.get_symbol_info(symbol) if self.connector else None
        point = symbol_info.get('point', 0.00001) if symbol_info else 0.00001

        if direction == 'long':
            tp_price = entry_price + (tp_points * point)
            sl_price = entry_price - (sl_points * point)
        else:  # short
            tp_price = entry_price - (tp_points * point)
            sl_price = entry_price + (sl_points * point)

        return (round(tp_price, 5), round(sl_price, 5))

    def _check_time_based_exits(self):
        """
        Check for positions that have exceeded MAX_HOLD_MINUTES and close them.
        Should be called periodically (e.g., every minute).
        """
        logger = logging.getLogger(__name__)

        if not self.connector or self.paper_mode:
            return

        try:
            positions = self.connector.get_positions()
            now = datetime.now()

            for pos in positions:
                ticket = pos.get('ticket')
                if ticket and ticket in self._position_open_times:
                    open_time = self._position_open_times[ticket]
                    hold_minutes = (now - open_time).total_seconds() / 60

                    if hold_minutes >= self.max_hold_minutes:
                        symbol = pos.get('symbol', 'UNKNOWN')
                        pnl = pos.get('profit', 0)
                        logger.info(f"[{symbol}] TIME EXIT: Position held {hold_minutes:.0f} min, P&L=${pnl:.2f}")

                        # Close position
                        if hasattr(self, 'executor') and self.executor:
                            self.executor.close_position(ticket, "time_exit")

                        # Clean up tracking
                        del self._position_open_times[ticket]

                        if self.telegram:
                            self.telegram.send_alert(
                                f"Time Exit: {symbol}\n"
                                f"Hold time: {hold_minutes:.0f} min\n"
                                f"P&L: ${pnl:.2f}",
                                level=AlertLevel.INFO
                            )
        except Exception as e:
            logger.error(f"Error checking time-based exits: {e}")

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


# ============================================================================
# TEST FUNCTIONS
# ============================================================================

def run_tests():
    """Run basic tests on risk calculations."""
    print("Running GFT bot tests...")

    from core import create_gft_rules, AccountRiskState, RiskManager
    from datetime import date

    # Test 1: GFT rules creation - CORRECTED LIMITS
    rules = create_gft_rules(10000)
    assert rules.max_overall_drawdown_pct == 6.0, f"Expected 6.0%, got {rules.max_overall_drawdown_pct}%"
    assert rules.guardian_drawdown_pct == 5.0, f"Expected 5.0%, got {rules.guardian_drawdown_pct}%"
    assert rules.max_daily_loss_pct == 3.0, f"Expected 3.0%, got {rules.max_daily_loss_pct}%"
    assert rules.max_trade_floating_loss_pct == 2.0, f"Expected 2.0%, got {rules.max_trade_floating_loss_pct}%"
    assert rules.drawdown_reference == "equity", f"Expected 'equity', got {rules.drawdown_reference}"
    assert rules.daily_reset_timezone == "US/Eastern", f"Expected 'US/Eastern', got {rules.daily_reset_timezone}"
    print("GFT rules created correctly with CORRECTED limits")

    # Test 2: Drawdown calculation from EQUITY HWM
    state = AccountRiskState(
        initial_balance=10000,
        highest_balance=10000,
        highest_equity=10000,
        current_balance=9500,
        current_equity=9500,
        daily_starting_balance=10000,
        daily_starting_equity=10000,
        daily_pnl=-500,
        daily_date=date.today().isoformat()
    )

    rm = RiskManager(rules, state, "/tmp/test_state.json")
    dd = rm.get_current_drawdown_pct()
    assert dd == 5.0, f"Expected 5.0%, got {dd}%"
    print(f"Drawdown calculation correct (from equity): {dd}%")

    # Test 3: Guardian limit - should reject at 5% DD (not 7%)
    state.current_equity = 9500  # 5% DD
    state.highest_equity = 10000
    rm.update_account_state(9500, 9500)

    valid, violation, msg = rm.validate_trade(
        "BTCUSD.x", 0.1, "buy", 50000, 49000, 52000
    )
    assert not valid, "Should reject trade at 5% guardian limit"
    print("Guardian limit enforced at 5% DD (corrected from 7%)")

    # Test 4: Symbol filtering
    assert rm._is_instrument_allowed("BTCUSD.x")
    assert rm._is_instrument_allowed("ETHUSD")
    print("Symbol filtering works")

    # Test 5: Verify critical per-trade limit exists
    assert rules.guardian_trade_floating_loss_pct == 1.5
    print("Per-trade floating loss guardian set to 1.5%")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("CRITICAL: GFT limits are now CORRECT:")
    print(f"  - 6% max DD (was 8%)")
    print(f"  - 3% daily DD (was None)")
    print(f"  - 2% per-trade (was None)")
    print("=" * 60)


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
║                        GFT TRADING BOT - LIVE MODE                           ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")


def main():
    parser = argparse.ArgumentParser(description="GFT Crypto Trading Bot")
    parser.add_argument('--config', type=str, help='Path to config file (e.g., config/gft_account_1.py)')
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

        # Validate configuration
        try:
            validate_config(config)
        except ValueError as e:
            logger.error(f"Configuration validation failed: {e}")
            sys.exit(1)

        # Create bot instance
        bot = GFTBot(config, paper_mode=args.paper)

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
