"""
GFT Bot - Goat Funded Trader Bot with ICT/Smart Money Concepts Strategy.

Standalone bot file for GFT Instant Funding GOAT Model accounts.

ICT SMART MONEY CONCEPTS STRATEGY:
- Asian session: 00:00-05:00 UTC (marks range, identifies liquidity)
- London Kill Zone: 08:00-10:00 UTC (primary trading window)
- NY Kill Zone: 14:30-16:30 UTC (secondary trading window)
- Entry: Liquidity sweep + MSS + FVG/OB retest
- TP: Opposite liquidity level
- SL: Beyond swept level + buffer
- Minimum R:R = 1:2
- Skip Monday Asian, Friday NY
- One trade per symbol per kill zone

CRITICAL GFT RULES (DO NOT MODIFY):
- Max overall drawdown: 6% (trailing from EQUITY high water mark)
- Guardian limit: 5% (stop trading before actual limit)
- Max daily drawdown: 3% (resets 5 PM EST)
- Max floating loss per trade: 2% (HARD BREACH!)

Usage:
    python gft_bot.py --config config/gft_account_2.py
    python gft_bot.py --config config/gft_account_2.py --paper
    python gft_bot.py --config config/gft_account_2.py --debug
"""

import argparse
import importlib.util
import logging
import sys
import time
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Dict, Any, Optional
import pytz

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
from core.trailing_stop import TrailingStopManager
from core.execution_filter import get_execution_timing
from monitoring import TelegramConfig, AlertLevel
from bots.base_bot import BaseTradingBot
from signals.ict_strategy import ICTStrategy, ICTSignal
from core.ict_state import ICTState
from config.trading_constants import TRAILING_STOP_ENABLED, RANGE_MAX_HOLD_HOURS
from config.asset_class_params import get_asset_class

import numpy as np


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
    # ICT Strategy: Major forex pairs
    'SYMBOLS': ['EURUSD.x', 'GBPUSD.x', 'USDJPY.x'],
    'STRATEGY': 'ict',
    'TIMEFRAMES': ['M1', 'M5', 'M15', 'H1', 'H4', 'D1'],  # Multi-timeframe
    'SCAN_INTERVAL': 15,  # Scan every 15 seconds during kill zones
    'MAX_DRAWDOWN_PERCENT': 5.0,
    'DAILY_LOSS_PERCENT': 2.5,
    'MAX_POSITIONS': 3,
    'RISK_PER_TRADE': 0.5,  # 0.5% risk per trade
    'MAX_TRADES_PER_SESSION': 1,  # One per symbol per kill zone
    'DEFAULT_EXECUTION_STYLE': 'market',
    'SLIPPAGE_TOLERANCE': 10,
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

    # Validate symbols (only for ML-based strategies, not multi-strategy)
    strategy = config.get('STRATEGY', 'ict')
    if strategy != 'multi':
        from config.symbols import TRAINING_SYMBOLS, get_canonical_symbol
        invalid_symbols = []
        for symbol in config.get('SYMBOLS', []):
            canonical = get_canonical_symbol(symbol)
            if canonical not in TRAINING_SYMBOLS:
                invalid_symbols.append(symbol)

        if invalid_symbols:
            logger.warning(f"Symbols not in training set (may have reduced accuracy): {invalid_symbols}")

    # Validate ML models exist (only for ML-based strategies)
    if strategy not in ['multi', 'ict']:
        models_dir = Path('models')
        required_models = ['mamba.pt']
        missing_models = []
        for model in required_models:
            if not (models_dir / model).exists():
                missing_models.append(model)

        if missing_models:
            logger.warning(f"Missing ML models (will run without ML): {missing_models}")

    # Log config summary - use GFT actual limits (6% total, 3% daily)
    logger.info(f"Account: {config.get('ACCOUNT_NAME')}")
    logger.info(f"MT5 Login: {config.get('MT5_LOGIN')}")
    logger.info(f"MT5 Server: {config.get('MT5_SERVER')}")
    logger.info(f"Strategy: {config.get('STRATEGY', 'ict')}")
    logger.info(f"Symbols: {len(config.get('SYMBOLS', []))} configured")
    logger.info(f"Scan Interval: {config.get('SCAN_INTERVAL', 60)}s")
    # Show actual GFT firm limits, not config overrides
    logger.info(f"Max Drawdown: 6.0% (GFT limit, guardian: {config.get('MAX_DRAWDOWN_PERCENT', 5.0)}%)")
    logger.info(f"Daily Loss Limit: 3.0% (GFT limit, guardian: {config.get('DAILY_LOSS_PERCENT', 2.5)}%)")
    logger.info(f"Per-Trade Floating: 2.0% (HARD BREACH, guardian: 1.5%)")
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
    GFT-specific trading bot with ICT/Smart Money Concepts strategy.

    ICT SMART MONEY CONCEPTS:
    - Asian session: 00:00-05:00 UTC (marks range, identifies liquidity)
    - London Kill Zone: 08:00-10:00 UTC (primary)
    - NY Kill Zone: 14:30-16:30 UTC (secondary)
    - Entry: Liquidity sweep + MSS + FVG/OB retest
    - Minimum R:R = 1:2

    CRITICAL GFT LIMITS:
    - 6% max total DD (trailing from equity HWM)
    - 3% max daily DD (resets 5 PM EST)
    - 2% max floating loss per trade (HARD BREACH!)
    """

    def __init__(self, config: Dict[str, Any], paper_mode: bool = False):
        """
        Initialize GFT Bot with ICT strategy.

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
        if config.get('MAX_POSITIONS'):
            firm_rules.max_positions = config['MAX_POSITIONS']

        # Log strategy and limits on startup
        logger = logging.getLogger(__name__)
        strategy_name = config.get('STRATEGY', 'ict')

        # Dynamic banner based on strategy
        if strategy_name == 'multi':
            banner_title = "GFT BOT - MULTI-STRATEGY ENGINE"
        elif strategy_name == 'ict':
            banner_title = "GFT BOT - ICT SMART MONEY CONCEPTS"
        else:
            banner_title = "GFT BOT - ML TRADING"

        logger.info("=" * 60)
        logger.info(banner_title)
        logger.info("=" * 60)
        logger.info(f"  Account: {config['ACCOUNT_NAME']}")
        logger.info(f"  Paper Mode: {paper_mode}")
        logger.info(f"  Strategy: {strategy_name}")
        logger.info(f"  Symbols: {len(config['SYMBOLS'])} configured")
        logger.info(f"  Risk per Trade: {config.get('RISK_PER_TRADE', 0.5)}%")

        if strategy_name == 'ict':
            logger.info(f"  Min R:R Ratio: {config.get('MIN_RR_RATIO', 2.0)}")
            logger.info("  Kill Zones (UTC):")
            logger.info("    - London: 08:00-10:00")
            logger.info("    - NY: 14:30-16:30")
        elif strategy_name == 'multi':
            logger.info("  Per-asset-class optimization enabled")
            logger.info("  All entries via LIMIT orders")

        logger.info("=" * 60)
        logger.info(f"  Max Total DD: {firm_rules.max_overall_drawdown_pct}%")
        logger.info(f"  Max Daily DD: {firm_rules.max_daily_loss_pct}%")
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
        self.slippage_tolerance = config.get('SLIPPAGE_TOLERANCE', 10)
        self.max_retries = config.get('MAX_RETRIES', 3)

        # Initialize strategy based on STRATEGY config
        self.strategy_name = config.get('STRATEGY', 'ict')
        self.using_multi_strategy = (self.strategy_name == 'multi')
        self.risk_per_trade = config.get('RISK_PER_TRADE', 0.5)
        self.timeframes = config.get('TIMEFRAMES', ['M1', 'M5', 'M15', 'H1', 'H4', 'D1'])

        if self.using_multi_strategy:
            # Multi-strategy engine - per-asset-class optimization
            from signals.strategy_engine import StrategyEngine
            self.strategy_engine = StrategyEngine(
                account_balance=config['ACCOUNT_SIZE']
            )
            self.ict_state = None  # Not used with multi-strategy
            self.strategy = None   # Not used with multi-strategy
            logger.info("Multi-strategy engine initialized")
        else:
            # ICT Strategy with config parameters
            ict_config = {
                'MIN_ASIAN_RANGE_PIPS': config.get('MIN_ASIAN_RANGE_PIPS', 10),
                'MAX_ASIAN_RANGE_PIPS': config.get('MAX_ASIAN_RANGE_PIPS', 50),
                'MIN_RR_RATIO': config.get('MIN_RR_RATIO', 2.0),
                'SWEEP_BUFFER_PIPS': config.get('SWEEP_BUFFER_PIPS', 5),
                'FVG_MIN_SIZE_PIPS': config.get('FVG_MIN_SIZE_PIPS', 3),
            }
            self.strategy = ICTStrategy(ict_config)
            self.ict_state = ICTState()  # Track pending limit orders
            self.strategy_engine = None  # Not used with ICT
            logger.info("ICT Strategy initialized")

        # Position sizing
        self.position_sizer = PositionSizer(
            base_risk_pct=self.risk_per_trade,
            max_risk_pct=self.risk_per_trade,
            min_risk_pct=self.risk_per_trade
        )

        # Track position open times: {ticket: open_time}
        self._position_open_times: Dict[int, datetime] = {}

        # Track position strategies for time-based exits: {ticket: strategy_name}
        self._position_strategies: Dict[int, str] = {}

        # Initialize trailing stop manager
        self.trailing_stop_manager = TrailingStopManager()

        # Track trades today for logging
        self._trades_executed_today = 0

    def _calculate_atr_for_symbol(self, symbol: str, period: int = 14) -> float:
        """
        Calculate ATR for a symbol using M5 bars.

        This is used for forex ATR-based trailing stops per research:
        "Forex: 33-40% of daily ATR for trailing"

        Args:
            symbol: Trading symbol
            period: ATR period (default 14)

        Returns:
            ATR value or 0 if unable to calculate
        """
        if not self.connector:
            return 0.0

        try:
            # Fetch enough bars for ATR calculation (period + buffer)
            bars_needed = period + 10
            rates = self.connector.get_rates(symbol, 'M5', bars_needed)

            if rates is None or len(rates) < period + 1:
                return 0.0

            # Convert to arrays
            if hasattr(rates, 'to_dict'):
                # DataFrame
                high = rates['high'].values
                low = rates['low'].values
                close = rates['close'].values
            else:
                # List of dicts
                high = np.array([r.get('high', r.get('High', 0)) for r in rates])
                low = np.array([r.get('low', r.get('Low', 0)) for r in rates])
                close = np.array([r.get('close', r.get('Close', 0)) for r in rates])

            # Calculate True Range
            # TR = max(high - low, abs(high - prev_close), abs(low - prev_close))
            prev_close = np.roll(close, 1)
            prev_close[0] = close[0]

            tr1 = high - low
            tr2 = np.abs(high - prev_close)
            tr3 = np.abs(low - prev_close)
            tr = np.maximum(np.maximum(tr1, tr2), tr3)

            # Simple ATR (average of last period TRs)
            atr = np.mean(tr[-period:])
            return float(atr)

        except Exception as e:
            logging.getLogger(__name__).debug(f"Error calculating ATR for {symbol}: {e}")
            return 0.0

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

    def _analyze_and_trade(self, symbol: str):
        """
        Analyze symbol and place LIMIT orders.

        Routes to appropriate strategy based on STRATEGY config:
        - 'multi': Uses StrategyEngine with per-asset-class optimization
        - 'ict': Uses ICT Smart Money Concepts
        """
        if self.paper_mode:
            self._paper_analyze_and_trade(symbol)
            return

        logger = logging.getLogger(__name__)

        # Route to appropriate strategy
        if self.using_multi_strategy:
            self._multi_strategy_analyze(symbol)
            return

        # ICT Strategy flow
        try:
            # STEP 1: Check pending limit orders first
            self._check_pending_orders(symbol)

            # Check if we already have a pending order for this symbol
            pending_order = self.ict_state.get_pending_limit_order(symbol)
            if pending_order:
                logger.debug(f"[{symbol}] Already have pending limit order #{pending_order.order_ticket}")
                return

            # Check if already have position in this symbol
            positions = self.connector.get_positions(symbol)
            if positions:
                logger.debug(f"[{symbol}] Already have position")
                return

            # Fetch multi-timeframe data
            data = self._fetch_multi_timeframe_data(symbol)

            if 'M5' not in data or data['M5'].empty:
                logger.debug(f"[{symbol}] Insufficient M5 data")
                return

            # Generate ICT signal (now returns limit order details)
            signal = self.strategy.generate_signal(symbol, data)

            # Skip if no signal
            if signal.action == 'neutral':
                logger.debug(f"[{symbol}] {signal.reason}")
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

            # Place LIMIT ORDER (not market order!)
            logger.info(
                f"[{symbol}] ICT LIMIT ORDER: {signal.action.upper()} LIMIT @ {signal.entry_price:.5f}\n"
                f"  Entry Zone: {signal.entry_zone_bottom:.5f}-{signal.entry_zone_top:.5f} ({signal.entry_type.upper()})\n"
                f"  Confluence: {signal.confluence}\n"
                f"  SL: {signal.stop_loss:.5f} | TP: {signal.take_profit:.5f}\n"
                f"  R:R = 1:{signal.r_r_ratio:.1f} | Lots: {lots} | Expiry: {signal.expiry_minutes}min"
            )

            # Place limit order via connector
            result = self.connector.place_limit_order(
                symbol=symbol,
                direction=direction,
                volume=lots,
                limit_price=signal.entry_price,
                sl=signal.stop_loss,
                tp=signal.take_profit,
                expiry_minutes=signal.expiry_minutes,
                comment=f"ICT_{signal.entry_type}_{signal.kill_zone}"
            )

            if result.get('success'):
                self._trades_executed_today += 1
                order_ticket = result.get('ticket')

                # Track pending order in ICTState
                from datetime import timedelta
                expiry_time = datetime.utcnow() + timedelta(minutes=signal.expiry_minutes)

                self.ict_state.add_pending_limit_order(
                    symbol=symbol,
                    order_ticket=order_ticket,
                    direction=direction,
                    limit_price=signal.entry_price,
                    stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit,
                    entry_zone_top=signal.entry_zone_top,
                    entry_zone_bottom=signal.entry_zone_bottom,
                    entry_type=signal.entry_type,
                    kill_zone=signal.kill_zone,
                    expires_at=expiry_time,
                    confluence=signal.confluence
                )

                logger.info(f"[{symbol}] Limit order placed: Ticket #{order_ticket}")

                if self.telegram:
                    self.telegram.send_alert(
                        f"ICT {signal.action.upper()} LIMIT {symbol}\n"
                        f"Limit Price: {signal.entry_price:.5f}\n"
                        f"Entry Zone: {signal.entry_zone_bottom:.5f}-{signal.entry_zone_top:.5f}\n"
                        f"SL: {signal.stop_loss:.5f}\n"
                        f"TP: {signal.take_profit:.5f}\n"
                        f"R:R: 1:{signal.r_r_ratio:.1f}\n"
                        f"Confluence: {', '.join(signal.confluence)}\n"
                        f"Expiry: {signal.expiry_minutes}min",
                        level=AlertLevel.INFO
                    )
            else:
                logger.error(f"[{symbol}] Limit order failed: {result.get('message')}")

        except Exception as e:
            logger.error(f"[{symbol}] Error in analyze_and_trade: {e}", exc_info=True)

    def _multi_strategy_analyze(self, symbol: str):
        """
        Analyze symbol using multi-strategy engine + ML ensemble.

        Two signal sources:
        1. Strategy engine (per-asset-class rules) - ML adjusts lot size
        2. ML ensemble (independent) - generates signals when rules don't

        ML confluence scoring adjusts position size:
        - Full agreement (regime + MR + XGB): 1.5x lots
        - Partial agreement: 1.0x lots (unchanged)
        - Disagreement: 0.5x lots (halved, still trades)
        """
        logger = logging.getLogger(__name__)

        try:
            # Check if already have position in this symbol
            positions = self.connector.get_positions(symbol)
            if positions:
                logger.debug(f"[{symbol}] Already have position")
                return

            # Fetch data
            df = self.data_fetcher.get_historical_bars(symbol, 'M5', 500)
            if df is None or len(df) < 100:
                logger.debug(f"[{symbol}] Insufficient data")
                return

            # Get current spread
            tick = self.connector.get_tick(symbol)
            if tick is None:
                logger.debug(f"[{symbol}] No tick data")
                return

            from config.symbols import price_to_pips, get_asset_class
            current_spread = price_to_pips(symbol, tick['ask'] - tick['bid'])
            asset_class = get_asset_class(symbol)

            logger.debug(f"[{symbol}] {asset_class} | Checking strategy...")

            # Get account balance for position sizing
            account_info = self.connector.get_account_info()

            # Update strategy engine balance
            self.strategy_engine.update_balance(account_info['balance'])

            # =================================================================
            # Run ML analysis on every symbol (needed for both confluence & independent signals)
            # =================================================================
            ml_data = self._compute_ml_features(symbol, df, tick)

            # =================================================================
            # SOURCE 1: Strategy engine signal
            # =================================================================
            signal = self.strategy_engine.process_symbol(
                symbol=symbol,
                df=df,
                current_spread=current_spread,
                current_bid=tick['bid'],
                current_ask=tick['ask']
            )

            if signal is not None:
                # Strategy found a signal - apply ML confluence sizing
                ml_multiplier, ml_info_str = self._ml_size_adjustment(signal, ml_data)
                self._place_signal(symbol, signal, tick, account_info, ml_data, ml_multiplier, ml_info_str)
                return

            # =================================================================
            # SOURCE 2: ML ensemble independent signal generation
            # =================================================================
            # Only if no pending order already exists for this symbol
            if ml_data and symbol not in self.strategy_engine.pending_orders:
                ml_signal = self._generate_ml_signal(symbol, df, tick, ml_data, asset_class, account_info)
                if ml_signal is not None:
                    self._place_signal(symbol, ml_signal, tick, account_info, ml_data, 1.0, "ML_INDEPENDENT")

        except Exception as e:
            logger.error(f"[{symbol}] Error in multi_strategy_analyze: {e}", exc_info=True)

    def _compute_ml_features(self, symbol: str, df, tick) -> dict:
        """
        Compute all ML features for a symbol. Used by both confluence and
        independent signal generation.

        Returns dict with regime, mean reversion, and XGBoost data.
        """
        logger = logging.getLogger(__name__)
        result = {}

        try:
            close = df['close'].values
            high = df['high'].values
            low = df['low'].values

            if len(close) < 100:
                return result

            # --- Statistical Regime Detection ---
            if hasattr(self, 'ensemble') and self.ensemble is not None:
                mr_model = self.ensemble.models.get('mean_reversion')
                regime_model = self.ensemble.models.get('regime')

                if mr_model is not None:
                    mr_model.fit(close[-200:] if len(close) >= 200 else close)
                    mr_pred = mr_model.predict(close)
                    result['mr_direction'] = mr_pred.direction
                    result['mr_confidence'] = mr_pred.confidence
                    result['mr_zscore'] = mr_pred.metadata.get('zscore', 0)
                    result['mr_halflife'] = mr_pred.metadata.get('halflife', 0)
                    result['mr_mean'] = mr_pred.metadata.get('mean', close[-1])
                    result['mr_std'] = mr_pred.metadata.get('std', 0)

                if regime_model is not None:
                    regime_pred = regime_model.predict(close)
                    result['stat_regime'] = regime_pred.metadata.get('regime', 'unknown')
                    result['stat_regime_confidence'] = regime_pred.confidence
                    result['regime_direction'] = regime_pred.direction
                    result['hurst'] = regime_pred.metadata.get('hurst', 0.5)
                    result['volatility_ratio'] = regime_pred.metadata.get('volatility_ratio', 1.0)
                    result['trend_strength'] = regime_pred.metadata.get('trend_strength', 0)

            # --- XGBoost features ---
            if hasattr(self, 'xgboost_filter') and self.xgboost_filter is not None:
                try:
                    import pytz
                    from datetime import datetime as dt

                    delta = np.diff(close)
                    gain = np.where(delta > 0, delta, 0)
                    loss = np.where(delta < 0, -delta, 0)
                    avg_gain = np.mean(gain[-14:])
                    avg_loss = np.mean(loss[-14:])
                    rs = avg_gain / (avg_loss + 1e-10)
                    rsi = 100 - (100 / (1 + rs))

                    lookback = min(50, len(close))
                    mean_price = np.mean(close[-lookback:])
                    std_price = np.std(close[-lookback:])
                    zscore = (close[-1] - mean_price) / (std_price + 1e-10)

                    tr = np.maximum(
                        high[-14:] - low[-14:],
                        np.maximum(
                            np.abs(high[-14:] - np.roll(close, 1)[-14:]),
                            np.abs(low[-14:] - np.roll(close, 1)[-14:])
                        )
                    )
                    atr = np.mean(tr)
                    atr_pct = atr / close[-1]

                    spread_pct = (tick['ask'] - tick['bid']) / close[-1] if tick else 0

                    ema20 = np.mean(close[-20:])
                    ema50 = np.mean(close[-50:]) if len(close) >= 50 else np.mean(close)
                    ema20_dist = (close[-1] - ema20) / ema20 * 100
                    ema50_dist = (close[-1] - ema50) / ema50 * 100
                    mom5 = (close[-1] / close[-6] - 1) * 100 if len(close) > 5 else 0

                    now_utc = dt.now(pytz.UTC)
                    hour_est = (now_utc.hour - 5) % 24

                    xgb_features = {
                        'rsi': rsi, 'zscore': zscore, 'spread_pct': spread_pct,
                        'atr_pct': atr_pct, 'hour_est': hour_est,
                        'ema20_distance_pct': ema20_dist,
                        'ema50_distance_pct': ema50_dist, 'momentum_5': mom5,
                    }

                    should_trade, prob, reason = self.xgboost_filter.should_trade(xgb_features)
                    result['xgb_prob'] = prob
                    result['xgb_pass'] = should_trade
                    result['xgb_reason'] = reason
                    result['rsi'] = rsi
                    result['atr'] = atr
                    result['atr_pct'] = atr_pct
                    result['ema20_dist'] = ema20_dist
                    result['ema50_dist'] = ema50_dist
                    result['mom5'] = mom5

                except Exception as e:
                    logger.debug(f"[{symbol}] XGBoost feature error: {e}")

        except Exception as e:
            logger.debug(f"[{symbol}] ML feature computation error: {e}")

        return result

    def _ml_size_adjustment(self, signal, ml_data: dict) -> tuple:
        """
        Calculate lot size multiplier based on ML confluence with strategy signal.

        Returns:
            (multiplier: float, info_string: str)
            - Full agreement: 1.5x
            - Partial/neutral: 1.0x
            - Disagreement: 0.5x
        """
        if not ml_data:
            return 1.0, "no_ml"

        signal_dir = 1.0 if signal.direction == 'BUY' else -1.0
        score = 0  # -3 to +3

        # 1. Regime agreement (+1 / -1)
        regime = ml_data.get('stat_regime', '')
        if ('trending_up' in regime and signal_dir > 0) or \
           ('trending_down' in regime and signal_dir < 0):
            score += 1
        elif ('trending_up' in regime and signal_dir < 0) or \
             ('trending_down' in regime and signal_dir > 0):
            score -= 1

        # 2. Mean reversion agreement (+1 / -1)
        mr_dir = ml_data.get('mr_direction', 0)
        mr_conf = ml_data.get('mr_confidence', 0)
        if mr_conf > 0.3:
            if (mr_dir > 0 and signal_dir > 0) or (mr_dir < 0 and signal_dir < 0):
                score += 1
            elif mr_dir != 0:
                score -= 1

        # 3. XGBoost win probability (+1 / -1)
        xgb_prob = ml_data.get('xgb_prob', 0.5)
        if xgb_prob >= 0.65:
            score += 1
        elif xgb_prob < 0.40:
            score -= 1

        # Map score to multiplier
        if score >= 2:
            return 1.5, f"ML_AGREE({score})"
        elif score <= -2:
            return 0.5, f"ML_DISAGREE({score})"
        else:
            return 1.0, f"ML_NEUTRAL({score})"

    def _generate_ml_signal(self, symbol: str, df, tick, ml_data: dict,
                            asset_class: str, account_info: dict):
        """
        Generate an independent signal from ML ensemble when strategy engine
        produces no signal.

        Conditions for ML signal:
        - Mean reversion z-score >= 2.0 (strong deviation from mean)
        - XGBoost win probability >= 0.55
        - Regime is not 'choppy'

        OR:
        - Strong trending regime (Hurst > 0.6, trend_strength > 0.6)
        - Regime direction agrees with trend
        - XGBoost win probability >= 0.50
        """
        logger = logging.getLogger(__name__)
        from signals.strategies.base_strategy import LimitOrderSignal

        close = df['close'].values
        high = df['high'].values
        low = df['low'].values
        current_price = close[-1]

        mr_zscore = ml_data.get('mr_zscore', 0)
        mr_dir = ml_data.get('mr_direction', 0)
        mr_conf = ml_data.get('mr_confidence', 0)
        xgb_prob = ml_data.get('xgb_prob', 0.5)
        regime = ml_data.get('stat_regime', 'unknown')
        hurst = ml_data.get('hurst', 0.5)
        trend_str = ml_data.get('trend_strength', 0)
        regime_dir = ml_data.get('regime_direction', 0)
        atr = ml_data.get('atr', current_price * 0.01)

        direction = None
        strategy_name = None
        confidence = 0.0

        # --- PATH A: Mean Reversion Signal ---
        # Strong z-score deviation + XGBoost confirms
        if abs(mr_zscore) >= 2.0 and mr_conf >= 0.4 and regime != 'choppy':
            if xgb_prob >= 0.55:
                direction = 'BUY' if mr_dir > 0 else 'SELL'  # MR direction is opposite of deviation
                strategy_name = 'ml_mean_reversion'
                confidence = min(1.0, mr_conf * 0.7 + xgb_prob * 0.3)
                logger.info(
                    f"[{symbol}] ML SIGNAL (MR): zscore={mr_zscore:.2f}, "
                    f"dir={direction}, XGB={xgb_prob:.1%}, regime={regime}"
                )

        # --- PATH B: Trend Following Signal ---
        # Strong Hurst + strong trend + regime direction
        if direction is None and hurst > 0.60 and abs(trend_str) > 0.6:
            if xgb_prob >= 0.50 and regime not in ('choppy', 'mean_reverting'):
                if regime_dir > 0.3:
                    direction = 'BUY'
                elif regime_dir < -0.3:
                    direction = 'SELL'

                if direction is not None:
                    strategy_name = 'ml_trend_follow'
                    confidence = min(1.0, abs(trend_str) * 0.5 + xgb_prob * 0.3 + hurst * 0.2)
                    logger.info(
                        f"[{symbol}] ML SIGNAL (Trend): hurst={hurst:.2f}, "
                        f"trend={trend_str:.2f}, dir={direction}, XGB={xgb_prob:.1%}"
                    )

        if direction is None:
            return None

        # --- Build limit order signal ---
        # Enforce minimum SL distance per asset class
        from config.symbols import SYMBOL_METADATA
        metadata = SYMBOL_METADATA.get(symbol, {})
        pip_mult = metadata.get('pip_multiplier', 1)
        # Minimum SL distances (in price terms)
        min_sl_map = {
            'forex_major': 0.0010, 'forex_cross': 0.0015,
            'crypto': 0, 'stock': 0.50, 'index': 5.0,
            'commodity': 5.0, 'metal': 5.0,
        }
        min_sl_dist = min_sl_map.get(asset_class, 0)

        # Use at least 2x ATR for SL, but enforce minimum
        sl_distance = max(atr * 2.0, min_sl_dist)
        tp_distance = sl_distance * 2.0  # 2:1 R:R

        # Entry: slightly better than current price (limit order)
        atr_entry_offset = max(atr * 0.3, min_sl_dist * 0.15)

        if direction == 'BUY':
            entry_price = tick['bid'] - atr_entry_offset  # Below current bid
            sl = entry_price - sl_distance
            tp = entry_price + tp_distance
        else:
            entry_price = tick['ask'] + atr_entry_offset  # Above current ask
            sl = entry_price + sl_distance
            tp = entry_price - tp_distance

        # Validate entry makes sense
        if direction == 'BUY' and entry_price <= 0:
            return None
        if direction == 'SELL' and tp <= 0:
            return None

        # Expiry
        expiry_map = {
            'forex_major': 90, 'forex_cross': 90, 'crypto': 240,
            'stock': 60, 'index': 90, 'commodity': 120, 'metal': 90,
        }
        expiry = expiry_map.get(asset_class, 120)

        try:
            ml_signal = LimitOrderSignal(
                symbol=symbol,
                direction=direction,
                entry_price=round(entry_price, 5),
                stop_loss=round(sl, 5),
                take_profit=round(tp, 5),
                lot_size=0.0,  # Will be calculated by _place_signal
                expiry_minutes=expiry,
                strategy=strategy_name,
                regime=regime,
                confidence=confidence,
                reason=f"ML ensemble: {strategy_name} | zscore={mr_zscore:.1f} hurst={hurst:.2f} XGB={xgb_prob:.0%}"
            )
        except Exception as e:
            logger.debug(f"[{symbol}] ML signal creation failed: {e}")
            return None

        # Calculate lot size via strategy engine
        ml_signal.lot_size = self.strategy_engine._calculate_lot_size(ml_signal, asset_class)
        if ml_signal.lot_size <= 0:
            logger.debug(f"[{symbol}] ML signal rejected: lot_size=0")
            return None

        return ml_signal

    def _place_signal(self, symbol: str, signal, tick, account_info, ml_data: dict,
                      ml_multiplier: float, ml_info_str: str):
        """
        Validate and place a limit order for any signal source (strategy or ML).

        Applies ML size multiplier to lot size before placement.
        """
        logger = logging.getLogger(__name__)

        # Get symbol info for lot validation
        symbol_info = self.connector.get_symbol_info(symbol)
        if not symbol_info:
            return

        # Apply ML multiplier to lot size, clamp to broker limits
        adjusted_lots = signal.lot_size * ml_multiplier
        vol_step = symbol_info.get('volume_step', 0.01)
        vol_min = symbol_info.get('volume_min', 0.01)
        vol_max = symbol_info.get('volume_max', 100.0)
        lots = min(adjusted_lots, vol_max)
        lots = round(lots / vol_step) * vol_step
        if lots < vol_min:
            logger.debug(f"[{symbol}] Position size too small: {lots} < {vol_min}")
            return

        # Validate trade with risk manager
        direction = 'buy' if signal.direction == 'BUY' else 'sell'
        valid, violation, msg = self.risk_manager.validate_trade(
            symbol=symbol,
            lot_size=lots,
            direction=direction,
            entry_price=signal.entry_price,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit
        )

        if not valid:
            self.log_signal(
                symbol=symbol, direction=direction,
                entry_price=signal.entry_price, strategy=signal.strategy,
                regime=signal.regime, adx=getattr(signal, 'adx', 0),
                outcome='rejected_risk', rejection_reason=msg
            )
            logger.warning(f"[{symbol}] Trade rejected: {msg}")
            return

        # Build ML info string for logging
        ml_detail = ""
        if ml_data:
            xgb_str = f"{ml_data['xgb_prob']:.0%}" if isinstance(ml_data.get('xgb_prob'), float) else ml_data.get('xgb_prob', 'N/A')
            ml_detail = (
                f"\n  ML: {ml_info_str} x{ml_multiplier:.1f} | "
                f"Regime: {ml_data.get('stat_regime', 'N/A')} | "
                f"MR z={ml_data.get('mr_zscore', 0):.2f} | "
                f"XGB: {xgb_str}"
            )

        logger.info(
            f"[{symbol}] {signal.strategy.upper()} LIMIT: {signal.direction} @ {signal.entry_price:.5f}\n"
            f"  SL: {signal.stop_loss:.5f} | TP: {signal.take_profit:.5f}\n"
            f"  Lots: {lots:.2f} (base {signal.lot_size:.2f}) | Expiry: {signal.expiry_minutes}min\n"
            f"  Regime: {signal.regime} | Confidence: {signal.confidence:.2f}\n"
            f"  Reason: {signal.reason}{ml_detail}"
        )

        # Place limit order
        result = self.connector.place_limit_order(
            symbol=symbol,
            direction=direction,
            volume=lots,
            limit_price=signal.entry_price,
            sl=signal.stop_loss,
            tp=signal.take_profit,
            expiry_minutes=signal.expiry_minutes,
            comment=f"MULTI_{signal.strategy}"
        )

        if result.get('success'):
            self._trades_executed_today += 1
            order_ticket = result.get('ticket')

            self.log_signal(
                symbol=symbol, direction=direction,
                entry_price=signal.entry_price, strategy=signal.strategy,
                regime=signal.regime, adx=getattr(signal, 'adx', 0),
                outcome='placed', lot_size=lots,
                sl=signal.stop_loss, tp=signal.take_profit
            )

            self.strategy_engine.register_pending_order(symbol, {
                'ticket': order_ticket, 'direction': direction,
                'entry': signal.entry_price, 'sl': signal.stop_loss,
                'tp': signal.take_profit, 'lots': lots,
                'strategy': signal.strategy
            })

            logger.info(f"[{symbol}] Limit order placed: Ticket #{order_ticket}")

            if self.telegram:
                xgb_str = f"{ml_data['xgb_prob']:.0%}" if isinstance(ml_data.get('xgb_prob'), float) else 'N/A'
                self.telegram.send_alert(
                    f"MULTI {signal.direction} LIMIT {symbol}\n"
                    f"Strategy: {signal.strategy}\n"
                    f"Limit Price: {signal.entry_price:.5f}\n"
                    f"SL: {signal.stop_loss:.5f}\n"
                    f"TP: {signal.take_profit:.5f}\n"
                    f"Lots: {lots:.2f} ({ml_info_str} x{ml_multiplier:.1f})\n"
                    f"Regime: {signal.regime} | XGB: {xgb_str}\n"
                    f"Expiry: {signal.expiry_minutes}min",
                    level=AlertLevel.INFO
                )
        else:
            self.log_signal(
                symbol=symbol, direction=direction,
                entry_price=signal.entry_price, strategy=signal.strategy,
                regime=signal.regime, adx=getattr(signal, 'adx', 0),
                outcome='rejected_order',
                rejection_reason=result.get('message', 'order_failed')
            )
            logger.error(f"[{symbol}] Limit order failed: {result.get('message')}")

    def _check_pending_orders(self, symbol: str):
        """
        Check pending limit orders for fills and invalidation.

        This is called at the start of each analysis cycle.

        Checks:
        1. If order has been filled -> remove from tracking
        2. If setup invalidated -> cancel order
           - Price broke through SL level
           - Kill zone ended (expiry)
        """
        logger = logging.getLogger(__name__)

        pending_order = self.ict_state.get_pending_limit_order(symbol)
        if not pending_order:
            return

        # Check if order was filled
        is_filled, position_ticket = self.connector.is_order_filled(pending_order.order_ticket)

        if is_filled:
            logger.info(
                f"[{symbol}] Limit order FILLED: #{pending_order.order_ticket} -> "
                f"Position #{position_ticket}"
            )
            self.ict_state.remove_pending_limit_order(symbol, reason="filled")

            # Log trade open to session reporter
            self.log_trade_open(
                symbol=symbol,
                direction=pending_order.direction,
                entry_price=pending_order.limit_price,
                lot_size=0.01,  # Will be fetched from actual position later
                sl=pending_order.stop_loss,
                tp=pending_order.take_profit,
                strategy=f"ict_{pending_order.entry_type}",
                regime=pending_order.kill_zone,
                ticket=position_ticket
            )

            # Update signal outcome to filled
            if self.session_reporter:
                self.session_reporter.update_signal_outcome(symbol, 'filled')

            # Track the position with trailing stop and strategy info
            if position_ticket:
                self._track_position_open(
                    ticket=position_ticket,
                    symbol=symbol,
                    direction=pending_order.direction,
                    entry_price=pending_order.limit_price,
                    stop_loss=pending_order.stop_loss,
                    strategy=f"ict_{pending_order.entry_type}"
                )

            if self.telegram:
                self.telegram.send_alert(
                    f"ICT LIMIT ORDER FILLED\n"
                    f"{pending_order.direction.upper()} {symbol}\n"
                    f"Entry: {pending_order.limit_price:.5f}\n"
                    f"Position: #{position_ticket}",
                    level=AlertLevel.SUCCESS
                )
            return

        # Check for invalidation
        current_price = self._get_current_price(symbol)
        if current_price is None:
            return

        should_cancel, reason = pending_order.should_invalidate(current_price)

        if should_cancel:
            logger.warning(
                f"[{symbol}] Limit order INVALIDATED: #{pending_order.order_ticket} - {reason}"
            )

            # Cancel the order with broker
            cancel_result = self.connector.cancel_order(pending_order.order_ticket)

            if cancel_result.get('success'):
                logger.info(f"[{symbol}] Limit order cancelled: #{pending_order.order_ticket}")
            else:
                logger.error(
                    f"[{symbol}] Failed to cancel order #{pending_order.order_ticket}: "
                    f"{cancel_result.get('message')}"
                )

            # Remove from tracking regardless
            self.ict_state.remove_pending_limit_order(symbol, reason=reason)

            # Update signal outcome to expired/cancelled
            if self.session_reporter:
                self.session_reporter.update_signal_outcome(symbol, 'expired')

            if self.telegram:
                self.telegram.send_alert(
                    f"ICT LIMIT ORDER CANCELLED\n"
                    f"{symbol} #{pending_order.order_ticket}\n"
                    f"Reason: {reason}",
                    level=AlertLevel.WARNING
                )

    def _get_current_price(self, symbol: str) -> Optional[float]:
        """Get current market price for a symbol."""
        try:
            symbol_info = self.connector.get_symbol_info(symbol)
            if symbol_info:
                return (symbol_info.get('bid', 0) + symbol_info.get('ask', 0)) / 2
        except Exception:
            pass
        return None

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
        if time(8, 0) <= current_time < time(10, 0):
            return self.scan_interval  # 15 seconds default

        # During NY kill zone (14:30-16:30 UTC): scan frequently
        if time(14, 30) <= current_time < time(16, 30):
            return self.scan_interval

        # During Asian session (00:00-05:00 UTC): moderate frequency
        if time(0, 0) <= current_time < time(5, 0):
            return 300  # 5 minutes

        # Between kill zones: moderate frequency (monitor positions)
        if time(10, 0) <= current_time < time(14, 30):
            return 120  # 2 minutes

        # After NY close (16:30+ UTC): long sleep
        if current_time >= time(16, 30):
            return 600  # 10 minutes

        # Default
        return 120

    def _manage_positions(self):
        """
        Override to manage trailing stops and time-based exits.
        """
        logger = logging.getLogger(__name__)

        # First cleanup closed positions (this logs trade closes)
        self._cleanup_closed_positions()

        # Skip if no connector (paper mode without MT5)
        if not self.connector:
            return

        try:
            # Get all open positions
            positions = self.connector.get_positions() or []

            for pos in positions:
                symbol = pos.get('symbol')
                ticket = pos.get('ticket')
                direction = pos.get('type')  # 'buy' or 'sell'
                entry_price = pos.get('price_open')
                current_sl = pos.get('sl')

                # Get current price
                tick = self.connector.get_tick(symbol)
                if tick is None:
                    continue

                current_price = tick['bid'] if direction == 'buy' else tick['ask']

                # Update trailing stop
                if TRAILING_STOP_ENABLED:
                    # For forex, compute fresh ATR for ATR-based trailing
                    atr_value = 0.0
                    if self.trailing_stop_manager.is_atr_based(symbol):
                        atr_value = self._calculate_atr_for_symbol(symbol)

                    new_stop = self.trailing_stop_manager.update(symbol, current_price, atr=atr_value)

                    if new_stop and new_stop != current_sl:
                        # Modify order with new stop loss
                        result = self.connector.modify_position(
                            ticket=ticket,
                            stop_loss=new_stop,
                            take_profit=pos.get('tp')
                        )

                        if result.get('success'):
                            logger.info(f"[{symbol}] Trailing stop updated: {current_sl:.5f} -> {new_stop:.5f}")
                        else:
                            logger.warning(f"[{symbol}] Failed to update trailing stop: {result.get('message')}")

                # Check time-based exits (for range trades only)
                self._check_time_based_exits_for_position(ticket, symbol)

        except Exception as e:
            logger.debug(f"Error in _manage_positions: {e}")

        # Call parent implementation
        super()._manage_positions()

    def _check_time_based_exits_for_position(self, ticket: int, symbol: str):
        """
        Check if a position should be closed due to time limits.

        Research: Range trades should exit after 72 hours max.
        ICT positions hold until TP/SL (no time limit).
        """
        logger = logging.getLogger(__name__)

        # Check if this position has a tracked open time
        if ticket not in self._position_open_times:
            return

        open_time = self._position_open_times[ticket]
        strategy = self._position_strategies.get(ticket, '')

        # Only apply time-based exit to range trades
        if 'range' not in strategy.lower():
            return

        # Check if position exceeded max hold time
        hours_open = (datetime.now() - open_time).total_seconds() / 3600

        if hours_open >= RANGE_MAX_HOLD_HOURS:
            logger.warning(f"[{symbol}] Closing range trade - exceeded {RANGE_MAX_HOLD_HOURS}h max hold time")

            try:
                result = self.connector.close_position(ticket)
                if result.get('success'):
                    logger.info(f"[{symbol}] Time-based exit executed for #{ticket}")

                    if self.telegram:
                        self.telegram.send_alert(
                            f"TIME EXIT: {symbol}\n"
                            f"Position #{ticket} closed after {hours_open:.1f}h\n"
                            f"Reason: Max hold time exceeded ({RANGE_MAX_HOLD_HOURS}h)",
                            level=AlertLevel.WARNING
                        )
                else:
                    logger.error(f"[{symbol}] Failed to close position: {result.get('message')}")
            except Exception as e:
                logger.error(f"[{symbol}] Error closing time-based exit: {e}")

    def _track_position_open(
        self,
        ticket: int,
        symbol: str = None,
        direction: str = None,
        entry_price: float = None,
        stop_loss: float = None,
        strategy: str = None,
        atr: float = 0.0
    ):
        """
        Track when a position was opened for time-based exits and trailing stops.

        Args:
            ticket: Position ticket number
            symbol: Trading symbol
            direction: 'buy' or 'sell'
            entry_price: Entry price
            stop_loss: Initial stop loss
            strategy: Strategy name for time-based exit rules
            atr: ATR value for forex ATR-based trailing (0 to auto-calculate)
        """
        self._position_open_times[ticket] = datetime.now()

        if strategy:
            self._position_strategies[ticket] = strategy

        # Register with trailing stop manager
        if symbol and direction and entry_price and stop_loss:
            # For forex, calculate ATR if not provided (for ATR-based trailing)
            position_atr = atr
            if position_atr == 0 and symbol:
                asset_class = get_asset_class(symbol)
                if asset_class == 'forex':
                    position_atr = self._calculate_atr_for_symbol(symbol)
                    if position_atr > 0:
                        logging.getLogger(__name__).debug(
                            f"[{symbol}] ATR for forex trailing: {position_atr:.5f}"
                        )

            self.trailing_stop_manager.register_position(
                symbol=symbol,
                direction=direction,
                entry_price=entry_price,
                initial_stop=stop_loss,
                atr=position_atr
            )

    def _cleanup_closed_positions(self):
        """Remove closed positions from tracking and log trade closes."""
        if not self.connector:
            return

        try:
            # Get current open positions
            open_positions = self.connector.get_positions() or []
            open_tickets = {pos.get('ticket') for pos in open_positions if pos.get('ticket')}

            # Find tickets that were tracked but are no longer open (closed)
            closed_tickets = [t for t in self._position_open_times.keys() if t not in open_tickets]

            for ticket in closed_tickets:
                # Try to get the closed position info from history
                self._log_closed_position(ticket)
                del self._position_open_times[ticket]

                # Also clean up strategy tracking and trailing stop
                if ticket in self._position_strategies:
                    del self._position_strategies[ticket]

                # Note: Trailing stop removal requires symbol, handled in _log_closed_position

        except Exception as e:
            logging.getLogger(__name__).debug(f"Error in _cleanup_closed_positions: {e}")

    def _log_closed_position(self, ticket: int):
        """Log a closed position to the session reporter."""
        try:
            # Try to get deal history for this position
            # MT5 stores closed positions as deals
            import MetaTrader5 as mt5

            # Get deals for this position
            history = mt5.history_deals_get(position=ticket)
            if history is None or len(history) == 0:
                return

            # Find the closing deal
            closing_deal = None
            opening_deal = None
            for deal in history:
                if deal.entry == mt5.DEAL_ENTRY_OUT:
                    closing_deal = deal
                elif deal.entry == mt5.DEAL_ENTRY_IN:
                    opening_deal = deal

            if closing_deal:
                # Determine exit reason based on comment
                exit_reason = 'manual'
                comment = closing_deal.comment.lower() if closing_deal.comment else ''
                if 'tp' in comment or 'take profit' in comment:
                    exit_reason = 'tp_hit'
                elif 'sl' in comment or 'stop loss' in comment:
                    exit_reason = 'sl_hit'
                elif 'expir' in comment:
                    exit_reason = 'expired'

                # Calculate PnL
                pnl = closing_deal.profit + closing_deal.swap + closing_deal.commission

                # Log the trade close
                self.log_trade_close(
                    symbol=closing_deal.symbol,
                    exit_price=closing_deal.price,
                    pnl=pnl,
                    exit_reason=exit_reason,
                    ticket=ticket
                )

                # Remove from trailing stop manager
                self.trailing_stop_manager.remove_position(closing_deal.symbol)

                logging.getLogger(__name__).debug(
                    f"Logged closed position #{ticket}: {closing_deal.symbol} "
                    f"PnL=${pnl:.2f} ({exit_reason})"
                )

        except Exception as e:
            logging.getLogger(__name__).debug(f"Could not log closed position {ticket}: {e}")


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
