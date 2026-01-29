"""
Base Trading Bot - Core bot infrastructure.

All specific bots (GFT, The5ers) inherit from this base class.
"""

import logging
import signal
import sys
import time
import threading
import os
from abc import ABC, abstractmethod
from datetime import datetime, date
from pathlib import Path
from typing import Dict, List, Optional, Any
import json
import numpy as np

# Try to import MetaTrader5 (Windows only)
try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    mt5 = None
    MT5_AVAILABLE = False

import schedule

from core import (
    MT5Connector, MT5Credentials,
    RiskManager, FirmRules, AccountRiskState,
    FirmType
)
from core.lossless import MarketCalibrator
from core.execution import SmartExecutor
from data import MT5DataFetcher, FeatureEngineer
from signals import SignalGenerator, TradingSignal
from models import RegimeDetector, MeanReversionModel, EnsembleMetaLearner
from monitoring import TelegramNotifier, TelegramConfig, AlertLevel
from config.symbols import is_valid_symbol
from reports import SessionReporter

# XGBoost filter (optional)
try:
    from signals.xgboost_filter import get_xgboost_filter
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# Continuous learning imports (optional)
try:
    from core.experience_buffer import ExperienceBuffer
    from core.continuous_learner import ContinuousLearner
    from core.model_safeguards import ModelSafeguards
    CONTINUOUS_LEARNING_AVAILABLE = True
except ImportError:
    CONTINUOUS_LEARNING_AVAILABLE = False


logger = logging.getLogger(__name__)


class BaseTradingBot(ABC):
    """
    Base class for all trading bots.
    
    Provides:
    - Connection management
    - Risk management
    - Signal generation
    - Order execution
    - Monitoring
    - Graceful shutdown
    """
    
    def __init__(
        self,
        account_name: str,
        credentials: MT5Credentials,
        firm_rules: FirmRules,
        symbols: List[str],
        state_file: str,
        telegram_config: Optional[TelegramConfig] = None,
        scan_interval_seconds: int = 60,
        timeframe: str = "M5",
        continuous_learning: bool = False
    ):
        """
        Initialize trading bot.

        Args:
            account_name: Identifier for this account
            credentials: MT5 login credentials
            firm_rules: Prop firm rules
            symbols: List of symbols to trade
            state_file: Path to state persistence file
            telegram_config: Telegram notification config
            scan_interval_seconds: Seconds between market scans
            timeframe: Primary trading timeframe
            continuous_learning: Enable continuous ML learning from live trades
        """
        self.account_name = account_name
        self.credentials = credentials
        self.firm_rules = firm_rules
        self.symbols = symbols
        self.state_file = state_file
        self.telegram_config = telegram_config
        self.scan_interval = scan_interval_seconds
        self.timeframe = timeframe

        # State
        self.is_running = False
        self.is_paused = False

        # Paper mode flag (can be set by subclasses before calling super().__init__)
        if not hasattr(self, 'paper_mode'):
            self.paper_mode = False

        # Components (initialized in start())
        self.connector: Optional[MT5Connector] = None
        self.risk_manager: Optional[RiskManager] = None
        self.calibrator: Optional[MarketCalibrator] = None
        self.feature_engineer: Optional[FeatureEngineer] = None
        self.data_fetcher: Optional[MT5DataFetcher] = None
        self.signal_generator: Optional[SignalGenerator] = None
        self.executor: Optional[SmartExecutor] = None
        self.telegram: Optional[TelegramNotifier] = None

        # Models
        self.regime_detector: Optional[RegimeDetector] = None
        self.ensemble: Optional[EnsembleMetaLearner] = None

        # Session reporting (initialized after risk manager knows balance)
        self.session_reporter: Optional[SessionReporter] = None

        # Continuous learning components
        self.continuous_learning_enabled = continuous_learning or os.getenv('CONTINUOUS_LEARNING', '').lower() == 'true'
        self.experience_buffer = None
        self.continuous_learner = None
        self.model_safeguards = None

        # Initialize continuous learning if enabled and available
        if self.continuous_learning_enabled and CONTINUOUS_LEARNING_AVAILABLE:
            self._init_continuous_learning()
        elif self.continuous_learning_enabled:
            logger.warning("Continuous learning requested but modules not available")

        # Setup logging
        self._setup_logging()

        logger.info(f"Bot initialized: {account_name}")
    
    def start(self):
        """Start the trading bot."""
        logger.info(f"{'='*60}")
        logger.info(f"Starting {self.account_name}")
        logger.info(f"{'='*60}")

        try:
            # Initialize components
            self._init_connection()
            self._init_risk_manager()
            self._init_session_reporter()

            # Only init ML components if NOT using ICT or multi strategy
            # ICT and multi strategies are rule-based - no ML required
            strategy = 'ml'
            if hasattr(self, 'config'):
                if isinstance(self.config, dict):
                    strategy = self.config.get('STRATEGY', 'ml')
                else:
                    strategy = getattr(self.config, 'STRATEGY', 'ml')

            if strategy == 'ict':
                logger.info("ICT Strategy mode - skipping ML component initialization")
            else:
                # Initialize ML ensemble for all non-ICT strategies (including multi)
                self._init_ml_components()
                if strategy != 'multi':
                    self._init_signal_generator()
                else:
                    logger.info("Multi-Strategy mode with ML ensemble confluence enabled")

            self._init_telegram()

            # Start continuous learning if enabled
            self._start_continuous_learning()

            # Setup signal handlers
            self._setup_signal_handlers()

            # Setup scheduled tasks
            self._setup_schedule()

            # Send startup notification
            if self.telegram:
                cl_status = " [ML Learning: ON]" if self.continuous_learning_enabled else ""
                self.telegram.send_alert(
                    f"🚀 {self.account_name} started{cl_status}\n"
                    f"Symbols: {', '.join(self.symbols)}",
                    AlertLevel.SUCCESS
                )

            # Run main loop
            self._run_main_loop()
            
        except Exception as e:
            logger.critical(f"Fatal error: {e}", exc_info=True)
            if self.telegram:
                self.telegram.send_alert(
                    f"💀 {self.account_name} crashed: {e}",
                    AlertLevel.CRITICAL
                )
            raise
        finally:
            self._cleanup()
    
    def _init_connection(self):
        """Initialize MT5 connection."""
        logger.info("Initializing MT5 connection...")
        
        self.connector = MT5Connector(
            credentials=self.credentials,
            on_disconnect_callback=self._on_disconnect,
            on_reconnect_callback=self._on_reconnect
        )
        
        if not self.connector.connect():
            raise ConnectionError("Failed to connect to MT5")
        
        # Verify account
        account_info = self.connector.get_account_info()
        logger.info(
            f"Connected: Account #{account_info['login']}, "
            f"Balance: ${account_info['balance']:.2f}"
        )
        
        # Initialize data fetcher
        self.data_fetcher = MT5DataFetcher(self.connector)
        
        # Initialize executor
        self.executor = SmartExecutor(self.connector)
    
    def _init_risk_manager(self):
        """Initialize risk management."""
        logger.info("Initializing risk manager...")

        # Load existing state or create new
        state = RiskManager.load_state(self.state_file)

        if state is None:
            # In paper mode, use simulated values from config
            if self.paper_mode:
                initial_balance = self.firm_rules.initial_balance
                logger.info(f"PAPER MODE: Initializing with simulated balance ${initial_balance:.2f}")
                state = AccountRiskState(
                    initial_balance=initial_balance,
                    highest_balance=initial_balance,
                    current_balance=initial_balance,
                    current_equity=initial_balance,
                    daily_starting_balance=initial_balance,
                    daily_pnl=0.0,
                    daily_date=date.today().isoformat(),
                )
            else:
                # Live mode - get actual account info
                account_info = self.connector.get_account_info()
                state = AccountRiskState(
                    initial_balance=self.firm_rules.initial_balance,
                    highest_balance=account_info['balance'],
                    current_balance=account_info['balance'],
                    current_equity=account_info['equity'],
                    daily_starting_balance=account_info['balance'],
                    daily_pnl=0.0,
                    daily_date=date.today().isoformat(),
                )
        
        self.risk_manager = RiskManager(
            rules=self.firm_rules,
            state=state,
            state_file=self.state_file,
            on_violation_callback=self._on_risk_violation
        )
        
        logger.info(
            f"Risk manager initialized: DD={self.risk_manager.get_current_drawdown_pct():.2f}%"
        )
    
    def _init_ml_components(self):
        """Initialize ML models and calibrator."""
        logger.info("Initializing ML components...")

        # Calibrator
        self.calibrator = MarketCalibrator()

        # Feature engineer (will be configured after first calibration)
        self.feature_engineer = FeatureEngineer()

        # Regime detector (statistical - no trained weights needed)
        self.regime_detector = RegimeDetector()

        # Mean reversion model (statistical - fits online from price data)
        mr_model = MeanReversionModel()

        # Ensemble meta-learner
        self.ensemble = EnsembleMetaLearner(
            models={'mean_reversion': mr_model, 'regime': self.regime_detector},
            min_confidence=0.5,
            agreement_threshold=0.5
        )

        # XGBoost signal filter (pre-trained model on disk)
        self.xgboost_filter = None
        if XGBOOST_AVAILABLE:
            try:
                self.xgboost_filter = get_xgboost_filter()
                if self.xgboost_filter.is_ready:
                    logger.info(f"XGBoost filter loaded: threshold={self.xgboost_filter.threshold}")
                else:
                    logger.warning("XGBoost filter not ready (model file missing)")
                    self.xgboost_filter = None
            except Exception as e:
                logger.warning(f"Failed to initialize XGBoost filter: {e}")
                self.xgboost_filter = None

        logger.info(
            f"ML ensemble initialized: RegimeDetector + MeanReversion + "
            f"{'XGBoost' if self.xgboost_filter else 'no XGBoost'}"
        )
    
    def _init_signal_generator(self):
        """Initialize signal generator."""
        logger.info("Initializing signal generator...")

        self.signal_generator = SignalGenerator(
            min_confidence=0.40,
            use_ml=True,
            ml_mode='filter',
            ml_confidence_threshold=0.5
        )
    
    def _init_telegram(self):
        """Initialize Telegram notifications."""
        if self.telegram_config:
            self.telegram = TelegramNotifier(self.telegram_config)
            logger.info("Telegram notifications enabled")

    def _init_session_reporter(self):
        """Initialize session reporting."""
        # Get starting balance from risk manager
        starting_balance = self.firm_rules.initial_balance
        if self.risk_manager and self.risk_manager.state:
            starting_balance = self.risk_manager.state.current_balance

        # Get config for reproducibility
        config = {}
        if hasattr(self, 'config') and isinstance(self.config, dict):
            # Filter out sensitive info like passwords
            config = {k: v for k, v in self.config.items()
                      if 'PASSWORD' not in k.upper() and 'TOKEN' not in k.upper()}

        self.session_reporter = SessionReporter(
            account_name=self.account_name,
            starting_balance=starting_balance,
            reports_dir="reports",
            config=config
        )
        logger.info(f"Session reporter initialized for {self.account_name}")

    def _init_continuous_learning(self):
        """Initialize continuous learning components."""
        if not CONTINUOUS_LEARNING_AVAILABLE:
            logger.warning("Continuous learning modules not available")
            return

        logger.info("Initializing continuous learning...")

        try:
            # Initialize experience buffer
            self.experience_buffer = ExperienceBuffer(
                max_size=10000,
                save_path="storage/experiences"
            )

            # Initialize model safeguards
            self.model_safeguards = ModelSafeguards(
                models_path="storage/models",
                backup_path="storage/models/backups",
                max_backups=3,
                win_rate_drop_threshold=0.10,
                anomaly_std_threshold=5.0
            )

            # Initialize continuous learner
            self.continuous_learner = ContinuousLearner(
                experience_buffer=self.experience_buffer,
                models_path="storage/models",
                min_experiences_for_update=100,
                update_interval_hours=4.0,
                enabled=True
            )

            # Link safeguards to learner
            self.continuous_learner.set_safeguards(self.model_safeguards)

            # Register alert callback for Telegram
            if self.telegram:
                self.model_safeguards.register_alert_callback(
                    lambda alert: self.telegram.send_alert(
                        f"⚠️ ML Alert: {alert['message']}\nModel: {alert['model']}",
                        AlertLevel.WARNING
                    )
                )

            logger.info(f"Continuous learning initialized (buffer: {len(self.experience_buffer)} experiences)")

        except Exception as e:
            logger.error(f"Failed to initialize continuous learning: {e}")
            self.continuous_learning_enabled = False

    def _start_continuous_learning(self):
        """Start continuous learning background thread."""
        if self.continuous_learner and self.continuous_learning_enabled:
            self.continuous_learner.start()
            logger.info("Continuous learning started")

    def record_trade_outcome(
        self,
        symbol: str,
        entry_state: np.ndarray,
        action: int,
        exit_state: np.ndarray,
        pnl: float,
        metadata: Optional[Dict] = None
    ):
        """
        Record a completed trade for continuous learning.

        Call this method when a trade closes to feed the ML models.

        Args:
            symbol: Trading symbol
            entry_state: Market features at trade entry
            action: Trade action (0=HOLD, 1=BUY, 2=SELL)
            exit_state: Market features at trade exit
            pnl: Realized profit/loss
            metadata: Additional info (confidence, regime, etc.)
        """
        if not self.continuous_learning_enabled or not self.continuous_learner:
            return

        try:
            self.continuous_learner.record_trade_outcome(
                state=entry_state,
                action=action,
                reward=pnl,
                next_state=exit_state,
                symbol=symbol,
                metadata=metadata
            )

            # Also record to safeguards for performance tracking
            if self.model_safeguards:
                self.model_safeguards.record_trade(pnl)

        except Exception as e:
            logger.error(f"Failed to record trade outcome: {e}")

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
        Log a trade open to the session reporter.

        Call this when a trade is opened/filled.
        """
        if self.session_reporter:
            self.session_reporter.log_trade_open(
                symbol=symbol,
                direction=direction,
                entry_price=entry_price,
                lot_size=lot_size,
                sl=sl,
                tp=tp,
                strategy=strategy,
                regime=regime,
                adx=adx,
                ticket=ticket
            )

    def log_trade_close(
        self,
        symbol: str,
        exit_price: float,
        pnl: float,
        exit_reason: str,
        ticket: Optional[int] = None
    ):
        """
        Log a trade close to the session reporter.

        Call this when a trade is closed (TP, SL, manual, expired).

        Args:
            symbol: Trading symbol
            exit_price: Exit price
            pnl: Realized PnL
            exit_reason: tp_hit, sl_hit, manual, expired
            ticket: Position ticket number
        """
        if self.session_reporter:
            self.session_reporter.log_trade_close(
                symbol=symbol,
                exit_price=exit_price,
                pnl=pnl,
                exit_reason=exit_reason,
                ticket=ticket
            )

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
        Log a generated signal to the session reporter.

        Call this when a signal is generated (placed or rejected).

        Args:
            symbol: Trading symbol
            direction: buy/sell
            entry_price: Intended entry price
            strategy: Strategy name
            regime: Market regime
            adx: ADX value
            outcome: placed, rejected_price, rejected_trend, etc.
            rejection_reason: If rejected, why
        """
        if self.session_reporter:
            self.session_reporter.log_signal(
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

    def _setup_signal_handlers(self):
        """Setup signal handlers for graceful shutdown."""
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        logger.info(f"Received signal {signum}, shutting down...")
        self.is_running = False
    
    def _setup_schedule(self):
        """Setup scheduled tasks."""
        # Check for inactivity (GFT specific)
        schedule.every().day.at("08:00").do(self._check_inactivity)
        
        # Daily risk reset (The5ers specific)
        schedule.every().day.at("00:00").do(self._daily_reset)
    
    def _run_main_loop(self):
        """Main trading loop."""
        self.is_running = True

        logger.info("Entering main loop...")

        last_floating_check = time.time()
        last_heartbeat = time.time()
        FLOATING_CHECK_INTERVAL = 1.0  # Check every second for GFT
        HEARTBEAT_INTERVAL = 300  # 5 minutes

        while self.is_running:
            try:
                # Run scheduled tasks
                schedule.run_pending()

                # Heartbeat logging every 5 minutes
                if time.time() - last_heartbeat >= HEARTBEAT_INTERVAL:
                    positions = self.connector.get_positions() if self.connector else []
                    dd_pct = self.risk_manager.get_current_drawdown_pct() if self.risk_manager else 0.0
                    logger.info(f"Heartbeat: Bot alive, {len(positions)} positions, DD={dd_pct:.2f}%")
                    last_heartbeat = time.time()

                # Floating PnL check disabled - aggressive test mode
                last_floating_check = time.time()

                # Skip if paused
                if self.is_paused:
                    time.sleep(1)
                    continue

                # Update account state
                if not self._update_account_state():
                    time.sleep(30)
                    continue

                # Account lock check disabled - aggressive test mode

                # Scan symbols for signals
                logger.debug(f"Starting scan cycle for {len(self.symbols)} symbols")
                scan_start = time.time()

                for symbol in self.symbols:
                    if not self.is_running:
                        break
                    logger.debug(f"[{symbol}] Analyzing...")
                    try:
                        self._analyze_and_trade(symbol)
                    except Exception as e:
                        logger.error(f"[{symbol}] Analysis failed: {e}", exc_info=True)
                        # Continue to next symbol instead of crashing
                        continue

                scan_duration = time.time() - scan_start
                logger.debug(f"Scan cycle complete ({scan_duration:.1f}s). Next scan in {self.scan_interval}s")

                # Manage existing positions
                self._manage_positions()

                # Sleep between iterations
                time.sleep(self.scan_interval)

            except Exception as e:
                logger.error(f"Main loop error: {e}", exc_info=True)
                if self.telegram:
                    self.telegram.send_alert(
                        f"⚠️ Error: {e}",
                        AlertLevel.WARNING
                    )
                time.sleep(30)
    
    def _update_account_state(self) -> bool:
        """Update account state from MT5."""
        # Paper mode should be handled by subclass override
        if self.paper_mode or not self.connector:
            return True

        if not self.connector.ensure_connected():
            return False

        account_info = self.connector.get_account_info()
        if not account_info:
            return False

        risk_status = self.risk_manager.update_account_state(
            balance=account_info['balance'],
            equity=account_info['equity']
        )

        # Check for violations
        if risk_status.get('violations'):
            logger.warning(f"Risk violations: {risk_status['violations']}")

        return True
    
    def _analyze_and_trade(self, symbol: str):
        """Analyze symbol and execute trades if signal."""
        # Validate symbol is in trained set
        if not is_valid_symbol(symbol):
            logger.warning(f"Skipping {symbol} - not in trained symbol set")
            return

        try:
            # Get historical data
            df = self.data_fetcher.get_historical_bars(
                symbol, self.timeframe, 500
            )
            
            if df.empty or len(df) < 100:
                return
            
            # Generate signal
            signal = self.signal_generator.generate_signal(df, symbol)
            
            # Skip if neutral or low confidence
            if signal.action == "neutral" or signal.confidence < 0.5:
                return
            
            # Check if already have position in this symbol
            positions = self.connector.get_positions(symbol)
            if positions:
                logger.debug(f"Already have position in {symbol}")
                return
            
            # Calculate entry, SL, TP
            tick = mt5.symbol_info_tick(symbol)
            if tick is None:
                return
            
            if signal.action == "long":
                entry = tick.ask
                sl = signal.get_stop_loss(entry, is_long=True)
                tp = signal.get_take_profit(entry, is_long=True)
            else:
                entry = tick.bid
                sl = signal.get_stop_loss(entry, is_long=False)
                tp = signal.get_take_profit(entry, is_long=False)
            
            # Calculate position size
            symbol_info = self.connector.get_symbol_info(symbol)
            if not symbol_info:
                return
            
            lots, sizing_details = self.risk_manager.calculate_position_size(
                symbol=symbol,
                entry_price=entry,
                stop_loss_price=sl,
                account_equity=self.connector.get_account_info()['equity'],
                symbol_info=symbol_info
            )
            
            # Apply signal scalar
            lots = lots * signal.position_scalar
            
            # Round to volume step
            vol_step = symbol_info.get('volume_step', 0.01)
            lots = round(lots / vol_step) * vol_step
            
            # Check minimum
            vol_min = symbol_info.get('volume_min', 0.01)
            if lots < vol_min:
                logger.debug(f"Position size too small: {lots} < {vol_min}")
                return
            
            # Validate trade
            valid, violation, msg = self.risk_manager.validate_trade(
                symbol=symbol,
                lot_size=lots,
                direction=signal.action,
                entry_price=entry,
                stop_loss=sl,
                take_profit=tp
            )
            
            if not valid:
                logger.warning(f"Trade rejected: {msg}")
                return
            
            # Execute
            plan = self.executor.create_plan(
                symbol=symbol,
                direction="buy" if signal.action == "long" else "sell",
                size=lots,
                stop_loss=sl,
                take_profit=tp,
                comment=f"{self.account_name}|{signal.regime}"
            )
            
            result = self.executor.execute(plan)
            
            if result.success:
                logger.info(
                    f"EXECUTED: {signal.action} {lots:.2f} {symbol} "
                    f"@ {result.avg_fill_price:.5f}"
                )
                
                if self.telegram:
                    self.telegram.send_trade(
                        symbol=symbol,
                        action="OPEN",
                        direction=signal.action.upper(),
                        price=result.avg_fill_price,
                        size=lots,
                        risk_amount=sizing_details.get('risk_amount'),
                        risk_pct=sizing_details.get('dd_scaled_risk_pct')
                    )
            else:
                logger.error(f"Execution failed: {result.error}")
                
        except Exception as e:
            logger.error(f"Error analyzing {symbol}: {e}", exc_info=True)
    
    def _manage_positions(self):
        """Manage existing positions (trailing stops, etc)."""
        # Skip in paper mode - no real positions to manage
        if self.paper_mode or not self.connector:
            return

        positions = self.connector.get_positions()

        for pos in positions:
            try:
                self._manage_single_position(pos)
            except Exception as e:
                logger.error(f"Error managing position {pos['ticket']}: {e}")
    
    def _manage_single_position(self, position: Dict):
        """Manage a single position."""
        # Implement trailing stop logic
        symbol = position['symbol']
        ticket = position['ticket']
        is_long = position['type'] == 'buy'
        entry_price = position['price_open']
        current_sl = position['sl']
        current_profit = position['profit']
        
        # Get current price
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return
        
        current_price = tick.bid if is_long else tick.ask
        
        # Get ATR for trailing
        df = self.data_fetcher.get_historical_bars(symbol, self.timeframe, 50)
        if df.empty:
            return
        
        atr = df['high'].values[-14:].max() - df['low'].values[-14:].min()
        atr = atr / 14  # Rough ATR estimate
        
        # Trail stop to breakeven at 1 ATR profit
        if is_long:
            profit_distance = current_price - entry_price
            if profit_distance > atr and current_sl < entry_price:
                # Move SL to breakeven
                new_sl = entry_price + (atr * 0.1)  # Slight buffer
                self.executor.modify_position_sl(ticket, new_sl)
                logger.info(f"Trailing SL to breakeven for {symbol}")
        else:
            profit_distance = entry_price - current_price
            if profit_distance > atr and current_sl > entry_price:
                new_sl = entry_price - (atr * 0.1)
                self.executor.modify_position_sl(ticket, new_sl)
                logger.info(f"Trailing SL to breakeven for {symbol}")
    
    def _check_inactivity(self):
        """Check for inactivity and ping if needed."""
        if self.risk_manager.check_inactivity():
            logger.warning("Inactivity warning - consider placing a small trade")
            if self.telegram:
                self.telegram.send_alert(
                    f"⚠️ Inactivity warning: {self.risk_manager.state.days_since_last_trade} days",
                    AlertLevel.WARNING
                )
    
    def _daily_reset(self):
        """Daily reset tasks."""
        logger.info("Daily reset...")

        # Reset session reporter (generates report for previous session)
        if self.session_reporter:
            try:
                # Get new starting balance from account state
                new_balance = self.firm_rules.initial_balance
                if self.risk_manager and self.risk_manager.state:
                    new_balance = self.risk_manager.state.current_balance

                self.session_reporter.reset_session(new_starting_balance=new_balance)
            except Exception as e:
                logger.error(f"Failed to reset session reporter: {e}")

        # Risk manager handles daily tracking reset automatically
    
    def _on_disconnect(self, attempt: int, total: int):
        """Handle disconnect callback."""
        logger.warning(f"Disconnected (attempt {attempt}, total {total})")
        if self.telegram:
            self.telegram.send_alert(
                f"⚠️ MT5 disconnected (attempt {attempt})",
                AlertLevel.WARNING
            )
    
    def _on_reconnect(self, attempt: int):
        """Handle reconnect callback."""
        logger.info(f"Reconnected on attempt {attempt}")
        if self.telegram:
            self.telegram.send_alert(
                f"✅ MT5 reconnected",
                AlertLevel.SUCCESS
            )
    
    def _on_risk_violation(self, violation_type, message: str):
        """Handle risk violation callback."""
        logger.critical(f"RISK VIOLATION: {violation_type} - {message}")
        
        if self.telegram:
            self.telegram.send_alert(
                f"🚨 RISK VIOLATION\n{violation_type}\n{message}",
                AlertLevel.CRITICAL
            )
        
        # Close all positions
        self.executor.close_all_positions()
    
    def _cleanup(self):
        """Cleanup on shutdown."""
        logger.info("Cleaning up...")

        # Generate session report before shutdown
        if self.session_reporter:
            try:
                report = self.session_reporter.generate_report()
                self.session_reporter.print_summary(report)
                report_path = self.session_reporter.save_report(report)
                logger.info(f"Session report saved to {report_path}")

                # Send summary via Telegram if configured
                if self.telegram:
                    summary = (
                        f"SESSION REPORT: {report.account}\n"
                        f"Balance: ${report.starting_balance:,.2f} -> ${report.ending_balance:,.2f}\n"
                        f"Net: ${report.net_pnl:+,.2f} ({report.net_pnl_pct:+.2f}%)\n"
                        f"Trades: {report.total_trades} | Win: {report.win_rate:.0f}%\n"
                        f"Signals: {report.total_signals} | Placed: {report.signals_placed}"
                    )
                    self.telegram.send_alert(summary, AlertLevel.INFO)
            except Exception as e:
                logger.error(f"Failed to generate session report: {e}")

        # Stop continuous learner
        if self.continuous_learner:
            self.continuous_learner.stop()

        if self.connector:
            self.connector.disconnect()

        if self.telegram:
            self.telegram.send_alert(
                f"🛑 {self.account_name} stopped",
                AlertLevel.WARNING
            )
    
    def _setup_logging(self):
        """Setup logging configuration."""
        log_dir = Path("storage/logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        
        log_file = log_dir / f"{self.account_name}_{date.today().isoformat()}.log"
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        )
        
        logging.getLogger().addHandler(file_handler)
    
    # Control methods for Telegram
    def pause(self):
        """Pause trading."""
        self.is_paused = True
        logger.info("Trading paused")
    
    def resume(self):
        """Resume trading."""
        self.is_paused = False
        logger.info("Trading resumed")
    
    def emergency_stop(self):
        """Emergency stop - close all and lock."""
        logger.critical("EMERGENCY STOP TRIGGERED")
        
        # Close all positions
        if self.executor:
            self.executor.close_all_positions()
        
        # Lock account
        if self.risk_manager:
            self.risk_manager.emergency_close_all("Manual emergency stop")
        
        self.is_running = False
    
    def get_status(self) -> Dict[str, Any]:
        """Get current status for Telegram."""
        account = self.connector.get_account_info() if self.connector else {}
        positions = self.connector.get_positions() if self.connector else []
        
        return {
            'balance': account.get('balance', 0),
            'equity': account.get('equity', 0),
            'profit': account.get('profit', 0),
            'drawdown_pct': self.risk_manager.get_current_drawdown_pct() if self.risk_manager else 0,
            'open_positions': len(positions),
            'is_trading': self.is_running and not self.is_paused,
            'is_locked': self.risk_manager.state.is_locked if self.risk_manager else False,
        }
    
    def get_risk_status(self) -> Dict[str, Any]:
        """Get risk status for Telegram."""
        if self.risk_manager:
            return self.risk_manager.get_risk_status()
        return {}
    
    def get_performance(self) -> Dict[str, Any]:
        """Get performance stats."""
        if not self.risk_manager:
            return {}

        return {
            'total_trades': self.risk_manager.state.total_trades,
            'win_rate': self.risk_manager.get_win_rate(),
            'profit_factor': self.risk_manager.get_profit_factor(),
            'total_profit': self.risk_manager.state.total_realized_profit,
            'best_trade': 0,  # Would need trade history
            'worst_trade': 0,
        }

    def get_session_report(self, save: bool = False) -> Optional[str]:
        """
        Get current session report summary.

        This is called by Telegram /report command.

        Args:
            save: If True, also save the report to file

        Returns:
            Formatted report summary string
        """
        if not self.session_reporter:
            return "Session reporter not initialized"

        try:
            report = self.session_reporter.generate_report()

            if save:
                self.session_reporter.save_report(report)

            return self.session_reporter.print_summary(report)
        except Exception as e:
            logger.error(f"Failed to generate session report: {e}")
            return f"Error generating report: {e}"