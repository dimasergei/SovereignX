#!/usr/bin/env python3
"""
Sovereign V5 LIVE Trading Runner.

IDENTICAL to paper trading but executes REAL trades through MT5.

WARNING: This uses REAL MONEY. Ensure you understand the risks.

Usage:
    python scripts/start_live_trading.py

Press Ctrl+C to stop gracefully.
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Fix Windows console Unicode encoding
if sys.platform == 'win32':
    sys.stdin.reconfigure(encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

# Import the paper trading module and override the executor
from scripts.start_paper_trading import (
    PaperTradingRunner,
    MT5_AVAILABLE,
    MT5Connector,
    MT5Credentials,
    SYMBOLS,  # GFT symbols with .x suffix
    THE5ERS_SYMBOLS,  # THE5ERS symbols without .x suffix
)

# Standard library imports
import logging
import signal
import time
import json
from datetime import datetime, timedelta

# Import live executor
from core.live_executor import LiveExecutor, SOVEREIGN_MAGIC

# Account configs
from config import gft_account_1, gft_account_2, gft_account_3, the5ers_account


class LiveTradingRunner(PaperTradingRunner):
    """
    Live trading runner - inherits from PaperTradingRunner.

    Only difference: uses LiveExecutor instead of PaperExecutor.
    """

    def __init__(self):
        """Initialize live trading runner."""
        print("\n" + "=" * 60)
        print("  SOVEREIGN V5 - LIVE TRADING")
        print("  WARNING: REAL MONEY MODE")
        print("  Press Ctrl+C to stop")
        print("=" * 60 + "\n")

        # Confirmation prompt
        confirm = input("Type 'LIVE' to confirm you want to trade with real money: ")
        if confirm != "LIVE":
            print("Aborted. Use paper trading for testing.")
            sys.exit(0)

        # Call parent init but skip executor setup
        self._init_base_components()

    def _init_base_components(self):
        """Initialize base components without paper executors."""
        # Setup logging
        log_file = f"logs/live_trading_{datetime.now().strftime('%Y%m%d')}.log"
        os.makedirs("logs", exist_ok=True)

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger("LiveTrading")

        self.logger.info("=" * 60)
        self.logger.info("  SOVEREIGN V5 - LIVE TRADING MODE")
        self.logger.info("=" * 60)

        # Check MT5 availability
        if not MT5_AVAILABLE:
            self.logger.error("MT5 not available - cannot run live trading")
            sys.exit(1)

        # Each account has its own MT5 connector (separate MT5 installations)
        self.mt5_connectors = {}  # account_name -> MT5Connector
        self.executors = {}
        self.account_types = {}  # account_name -> account_type (GFT/THE5ERS)
        self.live_symbols = []  # Symbols to trade (based on enabled accounts)

        # Initialize live executors with their own MT5 connections
        self._init_live_executors()

        # Initialize all the same components as paper trading
        self._init_signal_generator()
        self._init_position_sizer()
        self._init_telegram()
        self._init_news_calendar()
        self._init_advanced_features()

        # Trading state
        self.running = False
        self.start_time = None
        self.total_signals = 0
        self.neutral_signals = 0
        self.filtered_signals = 0
        self.total_trades = 0
        self.prices = {}

    def _init_live_executors(self):
        """Initialize live executors for each account with separate MT5 connections."""
        # Build account list with enabled status
        all_accounts = [
            ("GFT_1", gft_account_1, "GFT", 10000),
            ("GFT_2", gft_account_2, "GFT", 10000),
            ("GFT_3", gft_account_3, "GFT", 10000),
            ("THE5ERS_1", the5ers_account, "THE5ERS", 5000),
        ]

        # Show account status
        print("\nAccount Status:")
        enabled_accounts = []
        for name, config_module, account_type, balance in all_accounts:
            is_enabled = getattr(config_module, "ENABLED", True)
            status = "[ENABLED]" if is_enabled else "[DISABLED]"
            print(f"  {status} {name}: ${balance:,} ({account_type})")
            if is_enabled:
                enabled_accounts.append((name, config_module, account_type))

        if not enabled_accounts:
            print("\nNo accounts are enabled. Enable accounts in config files.")
            sys.exit(0)

        print("\nSelect account for live trading:")
        for i, (name, _, _) in enumerate(enabled_accounts, 1):
            print(f"  {i}. {name}")
        if len(enabled_accounts) > 1:
            print(f"  {len(enabled_accounts) + 1}. ALL enabled accounts")

        choice = input(f"\nEnter choice (1-{len(enabled_accounts) + 1}): ").strip()

        accounts_to_run = []
        try:
            choice_num = int(choice)
            if choice_num == len(enabled_accounts) + 1 and len(enabled_accounts) > 1:
                confirm = input("Run ALL enabled accounts with separate MT5 instances? Type 'YES': ")
                if confirm != "YES":
                    print("Aborted.")
                    sys.exit(0)
                accounts_to_run = enabled_accounts
            elif 1 <= choice_num <= len(enabled_accounts):
                accounts_to_run = [enabled_accounts[choice_num - 1]]
            else:
                print("Invalid choice")
                sys.exit(1)
        except ValueError:
            print("Invalid choice")
            sys.exit(1)

        # Create separate MT5 connector and executor for each account
        has_gft = False
        has_the5ers = False

        for name, config_module, account_type in accounts_to_run:
            # Track account types for symbol selection
            self.account_types[name] = account_type
            if account_type == "GFT":
                has_gft = True
            elif account_type == "THE5ERS":
                has_the5ers = True

            # Each account connects to its own MT5 installation
            credentials = MT5Credentials(
                login=config_module.MT5_LOGIN,
                password=config_module.MT5_PASSWORD,
                server=config_module.MT5_SERVER,
                path=config_module.MT5_PATH
            )

            connector = MT5Connector(credentials)
            if not connector.connect():
                self.logger.error(f"Failed to connect MT5 for {name} (login={config_module.MT5_LOGIN})")
                sys.exit(1)

            self.mt5_connectors[name] = connector
            self.logger.info(f"[MT5] Connected {name}: login={config_module.MT5_LOGIN}, server={config_module.MT5_SERVER}")

            config_dict = {
                'INITIAL_BALANCE': getattr(config_module, 'INITIAL_BALANCE', 10000),
                'MAX_POSITIONS': getattr(config_module, 'MAX_POSITIONS', 3),
                'MAX_RISK_PER_TRADE': getattr(config_module, 'MAX_RISK_PER_TRADE', 1.5),
            }

            executor = LiveExecutor(
                mt5_connector=connector,  # Each executor gets its own connector
                account_name=name,
                account_type=account_type,
                config=config_dict
            )
            self.executors[name] = executor
            self.logger.info(f"  Account {name}: ${executor.balance:,.2f} ({account_type}) - LIVE")

        # Determine symbols based on active account types
        # THE5ERS uses symbols without .x suffix, GFT uses .x suffix
        if has_the5ers and not has_gft:
            self.live_symbols = THE5ERS_SYMBOLS
            self.logger.info(f"  Symbol format: THE5ERS (no .x suffix)")
        elif has_gft and not has_the5ers:
            self.live_symbols = SYMBOLS
            self.logger.info(f"  Symbol format: GFT (.x suffix)")
        else:
            # Mixed accounts - need to handle per-account (complex case)
            # For now, warn and use THE5ERS format since GFT is disabled
            self.live_symbols = THE5ERS_SYMBOLS
            self.logger.warning(f"  Mixed account types - using THE5ERS symbol format")

        self.logger.info(f"  Symbols: {', '.join(self.live_symbols)}")
        self.logger.info("=" * 60)

    def _init_signal_generator(self):
        """Initialize signal generator (same as paper)."""
        from signals.generator import SignalGenerator

        self.signal_generator = SignalGenerator(
            use_ml=True,
            use_enhanced_features=True
        )

    def _init_position_sizer(self):
        """Initialize position sizer (same as paper)."""
        from core.position_sizer import PositionSizer
        self.position_sizer = PositionSizer(
            base_risk_pct=1.0,
            max_risk_pct=2.0,
            min_risk_pct=0.3,
            max_positions=10,
            max_total_risk=10.0
        )

    def _init_telegram(self):
        """Initialize Telegram notifications."""
        try:
            from monitoring.telegram_bot import TelegramNotifier, TelegramConfig
            config = TelegramConfig(
                bot_token=the5ers_account.TELEGRAM_TOKEN,
                authorized_chat_ids=the5ers_account.TELEGRAM_CHAT_IDS
            )
            self.telegram = TelegramNotifier(config)
            self.telegram.send_alert("LIVE TRADING STARTED - Real money mode active")
        except Exception as e:
            self.logger.warning(f"Telegram init failed: {e}")
            self.telegram = None

    def _init_news_calendar(self):
        """Initialize news calendar."""
        from core.news_calendar import get_news_calendar
        self.news_calendar = get_news_calendar()

    def _init_advanced_features(self):
        """Initialize advanced features (same as paper)."""
        # Signal filters
        try:
            from signals.signal_filters import SignalFilterPipeline
            self.signal_filter = SignalFilterPipeline(
                enable_disagreement=True,
                enable_spread=False,
                enable_time=False,
                enable_volatility=False,
                enable_kelly=False
            )
        except ImportError:
            self.signal_filter = None

        # Correlation manager
        try:
            from core.risk.correlation_manager import CorrelationManager
            self.correlation_manager = CorrelationManager(
                lookback_periods=60,
                correlation_limit=0.85,
                max_concentration=0.75
            )
        except ImportError:
            self.correlation_manager = None

    def run(self):
        """
        Main live trading loop.

        Extends parent run() to add position monitoring:
        - Profit-based trailing stops
        - Partial take profits
        - Pyramiding
        - Scale-in on pullback
        - Floating loss guardian (GFT)
        - Fast re-entry
        """
        self.running = True
        self.start_time = datetime.now()

        self.logger.info("[START] Live trading started")
        self.logger.info(f"[CONFIG] Position monitoring ENABLED for all advanced features")

        if self.telegram:
            accounts_info = ", ".join([f"{name}: ${ex.balance:,.0f}" for name, ex in self.executors.items()])
            self.telegram.send_alert(f"LIVE TRADING ACTIVE\n{accounts_info}")

        last_position_update = datetime.now()
        POSITION_UPDATE_INTERVAL = 5  # Check positions every 5 seconds

        try:
            while self.running:
                try:
                    # ================================================================
                    # CRITICAL: Position monitoring (trailing, partials, pyramids, etc)
                    # ================================================================
                    now = datetime.now()
                    if (now - last_position_update).total_seconds() >= POSITION_UPDATE_INTERVAL:
                        for name, executor in self.executors.items():
                            try:
                                closed = executor.update_positions()
                                if closed:
                                    for pos in closed:
                                        self.logger.info(
                                            f"[POSITION_MGR] {name}: Closed {pos.symbol} "
                                            f"P&L=${pos.unrealized_pnl:.2f}"
                                        )
                                        if self.telegram:
                                            self.telegram.send_alert(
                                                f"POSITION CLOSED ({name})\n"
                                                f"{pos.symbol}: ${pos.unrealized_pnl:+,.2f}"
                                            )
                            except Exception as e:
                                self.logger.error(f"[POSITION_MGR] {name} update error: {e}")

                        last_position_update = now

                    # ================================================================
                    # Use parent's signal generation and trade execution
                    # ================================================================
                    # Call parent run logic for one cycle
                    self._run_one_cycle()

                    # Sleep between cycles
                    time.sleep(15)  # Same as paper trading

                except Exception as e:
                    self.logger.error(f"Live trading cycle error: {e}", exc_info=True)
                    time.sleep(5)

        except KeyboardInterrupt:
            self.logger.info("[SHUTDOWN] Keyboard interrupt received")

        self.stop()

    def _run_one_cycle(self):
        """Run one trading cycle (signal generation + execution)."""
        # Fetch prices from first MT5 connector
        if not self.mt5_connectors:
            return

        first_connector = list(self.mt5_connectors.values())[0]

        # Update prices for all symbols (using account-specific symbol format)
        for symbol in self.live_symbols:
            try:
                tick = first_connector.get_tick(symbol)
                if tick:
                    self.prices[symbol] = {
                        'bid': tick['bid'],
                        'ask': tick['ask'],
                        'time': tick['time']
                    }
            except Exception as e:
                self.logger.debug(f"Failed to get tick for {symbol}: {e}")

        # Generate signals and execute trades
        for symbol in self.live_symbols:
            if symbol not in self.prices:
                continue

            try:
                # Get price data for signal generation
                df = first_connector.get_rates(symbol, 'M15', 256)
                if df is None or len(df) < 100:
                    continue

                # Generate signal (correct method name and params)
                sig = self.signal_generator.generate_signal(df, symbol)
                if not sig or sig.action == 'neutral':
                    self.neutral_signals += 1
                    continue

                self.total_signals += 1

                # Check for re-entry opportunities
                for name, executor in self.executors.items():
                    re_entry = executor.check_re_entry(symbol, sig.action)
                    if re_entry:
                        self.logger.info(f"[RE-ENTRY] {name}: {symbol} {re_entry['direction']}")

                # Execute on each account
                for name, executor in self.executors.items():
                    # Check compliance first
                    is_compliant, emergency_closed, dd_stats = executor.check_compliance()
                    if not is_compliant:
                        continue

                    # Check if already has position in this symbol
                    positions = executor.get_open_positions()
                    if any(p.symbol == symbol for p in positions):
                        continue

                    # Calculate position size using correct method
                    price = self.prices[symbol]['ask'] if sig.action == 'long' else self.prices[symbol]['bid']
                    state = executor.get_account_state()

                    # Calculate stop distance percentage
                    stop_distance_pct = abs(price - sig.stop_loss) / price * 100 if sig.stop_loss else 1.0

                    size_result, rejection = self.position_sizer.calculate_with_compliance(
                        account_balance=state.balance,
                        account_equity=state.equity,
                        stop_distance_pct=stop_distance_pct,
                        signal_confidence=sig.confidence,
                        account_type=executor.account_type,
                        current_dd_pct=state.current_dd_pct,
                        symbol=symbol
                    )

                    if not size_result or size_result.get('size', 0) <= 0:
                        if rejection:
                            self.logger.debug(f"[SIZE] {name}: {symbol} rejected - {rejection}")
                        continue

                    # Execute trade
                    success, msg, position = executor.open_position(
                        symbol=symbol,
                        direction=sig.action,
                        size=size_result['size'],
                        entry_price=price,
                        stop_loss=sig.stop_loss,
                        take_profit=sig.take_profit,
                        signal_info={'confidence': sig.confidence},
                        comment=f"SV5_{sig.action[:1].upper()}"
                    )

                    if success:
                        self.total_trades += 1
                        self.logger.info(
                            f"[TRADE] {name}: {sig.action.upper()} {symbol} "
                            f"size={size_result['size']:.4f}"
                        )
                        if self.telegram:
                            self.telegram.send_alert(
                                f"TRADE OPENED ({name})\n"
                                f"{sig.action.upper()} {symbol}\n"
                                f"Size: {size_result['size']:.4f}\n"
                                f"Entry: {price:.5f}"
                            )

            except Exception as e:
                self.logger.debug(f"Signal generation error for {symbol}: {e}")

    def _generate_final_report(self):
        """Generate final report."""
        self.logger.info("\n")
        self.logger.info("=" * 60)
        self.logger.info("  FINAL LIVE TRADING REPORT")
        self.logger.info("=" * 60)

        runtime = datetime.now() - self.start_time if self.start_time else timedelta(0)
        self.logger.info(f"  Runtime:        {runtime}")
        self.logger.info(f"  Total Trades:   {self.total_trades}")

        total_equity = 0
        total_initial = 0
        total_pnl = 0

        for name, executor in self.executors.items():
            state = executor.get_account_state()
            total_equity += state.equity
            total_initial += state.initial_balance
            total_pnl += (state.equity - state.initial_balance)

            self.logger.info(f"\n  [{name}] ({executor.account_type})")
            self.logger.info(f"  Balance:   ${state.balance:,.2f}")
            self.logger.info(f"  Equity:    ${state.equity:,.2f}")
            self.logger.info(f"  P&L:       ${state.equity - state.initial_balance:+,.2f}")
            self.logger.info(f"  Max DD:    {state.max_dd_pct:.2f}%")

        self.logger.info("\n" + "=" * 60)
        self.logger.info(f"  TOTAL EQUITY: ${total_equity:,.2f}")
        self.logger.info(f"  TOTAL P&L:    ${total_pnl:+,.2f}")
        self.logger.info("=" * 60)

        # Save report
        report = {
            "date": datetime.now().isoformat(),
            "mode": "LIVE",
            "runtime_seconds": runtime.total_seconds(),
            "total_trades": self.total_trades,
            "accounts": {
                name: {
                    "balance": executor.get_account_state().balance,
                    "equity": executor.get_account_state().equity,
                    "pnl": executor.get_account_state().equity - executor.get_account_state().initial_balance,
                }
                for name, executor in self.executors.items()
            },
            "total_equity": total_equity,
            "total_pnl": total_pnl,
        }

        report_file = f"logs/live_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)
        self.logger.info(f"[REPORT] Saved: {report_file}")

    def stop(self):
        """Stop live trading."""
        self.running = False
        self._generate_final_report()

        if self.telegram:
            self.telegram.send_alert("LIVE TRADING STOPPED")

        # Disconnect all MT5 connectors
        for name, connector in self.mt5_connectors.items():
            self.logger.info(f"[MT5] Disconnecting {name}...")
            connector.disconnect()


def main():
    """Main entry point."""
    runner = None

    def signal_handler(signum, frame):
        print("\n[SHUTDOWN] Stopping live trading...")
        if runner:
            runner.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        runner = LiveTradingRunner()
        runner.run()
    except KeyboardInterrupt:
        print("\n[SHUTDOWN] Interrupted")
        if runner:
            runner.stop()
    except Exception as e:
        logging.error(f"Live trading error: {e}", exc_info=True)
        if runner:
            runner.stop()
        raise


if __name__ == "__main__":
    main()
