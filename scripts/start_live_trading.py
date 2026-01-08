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
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

# Import the paper trading module and override the executor
from scripts.start_paper_trading import (
    PaperTradingRunner,
    MT5_AVAILABLE,
    MT5Connector,
    MT5Credentials,
    SYMBOLS,
    logger,
    logging,
    signal,
    time,
    datetime,
    json,
    os,
)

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
        print("\nSelect account for live trading:")
        print("  1. GFT_1 ($10,000)")
        print("  2. GFT_2 ($10,000)")
        print("  3. GFT_3 ($10,000)")
        print("  4. THE5ERS_1 ($5,000)")
        print("  5. ALL (runs all 4 with separate MT5 instances)")

        choice = input("\nEnter choice (1-5): ").strip()

        accounts_to_run = []
        if choice == "1":
            accounts_to_run = [("GFT_1", gft_account_1, "GFT")]
        elif choice == "2":
            accounts_to_run = [("GFT_2", gft_account_2, "GFT")]
        elif choice == "3":
            accounts_to_run = [("GFT_3", gft_account_3, "GFT")]
        elif choice == "4":
            accounts_to_run = [("THE5ERS_1", the5ers_account, "THE5ERS")]
        elif choice == "5":
            confirm = input("Run ALL 4 accounts with separate MT5 instances? Type 'YES': ")
            if confirm != "YES":
                print("Aborted.")
                sys.exit(0)
            accounts_to_run = [
                ("GFT_1", gft_account_1, "GFT"),
                ("GFT_2", gft_account_2, "GFT"),
                ("GFT_3", gft_account_3, "GFT"),
                ("THE5ERS_1", the5ers_account, "THE5ERS"),
            ]
        else:
            print("Invalid choice")
            sys.exit(1)

        # Create separate MT5 connector and executor for each account
        for name, config_module, account_type in accounts_to_run:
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

        self.logger.info(f"  Symbols: {', '.join(SYMBOLS)}")
        self.logger.info("=" * 60)

    def _init_signal_generator(self):
        """Initialize signal generator (same as paper)."""
        from signals.generator import SignalGenerator
        from data.enhanced_feature_engineer import EnhancedFeatureEngineer

        self.feature_engineer = EnhancedFeatureEngineer()
        self.signal_generator = SignalGenerator(
            feature_engineer=self.feature_engineer,
            use_ml=True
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
            from core.telegram_notifier import TelegramNotifier
            self.telegram = TelegramNotifier(
                token=gft_account_1.TELEGRAM_TOKEN,
                chat_ids=gft_account_1.TELEGRAM_CHAT_IDS
            )
            self.telegram.send_message("LIVE TRADING STARTED - Real money mode active")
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
            from signals.signal_filters import SignalFilterPipeline, DisagreementSizer
            self.signal_filter = SignalFilterPipeline(
                min_strategies_agreeing=2,
                enable_spread_filter=False,
                enable_time_filter=False,
                enable_volatility_scaling=False,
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
            self.telegram.send_message("LIVE TRADING STOPPED")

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
