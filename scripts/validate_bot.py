#!/usr/bin/env python3
"""
Bot Validation Script - Full integration test for trading bots.

Tests:
1. Module imports
2. Class instantiation
3. Component initialization
4. Signal generation flow
5. Paper trading flow
6. End-to-end cycle

Run: python scripts/validate_bot.py
"""

import sys
import logging
import traceback
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Dict, Any

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ValidationResult:
    """Stores validation test results."""
    def __init__(self):
        self.passed: List[str] = []
        self.failed: List[Tuple[str, str, str]] = []  # (test_name, error, traceback)
        self.warnings: List[Tuple[str, str]] = []

    def add_pass(self, test_name: str):
        self.passed.append(test_name)
        logger.info(f"✓ PASS: {test_name}")

    def add_fail(self, test_name: str, error: str, tb: str = ""):
        self.failed.append((test_name, error, tb))
        logger.error(f"✗ FAIL: {test_name} - {error}")

    def add_warning(self, test_name: str, message: str):
        self.warnings.append((test_name, message))
        logger.warning(f"⚠ WARN: {test_name} - {message}")

    def summary(self) -> str:
        total = len(self.passed) + len(self.failed)
        lines = [
            "",
            "=" * 60,
            f"VALIDATION SUMMARY: {len(self.passed)}/{total} passed",
            "=" * 60,
        ]

        if self.failed:
            lines.append("\nFAILED TESTS:")
            for name, error, tb in self.failed:
                lines.append(f"\n  {name}:")
                lines.append(f"    Error: {error}")
                if tb:
                    lines.append("    Traceback:")
                    for line in tb.split('\n')[-10:]:  # Last 10 lines
                        if line.strip():
                            lines.append(f"      {line}")

        if self.warnings:
            lines.append("\nWARNINGS:")
            for name, msg in self.warnings:
                lines.append(f"  {name}: {msg}")

        if not self.failed:
            lines.append("\n🎉 ALL TESTS PASSED!")
        else:
            lines.append(f"\n❌ {len(self.failed)} TESTS FAILED - FIX REQUIRED")

        return '\n'.join(lines)


def test_imports(results: ValidationResult):
    """Test all critical imports."""

    # Core imports
    imports = [
        ("core.MT5Connector", "from core import MT5Connector"),
        ("core.MT5Credentials", "from core import MT5Credentials"),
        ("core.RiskManager", "from core import RiskManager"),
        ("core.FirmRules", "from core import FirmRules"),
        ("core.AccountRiskState", "from core import AccountRiskState"),
        ("core.create_gft_rules", "from core import create_gft_rules"),
        ("core.create_the5ers_rules", "from core import create_the5ers_rules"),
        ("core.position_sizer.PositionSizer", "from core.position_sizer import PositionSizer"),
        ("core.experience_buffer.ExperienceBuffer", "from core.experience_buffer import ExperienceBuffer"),
        ("core.continuous_learner.ContinuousLearner", "from core.continuous_learner import ContinuousLearner"),
        ("core.model_safeguards.ModelSafeguards", "from core.model_safeguards import ModelSafeguards"),
        ("data.MT5DataFetcher", "from data import MT5DataFetcher"),
        ("data.FeatureEngineer", "from data import FeatureEngineer"),
        ("data.paper_fetcher.PaperDataFetcher", "from data.paper_fetcher import PaperDataFetcher"),
        ("signals.SignalGenerator", "from signals import SignalGenerator"),
        ("signals.TradingSignal", "from signals import TradingSignal"),
        ("signals.trend_filter.TrendFilter", "from signals.trend_filter import TrendFilter"),
        ("models.RegimeDetector", "from models import RegimeDetector"),
        ("models.EnsembleMetaLearner", "from models import EnsembleMetaLearner"),
        ("monitoring.TelegramNotifier", "from monitoring import TelegramNotifier"),
        ("monitoring.TelegramConfig", "from monitoring import TelegramConfig"),
        ("monitoring.AlertLevel", "from monitoring import AlertLevel"),
        ("bots.base_bot.BaseTradingBot", "from bots.base_bot import BaseTradingBot"),
        ("bots.gft_bot.GFTBot", "from bots.gft_bot import GFTBot"),
        ("bots.the5ers_bot.The5ersBot", "from bots.the5ers_bot import The5ersBot"),
    ]

    for name, import_stmt in imports:
        try:
            exec(import_stmt)
            results.add_pass(f"Import: {name}")
        except Exception as e:
            results.add_fail(f"Import: {name}", str(e), traceback.format_exc())


def test_dataclasses(results: ValidationResult):
    """Test dataclass instantiation and attributes."""

    # Test TradingSignal
    try:
        from signals import TradingSignal
        signal = TradingSignal(
            action="long",
            confidence=0.75,
            regime="trending",
            current_price=100.0,
            stop_loss_atr_mult=1.5,
            take_profit_atr_mult=2.0,
        )

        # Check all required attributes
        required_attrs = [
            'action', 'confidence', 'regime', 'current_price',
            'stop_loss_atr_mult', 'take_profit_atr_mult',
            'filter_reason', 'trend_direction', 'trend_strength',
            'position_scalar', 'higher_tf_aligned'
        ]

        missing = [attr for attr in required_attrs if not hasattr(signal, attr)]
        if missing:
            results.add_fail(
                "TradingSignal attributes",
                f"Missing attributes: {missing}"
            )
        else:
            results.add_pass("TradingSignal attributes")

        # Test get_stop_loss and get_take_profit methods
        if hasattr(signal, 'get_stop_loss'):
            sl = signal.get_stop_loss(100.0, is_long=True)
            results.add_pass("TradingSignal.get_stop_loss()")
        else:
            results.add_fail("TradingSignal.get_stop_loss()", "Method not found")

        if hasattr(signal, 'get_take_profit'):
            tp = signal.get_take_profit(100.0, is_long=True)
            results.add_pass("TradingSignal.get_take_profit()")
        else:
            results.add_fail("TradingSignal.get_take_profit()", "Method not found")

    except Exception as e:
        results.add_fail("TradingSignal", str(e), traceback.format_exc())

    # Test Experience
    try:
        from core.experience_buffer import Experience
        exp = Experience(
            timestamp="2024-01-01T00:00:00",
            symbol="BTCUSD",
            state=[1.0, 2.0, 3.0],
            action=1,
            reward=0.5,
            next_state=[1.1, 2.1, 3.1],
            done=False,
            metadata={}
        )
        results.add_pass("Experience dataclass")
    except Exception as e:
        results.add_fail("Experience dataclass", str(e), traceback.format_exc())


def test_position_sizer(results: ValidationResult):
    """Test PositionSizer initialization and methods."""
    try:
        from core.position_sizer import PositionSizer

        # Test basic init (no kelly_fraction)
        sizer = PositionSizer(max_risk_pct=1.0, min_risk_pct=0.25)
        results.add_pass("PositionSizer init (basic)")

        # Test calculate method
        if hasattr(sizer, 'calculate'):
            # Check what parameters calculate() expects
            import inspect
            sig = inspect.signature(sizer.calculate)
            params = list(sig.parameters.keys())
            results.add_pass(f"PositionSizer.calculate() params: {params}")
        else:
            results.add_fail("PositionSizer.calculate()", "Method not found")

    except TypeError as e:
        if 'kelly_fraction' in str(e):
            results.add_fail("PositionSizer init", "kelly_fraction parameter not supported")
        else:
            results.add_fail("PositionSizer init", str(e), traceback.format_exc())
    except Exception as e:
        results.add_fail("PositionSizer", str(e), traceback.format_exc())


def test_signal_generator(results: ValidationResult):
    """Test SignalGenerator initialization and methods."""
    try:
        from signals import SignalGenerator
        import inspect

        # Check __init__ signature
        sig = inspect.signature(SignalGenerator.__init__)
        params = list(sig.parameters.keys())
        results.add_pass(f"SignalGenerator.__init__ params: {params}")

        # Test basic init with supported params only
        gen = SignalGenerator(
            min_confidence=0.40,
            use_ml=True,
            ml_mode='filter',
            ml_confidence_threshold=0.5
        )
        results.add_pass("SignalGenerator init")

        # Check generate_signal signature
        if hasattr(gen, 'generate_signal'):
            sig = inspect.signature(gen.generate_signal)
            params = list(sig.parameters.keys())
            results.add_pass(f"SignalGenerator.generate_signal() params: {params}")
        else:
            results.add_fail("SignalGenerator.generate_signal()", "Method not found")

    except Exception as e:
        results.add_fail("SignalGenerator", str(e), traceback.format_exc())


def test_paper_data_fetcher(results: ValidationResult):
    """Test PaperDataFetcher for synthetic data."""
    try:
        from data.paper_fetcher import PaperDataFetcher
        import pandas as pd

        fetcher = PaperDataFetcher()
        results.add_pass("PaperDataFetcher init")

        # Test get_historical_bars
        df = fetcher.get_historical_bars("BTCUSD.x", "M5", 100)

        if isinstance(df, pd.DataFrame) and not df.empty:
            required_cols = ['time', 'open', 'high', 'low', 'close', 'volume']
            missing_cols = [c for c in required_cols if c not in df.columns]
            if missing_cols:
                results.add_fail("PaperDataFetcher.get_historical_bars()", f"Missing columns: {missing_cols}")
            else:
                results.add_pass(f"PaperDataFetcher.get_historical_bars() - {len(df)} bars")
        else:
            results.add_fail("PaperDataFetcher.get_historical_bars()", "Empty or invalid DataFrame")

    except Exception as e:
        results.add_fail("PaperDataFetcher", str(e), traceback.format_exc())


def test_signal_generation_flow(results: ValidationResult):
    """Test full signal generation flow with synthetic data."""
    try:
        from data.paper_fetcher import PaperDataFetcher
        from signals import SignalGenerator

        fetcher = PaperDataFetcher()
        gen = SignalGenerator(
            min_confidence=0.40,
            use_ml=False,  # Disable ML for faster testing
            ml_mode='filter'
        )

        # Get data
        df = fetcher.get_historical_bars("BTCUSD.x", "M5", 500)

        if df.empty or len(df) < 100:
            results.add_warning("Signal flow", "Insufficient data for testing")
            return

        # Generate signal - check parameter order (df, symbol)
        signal = gen.generate_signal(df, "BTCUSD.x")

        # Validate signal
        if signal is None:
            results.add_fail("Signal generation", "generate_signal returned None")
            return

        # Check signal has required attributes
        required = ['action', 'confidence', 'regime', 'filter_reason',
                   'trend_direction', 'trend_strength']
        missing = [attr for attr in required if not hasattr(signal, attr)]

        if missing:
            results.add_fail("Signal attributes", f"Missing: {missing}")
        else:
            results.add_pass(f"Signal generation: {signal.action} (conf: {signal.confidence:.2f})")

    except Exception as e:
        results.add_fail("Signal generation flow", str(e), traceback.format_exc())


def test_gft_bot_instantiation(results: ValidationResult):
    """Test GFTBot instantiation in paper mode."""
    try:
        from bots.gft_bot import GFTBot, DEFAULT_CONFIG

        config = DEFAULT_CONFIG.copy()
        config['ACCOUNT_NAME'] = 'TEST_GFT'
        config['ACCOUNT_SIZE'] = 10000.0

        # Instantiate in paper mode (should not connect to MT5)
        bot = GFTBot(config, paper_mode=True)
        results.add_pass("GFTBot instantiation (paper mode)")

        # Check critical attributes
        attrs = ['paper_mode', 'config', 'firm_rules', 'credentials',
                'trend_filter', 'position_sizer', 'blocked_trades']
        missing = [a for a in attrs if not hasattr(bot, a)]

        if missing:
            results.add_fail("GFTBot attributes", f"Missing: {missing}")
        else:
            results.add_pass("GFTBot attributes present")

        # Check paper_mode flag
        if not bot.paper_mode:
            results.add_fail("GFTBot.paper_mode", "Should be True")
        else:
            results.add_pass("GFTBot.paper_mode = True")

    except Exception as e:
        results.add_fail("GFTBot instantiation", str(e), traceback.format_exc())


def test_the5ers_bot_instantiation(results: ValidationResult):
    """Test The5ersBot instantiation in paper mode."""
    try:
        from bots.the5ers_bot import The5ersBot, DEFAULT_CONFIG

        config = DEFAULT_CONFIG.copy()
        config['ACCOUNT_NAME'] = 'TEST_5ERS'
        config['ACCOUNT_SIZE'] = 5000.0

        # Instantiate in paper mode
        bot = The5ersBot(config, paper_mode=True)
        results.add_pass("The5ersBot instantiation (paper mode)")

        # Check critical attributes
        attrs = ['paper_mode', 'config', 'firm_rules', 'credentials',
                'trend_filter', 'position_sizer', 'blocked_trades']
        missing = [a for a in attrs if not hasattr(bot, a)]

        if missing:
            results.add_fail("The5ersBot attributes", f"Missing: {missing}")
        else:
            results.add_pass("The5ersBot attributes present")

    except Exception as e:
        results.add_fail("The5ersBot instantiation", str(e), traceback.format_exc())


def test_paper_trading_flow(results: ValidationResult):
    """Test paper trading analysis flow without MT5."""
    try:
        from bots.gft_bot import GFTBot, DEFAULT_CONFIG
        from data.paper_fetcher import PaperDataFetcher
        from signals import SignalGenerator

        config = DEFAULT_CONFIG.copy()
        config['ACCOUNT_NAME'] = 'TEST_FLOW'

        bot = GFTBot(config, paper_mode=True)

        # Manually init components without MT5
        bot._paper_balance = config['ACCOUNT_SIZE']
        bot._paper_equity = config['ACCOUNT_SIZE']
        bot._paper_positions = []
        bot.data_fetcher = PaperDataFetcher()
        bot.signal_generator = SignalGenerator(
            min_confidence=0.40,
            use_ml=False
        )

        # Get data
        symbol = config['SYMBOLS'][0]
        df = bot.data_fetcher.get_historical_bars(symbol, bot.timeframe, 500)

        if df.empty or len(df) < 100:
            results.add_warning("Paper trading flow", "Insufficient data")
            return

        # Generate signal
        signal = bot.signal_generator.generate_signal(df, symbol)

        if signal is None:
            results.add_fail("Paper trading flow", "Signal is None")
            return

        # Test position sizer
        position_info = bot.position_sizer.calculate(
            account_balance=bot._paper_balance,
            current_drawdown_pct=0.0,
            max_drawdown_pct=bot.firm_rules.max_overall_drawdown_pct,
            stop_loss_pct=signal.stop_loss_atr_mult * 0.5,
            signal_confidence=signal.confidence,
            regime=signal.regime,
            trend_strength=signal.trend_strength
        )

        results.add_pass(f"Paper trading flow: signal={signal.action}, size={position_info.size:.4f}")

    except Exception as e:
        results.add_fail("Paper trading flow", str(e), traceback.format_exc())


def test_continuous_learning_components(results: ValidationResult):
    """Test continuous learning infrastructure."""
    try:
        from core.experience_buffer import ExperienceBuffer, Experience
        from core.model_safeguards import ModelSafeguards
        from core.continuous_learner import ContinuousLearner
        import numpy as np

        # Test ExperienceBuffer
        buffer = ExperienceBuffer(max_size=100, save_path="/tmp/test_exp")
        results.add_pass("ExperienceBuffer init")

        # Add experience
        exp = Experience(
            timestamp=datetime.now().isoformat(),
            symbol="BTCUSD",
            state=[1.0] * 10,
            action=1,
            reward=0.01,
            next_state=[1.1] * 10,
            done=False,
            metadata={}
        )
        buffer.add(exp)
        results.add_pass("ExperienceBuffer.add()")

        # Test ModelSafeguards
        safeguards = ModelSafeguards(
            models_path="/tmp/test_models",
            backup_path="/tmp/test_backups"
        )
        results.add_pass("ModelSafeguards init")

        # Test anomaly detection
        is_anomaly = safeguards.is_anomaly(0.5)  # Should not be anomaly with no history
        results.add_pass(f"ModelSafeguards.is_anomaly() = {is_anomaly}")

        # Test ContinuousLearner
        learner = ContinuousLearner(
            experience_buffer=buffer,
            models_path="/tmp/test_models",
            enabled=False  # Don't start thread
        )
        results.add_pass("ContinuousLearner init")

    except Exception as e:
        results.add_fail("Continuous learning", str(e), traceback.format_exc())


def test_rl_components(results: ValidationResult):
    """Test reinforcement learning components."""
    try:
        import pandas as pd
        import numpy as np

        # Generate test data
        dates = pd.date_range('2024-01-01', periods=200, freq='5min')
        prices = 100 + np.cumsum(np.random.randn(200) * 0.5)

        df = pd.DataFrame({
            'time': dates,
            'open': prices,
            'high': prices + abs(np.random.randn(200) * 0.3),
            'low': prices - abs(np.random.randn(200) * 0.3),
            'close': prices + np.random.randn(200) * 0.1,
            'volume': np.random.randint(100, 1000, 200)
        })

        # Add features
        df['returns'] = df['close'].pct_change()
        df['volatility'] = df['returns'].rolling(20).std()
        df = df.dropna()

        # Test DiscreteTradingEnv
        from models.reinforcement.trading_env import DiscreteTradingEnv, GYM_AVAILABLE

        if not GYM_AVAILABLE:
            results.add_warning("DiscreteTradingEnv", "gymnasium not available")
            return

        env = DiscreteTradingEnv(df, window_size=20)
        results.add_pass("DiscreteTradingEnv init")

        # Test reset
        obs, info = env.reset()
        results.add_pass(f"DiscreteTradingEnv.reset() - obs shape: {obs.shape}")

        # Test step
        next_obs, reward, terminated, truncated, info = env.step(0)  # HOLD
        results.add_pass(f"DiscreteTradingEnv.step(HOLD) - reward: {reward:.4f}")

    except Exception as e:
        results.add_fail("RL components", str(e), traceback.format_exc())


def run_all_tests() -> ValidationResult:
    """Run all validation tests."""
    results = ValidationResult()

    print("\n" + "=" * 60)
    print("BOT VALIDATION - Full Integration Test")
    print("=" * 60 + "\n")

    # Run tests in order
    test_functions = [
        ("Imports", test_imports),
        ("Dataclasses", test_dataclasses),
        ("PositionSizer", test_position_sizer),
        ("SignalGenerator", test_signal_generator),
        ("PaperDataFetcher", test_paper_data_fetcher),
        ("Signal Generation Flow", test_signal_generation_flow),
        ("GFTBot Instantiation", test_gft_bot_instantiation),
        ("The5ersBot Instantiation", test_the5ers_bot_instantiation),
        ("Paper Trading Flow", test_paper_trading_flow),
        ("Continuous Learning", test_continuous_learning_components),
        ("RL Components", test_rl_components),
    ]

    for name, test_func in test_functions:
        print(f"\n--- Testing: {name} ---")
        try:
            test_func(results)
        except Exception as e:
            results.add_fail(name, f"Test crashed: {e}", traceback.format_exc())

    return results


if __name__ == "__main__":
    results = run_all_tests()
    print(results.summary())

    # Exit with error code if any tests failed
    sys.exit(1 if results.failed else 0)
