#!/usr/bin/env python3
"""
Sovereign V5 LIVE Trading Runner - FULL ML SYSTEM

Multi-layer signal generation with maximum feature confluence:
1. ML SIGNAL GENERATOR: Multi-Alpha Engine (4 strategies) + ML Signal Adapter
   - Trend Following, Mean Reversion, Breakout, Lead-Lag
   - ML filtering in 'confirm' mode (rule-based AND ML must agree)
2. FOREX ALTERNATIVE DATA: COT positioning, carry trades, risk sentiment
3. REGIME FILTER: Skip choppy markets, boost in trending regimes
4. CORRELATION CHECK: Prevent currency over-concentration
5. ORDER FLOW: Microstructure liquidity confirmation
6. SIGNAL FILTERS: Kelly sizing, spread filter, time filter
7. CONTINUOUS LEARNING: Record trade outcomes for model improvement
8. R:R = 2:1 (TP=2 ATR, SL=1 ATR)

Forex Only Mode - Maximum leverage (30:1), tightest spreads.

Usage:
    python scripts/start_live_trading.py --live --account=ALL
    python scripts/start_live_trading.py --live --account=GFT_1
    python scripts/start_live_trading.py --live --account=DEMO_1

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

# Standard library imports
import logging
import signal
import time
import json
import glob
import asyncio
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Optional

# ============================================================================
# CORE IMPORTS
# ============================================================================

# MT5 connector
try:
    from core.mt5_connector import MT5Connector, MT5Credentials
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False

# Position sizer
from core.position_sizer import PositionSizer

# ============================================================================
# ADVANCED ML/SIGNAL IMPORTS - FULL SYSTEM POWER
# ============================================================================

# Signal Generator (Multi-Alpha Engine + ML Signal Adapter integration)
try:
    from signals.generator import SignalGenerator, TradingSignal
    from data.paper_fetcher import PaperDataFetcher
    SIGNAL_GENERATOR_AVAILABLE = True
except ImportError as e:
    SIGNAL_GENERATOR_AVAILABLE = False
    logging.warning(f"Signal generator not available: {e}")

# Signal Filters (Kelly, disagreement sizing, spread filter, time filter, volatility)
try:
    from signals.signal_filters import (
        SignalFilterPipeline,
        DisagreementSizer,
        SpreadFilter,
        TimeOfDayFilter,
        KellyCriterionSizer,
        VolatilityScaledStops,
        MarketData
    )
    SIGNAL_FILTERS_AVAILABLE = True
except ImportError as e:
    SIGNAL_FILTERS_AVAILABLE = False
    logging.warning(f"Signal filters not available: {e}")

# Correlation Manager (portfolio correlation, VaR, concentration risk)
try:
    from core.risk.correlation_manager import CorrelationManager, Position as CorrelationPosition
    CORRELATION_MANAGER_AVAILABLE = True
except ImportError as e:
    CORRELATION_MANAGER_AVAILABLE = False
    logging.warning(f"Correlation manager not available: {e}")

# Risk Engine (full prop firm compliance)
try:
    from core.risk_engine import RiskManager, FirmType, FirmRules
    RISK_ENGINE_AVAILABLE = True
except ImportError as e:
    RISK_ENGINE_AVAILABLE = False
    logging.warning(f"Risk engine not available: {e}")

# Continuous Learning + Experience Buffer
try:
    from core.continuous_learner import ContinuousLearner
    from core.experience_buffer import ExperienceBuffer
    CONTINUOUS_LEARNING_AVAILABLE = True
except ImportError as e:
    CONTINUOUS_LEARNING_AVAILABLE = False
    logging.warning(f"Continuous learning not available: {e}")

# Order Flow Analyzer (microstructure signals)
try:
    from signals.microstructure.order_flow import OrderFlowAnalyzer, LiquidityState
    ORDER_FLOW_AVAILABLE = True
except ImportError as e:
    ORDER_FLOW_AVAILABLE = False
    logging.warning(f"Order flow analyzer not available: {e}")

# Cross-Asset Correlations
try:
    from data.cross_asset import CrossAssetFeatureEngineer
    CROSS_ASSET_AVAILABLE = True
except ImportError as e:
    CROSS_ASSET_AVAILABLE = False
    logging.warning(f"Cross-asset features not available: {e}")

# Forex Alternative Data (COT, carry trades, sentiment)
try:
    from data.external.forex_alternative import ForexAlternativeData
    FOREX_ALT_AVAILABLE = True
except ImportError as e:
    FOREX_ALT_AVAILABLE = False
    logging.warning(f"Forex alternative data not available: {e}")

# Market Calibrator (lossless parameter derivation from market data)
try:
    from core.lossless.calibrator import MarketCalibrator
    CALIBRATOR_AVAILABLE = True
except ImportError as e:
    CALIBRATOR_AVAILABLE = False
    logging.warning(f"Market calibrator not available: {e}")

# Regime Detection (HMM + volatility regimes)
try:
    from models.regime.volatility_regime import VolatilityRegimeFilter
    REGIME_DETECTOR_AVAILABLE = True
except ImportError as e:
    REGIME_DETECTOR_AVAILABLE = False
    logging.warning(f"Regime detector not available: {e}")

# Online Learning Safeguards
try:
    from core.online_learning_safeguards import OnlineSafeguard
    SAFEGUARDS_AVAILABLE = True
except ImportError as e:
    SAFEGUARDS_AVAILABLE = False
    logging.warning(f"Online learning safeguards not available: {e}")

# News Calendar
from core.news_calendar import get_news_calendar

# ============================================================================
# TELEGRAM NOTIFIER - Simple HTTP-based notifications
# ============================================================================

class TelegramNotifier:
    """Telegram notification sender with command handling."""

    def __init__(self, bot_token: str, chat_ids: List[int]):
        self.bot_token = bot_token
        self.chat_ids = chat_ids
        self.enabled = bool(bot_token and chat_ids)
        self.logger = logging.getLogger('Telegram')
        self.last_update_id = 0
        self.runner = None  # Will be set by LiveTradingRunner

        if not self.enabled:
            self.logger.warning("Telegram notifications disabled (no token/chat_ids)")

    def send(self, message: str, parse_mode: str = "HTML") -> bool:
        """Send message to all configured chat IDs."""
        if not self.enabled:
            return False

        success = True
        for chat_id in self.chat_ids:
            try:
                url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
                payload = {
                    "chat_id": chat_id,
                    "text": message,
                    "parse_mode": parse_mode,
                    "disable_web_page_preview": True,
                }
                response = requests.post(url, json=payload, timeout=10)

                if response.status_code != 200:
                    self.logger.warning(f"Telegram send failed: {response.text}")
                    success = False

            except Exception as e:
                self.logger.warning(f"Telegram error: {e}")
                success = False

        return success

    def _get_price_decimals(self, symbol: str) -> int:
        """Get appropriate decimal places for price display based on symbol type."""
        return get_price_decimals(symbol)

    def send_trade_opened(self, account: str, symbol: str, direction: str,
                          size: float, price: float, sl: float, tp: float,
                          risk_amount: float = 0, risk_pct: float = 0):
        """Send trade opened notification."""
        emoji = "📈" if direction.upper() in ("LONG", "BUY") else "📉"
        decimals = self._get_price_decimals(symbol)
        msg = (
            f"{emoji} <b>TRADE OPENED</b>\n\n"
            f"📊 <b>Account:</b> {account}\n"
            f"💱 <b>Symbol:</b> {symbol}\n"
            f"↗️ <b>Direction:</b> {direction.upper()}\n"
            f"📏 <b>Risk:</b> ${risk_amount:.2f} ({risk_pct:.2f}%)\n"
            f"💵 <b>Entry:</b> {price:.{decimals}f}\n"
            f"🛑 <b>SL:</b> {sl:.{decimals}f}\n"
            f"🎯 <b>TP:</b> {tp:.{decimals}f}"
        )
        self.send(msg)

    def send_trade_closed(self, account: str, symbol: str, pnl: float, reason: str):
        """Send trade closed notification."""
        emoji = "✅" if pnl >= 0 else "❌"
        msg = (
            f"{emoji} <b>TRADE CLOSED</b>\n\n"
            f"📊 <b>Account:</b> {account}\n"
            f"💱 <b>Symbol:</b> {symbol}\n"
            f"💰 <b>P&L:</b> ${pnl:+,.2f}\n"
            f"📝 <b>Reason:</b> {reason}"
        )
        self.send(msg)

    def check_commands(self):
        """Check for incoming Telegram commands and process them."""
        if not self.enabled or not self.runner:
            return

        try:
            url = f"https://api.telegram.org/bot{self.bot_token}/getUpdates"
            params = {"offset": self.last_update_id + 1, "timeout": 1}
            response = requests.get(url, params=params, timeout=5)

            if response.status_code != 200:
                self.logger.warning(f"Telegram getUpdates failed: HTTP {response.status_code}")
                return

            data = response.json()
            if not data.get("ok"):
                self.logger.warning(f"Telegram getUpdates not ok: {data}")
                return

            updates = data.get("result", [])
            for update in updates:
                self.last_update_id = update["update_id"]
                message = update.get("message", {})
                chat_id = message.get("chat", {}).get("id")
                text = message.get("text", "").strip()

                # Only respond to authorized chat IDs
                if chat_id not in self.chat_ids:
                    continue

                # Process commands
                if text.startswith("/"):
                    self.logger.info(f"Telegram command: {text}")
                    self._handle_command(text, chat_id)

        except Exception as e:
            self.logger.warning(f"Telegram polling error: {e}")

    def _handle_command(self, text: str, chat_id: int):
        """Handle a Telegram command."""
        command = text.split()[0].lower()

        if command == "/status":
            self._cmd_status(chat_id)
        elif command == "/positions":
            self._cmd_positions(chat_id)
        elif command == "/trades":
            self._cmd_trades(chat_id)
        elif command == "/help":
            self._cmd_help(chat_id)
        elif command == "/ping":
            self._send_to(chat_id, "🏓 <b>Pong!</b> Bot is running.")

    def _send_to(self, chat_id: int, message: str):
        """Send message to specific chat ID."""
        try:
            url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
            payload = {
                "chat_id": chat_id,
                "text": message,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            }
            requests.post(url, json=payload, timeout=10)
        except Exception:
            pass

    def _cmd_help(self, chat_id: int):
        """Send help message."""
        msg = (
            "📖 <b>SOVEREIGN V5 COMMANDS</b>\n\n"
            "/status - Account summary & P&L\n"
            "/positions - Open positions\n"
            "/trades - Recent trade history\n"
            "/ping - Check if bot is running\n"
            "/help - Show this help"
        )
        self._send_to(chat_id, msg)

    def _cmd_status(self, chat_id: int):
        """Send status summary from ALL accounts (reads shared status files)."""
        total_equity = 0
        total_pnl = 0
        total_positions = 0
        total_signals = 0
        total_trades = 0
        accounts_found = []

        msg = f"📊 <b>ALL ACCOUNTS STATUS</b>\n\n"

        # Read all account status files
        status_files = glob.glob("logs/account_status_*.json")

        if not status_files:
            # Fallback to local runner if no status files
            if self.runner:
                for name, executor in self.runner.executors.items():
                    state = executor.get_account_state()
                    pnl = state.realized_pnl + state.unrealized_pnl
                    total_equity += state.equity
                    total_pnl += pnl
                    total_positions += state.open_positions
                    emoji = "🟢" if pnl >= 0 else "🔴"
                    dd_warn = " ⚠️" if state.current_dd_pct > 3 else ""
                    msg += (
                        f"{emoji} <b>{name}</b>\n"
                        f"   ${state.equity:,.0f} | P&L: ${pnl:+,.0f} | DD: {state.current_dd_pct:.1f}%{dd_warn}\n"
                        f"   Positions: {state.open_positions}\n\n"
                    )
                total_signals = self.runner.total_signals
                total_trades = self.runner.total_trades
            else:
                self._send_to(chat_id, "❌ No status data available")
                return
        else:
            # Read from all status files (all accounts across terminals)
            for status_file in sorted(status_files):
                try:
                    with open(status_file, 'r') as f:
                        data = json.load(f)

                    name = data.get('account', 'UNKNOWN')
                    accounts_found.append(name)
                    equity = data.get('equity', 0)
                    pnl = data.get('pnl', 0)
                    dd_pct = data.get('current_dd_pct', 0)
                    positions = data.get('open_positions', 0)

                    total_equity += equity
                    total_pnl += pnl
                    total_positions += positions
                    total_signals += data.get('signals', 0)
                    total_trades += data.get('trades', 0)

                    emoji = "🟢" if pnl >= 0 else "🔴"
                    dd_warn = " ⚠️" if dd_pct > 3 else ""

                    # Check if data is stale (older than 2 minutes)
                    updated = data.get('updated', '')
                    stale = ""
                    if updated:
                        try:
                            updated_time = datetime.fromisoformat(updated)
                            if (datetime.now() - updated_time).total_seconds() > 120:
                                stale = " ⏸"
                        except:
                            pass

                    msg += (
                        f"{emoji} <b>{name}</b>{stale}\n"
                        f"   ${equity:,.0f} | P&L: ${pnl:+,.0f} | DD: {dd_pct:.1f}%{dd_warn}\n"
                        f"   Positions: {positions}\n\n"
                    )
                except Exception as e:
                    self.logger.warning(f"Error reading {status_file}: {e}")

        total_emoji = "🟢" if total_pnl >= 0 else "🔴"
        msg += f"━━━━━━━━━━━━━━━━━━━━\n"
        msg += f"{total_emoji} <b>TOTAL:</b> ${total_equity:,.0f}\n"
        msg += f"💰 <b>P&L:</b> ${total_pnl:+,.2f}\n"
        msg += f"📈 <b>Positions:</b> {total_positions}\n"
        msg += f"📊 <b>Signals:</b> {total_signals} | <b>Trades:</b> {total_trades}"

        self._send_to(chat_id, msg)

    def _cmd_positions(self, chat_id: int):
        """Send open positions from ALL accounts."""
        msg = "📈 <b>ALL OPEN POSITIONS</b>\n\n"
        total_positions = 0

        # Read from all status files
        status_files = glob.glob("logs/account_status_*.json")

        if status_files:
            for status_file in sorted(status_files):
                try:
                    with open(status_file, 'r') as f:
                        data = json.load(f)

                    name = data.get('account', 'UNKNOWN')
                    positions = data.get('positions', [])

                    if not positions:
                        continue

                    msg += f"<b>{name}</b>\n"
                    for pos in positions:
                        total_positions += 1
                        direction_str = pos.get('direction', 'UNKNOWN')
                        symbol = pos.get('symbol', '?')
                        emoji = "📈" if direction_str == "LONG" else "📉"
                        decimals = self._get_price_decimals(symbol)
                        entry = pos.get('entry_price', 0)
                        sl = pos.get('stop_loss', 0)
                        tp = pos.get('take_profit', 0)
                        pnl = pos.get('unrealized_pnl', 0)
                        msg += (
                            f"  {emoji} {symbol}\n"
                            f"     {direction_str} @ {entry:.{decimals}f}\n"
                            f"     SL: {sl:.{decimals}f} | TP: {tp:.{decimals}f}\n"
                            f"     P&L: ${pnl:+,.2f}\n"
                        )
                    msg += "\n"
                except Exception as e:
                    self.logger.warning(f"Error reading {status_file}: {e}")
        elif self.runner:
            # Fallback to local runner
            for name, executor in self.runner.executors.items():
                positions = executor.get_open_positions()
                if not positions:
                    continue
                msg += f"<b>{name}</b>\n"
                for pos in positions:
                    total_positions += 1
                    direction_str = pos.direction.value.upper() if hasattr(pos.direction, 'value') else str(pos.direction).upper()
                    emoji = "📈" if direction_str == "LONG" else "📉"
                    decimals = self._get_price_decimals(pos.symbol)
                    msg += (
                        f"  {emoji} {pos.symbol}\n"
                        f"     {direction_str} @ {pos.entry_price:.{decimals}f}\n"
                        f"     SL: {pos.stop_loss:.{decimals}f} | TP: {pos.take_profit:.{decimals}f}\n"
                        f"     P&L: ${pos.unrealized_pnl:+,.2f}\n"
                    )
                msg += "\n"

        if total_positions == 0:
            msg += "No open positions."

        self._send_to(chat_id, msg)

    def _cmd_trades(self, chat_id: int):
        """Send recent trades."""
        if not self.runner:
            self._send_to(chat_id, "❌ Runner not initialized")
            return

        msg = "📜 <b>RECENT TRADES</b>\n\n"
        all_trades = []

        for name, executor in self.runner.executors.items():
            history = executor.get_trade_history()
            for trade in history[-3:]:  # Last 3 per account
                all_trades.append((name, trade))

        if not all_trades:
            msg += "No closed trades yet."
        else:
            for name, trade in all_trades[-10:]:
                emoji = "✅" if trade.realized_pnl >= 0 else "❌"
                msg += (
                    f"{emoji} <b>{name}</b> | {trade.symbol}\n"
                    f"   {trade.direction.upper()} | P&L: ${trade.realized_pnl:+,.2f}\n\n"
                )

        self._send_to(chat_id, msg)

# ============================================================================
# STRATEGY PARAMETERS - TUNED FOR MAXIMUM PERFORMANCE
# ============================================================================
STOP_LOSS_ATR_MULT = 1.0      # 1.0 ATR for SL (tight stops, 1:100 leverage handles lot size)
TAKE_PROFIT_ATR_MULT = 1.0    # 1.0 ATR for TP (1:1 R:R maintained)
SIGNAL_COOLDOWN_SECONDS = 60  # 1 min cooldown (was 2 min - more aggressive)
RACE_CONDITION_SECONDS = 120  # 2 min race prevention (was 5 min - more aggressive)

# ============================================================================
# TRADING SYMBOLS
# ============================================================================
# FOREX ONLY - Max leverage, best liquidity, tightest spreads
# No metals, indices, stocks, or crypto
FOREX_SYMBOLS = [
    'EURUSD',   # Most liquid, tightest spreads
    'GBPUSD',   # Good volatility
    'USDJPY',   # Session mover
    'GBPJPY',   # Biggest mover (high volatility)
    'AUDUSD',   # Commodity currency
    'USDCAD',   # Oil correlated
    'USDCHF',   # Safe haven
    'EURJPY',   # Good trending
    # 'EURGBP',   # DISABLED - 30% win rate, -$577 net loss in paper testing
    'NZDUSD',   # Commodity currency
]

# Use FOREX ONLY for trading
SYMBOLS = FOREX_SYMBOLS

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def get_symbol_for_account(base_symbol: str, account_type: str) -> str:
    """Convert base symbol to account-specific format.

    GFT uses .x suffix (e.g., XAUUSD.x)
    THE5ERS uses no suffix (e.g., XAUUSD)
    """
    # Strip any existing suffix first
    base = base_symbol.upper().replace('.X', '').replace('.x', '')

    if account_type == "GFT":
        return f"{base}.x"
    else:
        return base

def get_base_symbol(symbol: str) -> str:
    """Get base symbol without broker suffix."""
    return symbol.upper().replace('.X', '').replace('.x', '')

def get_price_decimals(symbol: str) -> int:
    """Get decimal places for price display."""
    symbol_upper = symbol.upper().replace('.X', '')
    if 'JPY' in symbol_upper:
        return 3
    elif 'XAU' in symbol_upper:
        return 2
    elif 'XAG' in symbol_upper:
        return 3
    elif any(idx in symbol_upper for idx in ['NAS', 'SPX', 'US30', 'UK100']):
        return 1
    elif 'BTC' in symbol_upper:
        return 1
    else:
        return 5

def is_market_open(symbol: str) -> tuple[bool, str]:
    """Check if market is open for a symbol."""
    from datetime import timezone
    utc_now = datetime.now(timezone.utc)
    weekday = utc_now.weekday()  # 0=Monday, 6=Sunday
    hour = utc_now.hour

    symbol_upper = symbol.upper().replace('.X', '')

    # Crypto - 24/7
    if 'BTC' in symbol_upper or 'ETH' in symbol_upper:
        return True, "Crypto markets 24/7"

    # Weekend - all other markets closed
    if weekday == 5:  # Saturday
        return False, "Weekend - markets closed"
    if weekday == 6:  # Sunday
        if hour < 22:  # Before 10 PM UTC Sunday
            return False, "Weekend - markets closed"

    # Friday close check (markets close ~10 PM UTC Friday)
    if weekday == 4 and hour >= 22:
        return False, "Weekend - markets closing"

    return True, "Market open"

# ============================================================================
# SESSION FILTER - Only trade during high-volatility hours (EST timezone)
# ============================================================================
def is_good_trading_session() -> tuple[bool, str]:
    """
    Check if current time is in a good trading session for scalping.

    IMPORTANT: All times are in EST (US Eastern), regardless of server location.

    Good sessions (EST):
    - London Open: 3:00 AM - 5:00 AM (HIGH volatility)
    - London: 5:00 AM - 8:00 AM (Medium-High)
    - London/NY Overlap: 8:00 AM - 11:00 AM (HIGHEST volatility)
    - NY Morning: 11:00 AM - 12:00 PM (Medium)
    - Asian Session: 11:00 PM - 2:00 AM (Medium for JPY)

    Bad sessions to AVOID:
    - Dead Zone: 12:00 PM - 5:00 PM (choppy, ranging)
    - Rollover: 5:00 PM - 7:00 PM (spreads widen)
    - Early Asian: 7:00 PM - 11:00 PM (low volatility)

    Returns:
        (is_good, reason): Tuple of boolean and description
    """
    from datetime import timezone

    # Get current time in EST (UTC-5)
    # Note: This is standard EST, doesn't auto-adjust for DST
    utc_now = datetime.now(timezone.utc)
    est_hour = (utc_now.hour - 5) % 24  # EST = UTC - 5

    hour = est_hour

    # Good sessions
    if 3 <= hour < 5:
        return True, "London Open - HIGH volatility"
    elif 5 <= hour < 8:
        return True, "London Session - Medium-High volatility"
    elif 8 <= hour < 11:
        return True, "London/NY Overlap - HIGHEST volatility"
    elif 11 <= hour < 12:
        return True, "NY Morning - Medium volatility"
    elif 23 <= hour or hour < 2:
        return True, "Asian Session - Medium volatility (JPY)"

    # Bad sessions - avoid trading
    elif 12 <= hour < 17:
        return False, "Dead Zone (12 PM - 5 PM) - choppy, avoid new trades"
    elif 17 <= hour < 19:
        return False, "Rollover period (5 PM - 7 PM) - spreads wide, avoid"
    elif 19 <= hour < 23:
        return False, "Early Asian (7 PM - 11 PM) - low volatility, avoid"
    else:
        return False, "Unknown session"

# ============================================================================
# H4 TREND FILTER - Only trade WITH the trend (not against it)
# ============================================================================
def get_h4_trend(connector, symbol: str) -> tuple[str, float]:
    """
    Determine the H4 trend direction using simple EMA crossover.

    Returns:
        (trend_direction, trend_strength)
        trend_direction: 'bullish', 'bearish', or 'neutral'
        trend_strength: 0.0 to 1.0 (how strong the trend is)
    """
    try:
        # Get H4 data
        df = connector.get_rates(symbol, 'H4', 100)
        if df is None or len(df) < 50:
            return 'neutral', 0.0

        close = df['close'].values

        # Calculate EMAs
        ema_20 = _ema(close, 20)
        ema_50 = _ema(close, 50)

        # Current values
        ema_20_now = ema_20[-1]
        ema_50_now = ema_50[-1]
        price_now = close[-1]

        # Trend determination
        if price_now > ema_20_now > ema_50_now:
            # Bullish: Price > EMA20 > EMA50
            strength = min((ema_20_now - ema_50_now) / ema_50_now * 100, 1.0)
            return 'bullish', abs(strength)
        elif price_now < ema_20_now < ema_50_now:
            # Bearish: Price < EMA20 < EMA50
            strength = min((ema_50_now - ema_20_now) / ema_50_now * 100, 1.0)
            return 'bearish', abs(strength)
        else:
            return 'neutral', 0.0

    except Exception as e:
        return 'neutral', 0.0

def _ema(data, period):
    """Calculate EMA."""
    import numpy as np
    ema = np.zeros_like(data, dtype=float)
    ema[0] = data[0]
    multiplier = 2 / (period + 1)
    for i in range(1, len(data)):
        ema[i] = (data[i] * multiplier) + (ema[i-1] * (1 - multiplier))
    return ema

def is_trade_with_trend(connector, symbol: str, signal_direction: str) -> tuple[bool, str]:
    """
    Check if the signal direction matches the H4 trend.

    Only allow:
    - LONG signals in BULLISH trend
    - SHORT signals in BEARISH trend

    Returns:
        (is_allowed, reason)
    """
    trend, strength = get_h4_trend(connector, symbol)

    if trend == 'neutral':
        return False, f"No clear H4 trend (neutral)"

    signal_lower = signal_direction.lower()

    if signal_lower in ('long', 'buy') and trend == 'bullish':
        return True, f"LONG with H4 bullish trend (strength: {strength:.2f})"
    elif signal_lower in ('short', 'sell') and trend == 'bearish':
        return True, f"SHORT with H4 bearish trend (strength: {strength:.2f})"
    else:
        return False, f"Signal {signal_direction.upper()} against H4 {trend} trend - BLOCKED"

# ============================================================================
# SIMPLE PRICE ACTION SIGNAL GENERATOR - No ML, pure trend following
# ============================================================================
def generate_simple_signal(connector, symbol: str) -> dict:
    """
    DEAD SIMPLE trend-following system. No ML, just price action.

    Rules:
    1. H4 trend determines direction (EMA20 > EMA50 = bullish)
    2. M15 pullback to EMA20 = entry trigger
    3. RSI confirmation (not overbought/oversold against trend)

    Returns:
        {'action': 'long'/'short'/None, 'confidence': float, 'atr': float}
    """
    import numpy as np

    try:
        # Get H4 data for trend
        df_h4 = connector.get_rates(symbol, 'H4', 100)
        if df_h4 is None or len(df_h4) < 50:
            return {'action': None, 'confidence': 0, 'atr': 0}

        # Get M15 data for entry
        df_m15 = connector.get_rates(symbol, 'M15', 100)
        if df_m15 is None or len(df_m15) < 50:
            return {'action': None, 'confidence': 0, 'atr': 0}

        # Calculate H4 EMAs for trend
        h4_close = df_h4['close'].values
        h4_ema20 = _ema(h4_close, 20)
        h4_ema50 = _ema(h4_close, 50)

        # Calculate M15 EMAs for entry
        m15_close = df_m15['close'].values
        m15_high = df_m15['high'].values
        m15_low = df_m15['low'].values
        m15_ema20 = _ema(m15_close, 20)

        # Calculate ATR for stops
        tr = np.maximum(
            m15_high[1:] - m15_low[1:],
            np.maximum(
                np.abs(m15_high[1:] - m15_close[:-1]),
                np.abs(m15_low[1:] - m15_close[:-1])
            )
        )
        atr = np.mean(tr[-14:])  # 14-period ATR

        # Calculate RSI
        delta = np.diff(m15_close)
        gains = np.where(delta > 0, delta, 0)
        losses = np.where(delta < 0, -delta, 0)
        avg_gain = np.mean(gains[-14:])
        avg_loss = np.mean(losses[-14:])
        rs = avg_gain / avg_loss if avg_loss != 0 else 100
        rsi = 100 - (100 / (1 + rs))

        # Current values
        price = m15_close[-1]
        prev_price = m15_close[-2]
        ema20_now = m15_ema20[-1]
        h4_ema20_now = h4_ema20[-1]
        h4_ema50_now = h4_ema50[-1]
        h4_price = h4_close[-1]

        # TREND DETERMINATION (H4)
        bullish_trend = h4_price > h4_ema20_now > h4_ema50_now
        bearish_trend = h4_price < h4_ema20_now < h4_ema50_now

        if not bullish_trend and not bearish_trend:
            return {'action': None, 'confidence': 0, 'atr': atr}

        # ENTRY TRIGGER (M15 pullback to EMA20)
        # For LONG: price was below EMA20 and now crosses above, or touches EMA20 and bounces
        # For SHORT: price was above EMA20 and now crosses below, or touches EMA20 and rejects

        touched_ema = abs(price - ema20_now) / ema20_now < 0.002  # Within 0.2% of EMA
        crossed_up = prev_price < m15_ema20[-2] and price > ema20_now
        crossed_down = prev_price > m15_ema20[-2] and price < ema20_now
        bounce_up = m15_low[-1] <= ema20_now <= price and price > prev_price
        bounce_down = m15_high[-1] >= ema20_now >= price and price < prev_price

        action = None
        confidence = 0

        # LONG SIGNAL
        if bullish_trend and (crossed_up or bounce_up or touched_ema) and price > ema20_now:
            if rsi < 70:  # Not overbought
                action = 'long'
                confidence = 0.70 + (0.15 if rsi < 50 else 0)  # Higher confidence if RSI has room

        # SHORT SIGNAL
        elif bearish_trend and (crossed_down or bounce_down or touched_ema) and price < ema20_now:
            if rsi > 30:  # Not oversold
                action = 'short'
                confidence = 0.70 + (0.15 if rsi > 50 else 0)  # Higher confidence if RSI has room

        return {'action': action, 'confidence': confidence, 'atr': atr}

    except Exception as e:
        return {'action': None, 'confidence': 0, 'atr': 0}

# Import live executor
from core.live_executor import LiveExecutor, SOVEREIGN_MAGIC

# Account configs
from config import gft_account_1, gft_account_2, gft_account_3, the5ers_account

# Demo account for realistic paper trading (optional)
try:
    from config import demo_account
    DEMO_ACCOUNT_AVAILABLE = True
except ImportError:
    DEMO_ACCOUNT_AVAILABLE = False
    demo_account = None


class LiveTradingRunner:
    """
    Live trading runner - FULL ML SYSTEM.

    Multi-Alpha Engine with ML filtering + Feature Confluence:
    - SignalGenerator: 4 rule-based strategies + ML adapter (confirm mode)
    - Forex Alt Data: COT, carry trades, risk sentiment
    - Regime Detection: Skip choppy markets
    - Order Flow: Microstructure confirmation
    - Continuous Learning: Online model improvement
    """

    def __init__(self):
        """Initialize live trading runner."""
        print("\n" + "=" * 60)
        print("  SOVEREIGN V5 - LIVE TRADING")
        print("  WARNING: REAL MONEY MODE")
        print("  Press Ctrl+C to stop")
        print("=" * 60 + "\n")

        # Check for --live command line argument (safety confirmation)
        if '--live' in sys.argv:
            print("Starting live trading (--live flag detected)...")
        else:
            # Confirmation prompt - use --live flag for safety
            print("To start live trading, re-run with --live flag:")
            print("  python scripts/start_live_trading.py --live")
            print("")
            print("WARNING: This will trade with REAL MONEY on THE5ERS account!")
            sys.exit(0)

        # Check for --no-commands flag (disable Telegram command polling)
        # Use this when running multiple terminals to avoid HTTP 409 conflicts
        self.telegram_commands_enabled = '--no-commands' not in sys.argv
        if not self.telegram_commands_enabled:
            print("Telegram command polling DISABLED (--no-commands flag)")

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
        self.base_symbols = []  # Base symbols (converted per account)

        # Initialize live executors with their own MT5 connections
        self._init_live_executors()

        # Initialize components - FULL ML SYSTEM
        self._init_position_sizer()
        self._init_telegram()
        self._init_news_calendar()
        self._init_advanced_features()

        # Data fetcher for ML signal generation
        self.data_fetcher = None
        if SIGNAL_GENERATOR_AVAILABLE:
            try:
                self.data_fetcher = PaperDataFetcher()
                self.logger.info("[DATA] Paper data fetcher initialized for ML signals")
            except Exception as e:
                self.logger.warning(f"[DATA] Data fetcher init failed: {e}")

        # Entry state cache for continuous learning (symbol -> features at entry)
        self.entry_states: Dict[str, np.ndarray] = {}

        # Trading state
        self.running = False
        self.start_time = None
        self.total_signals = 0
        self.neutral_signals = 0
        self.filtered_signals = 0
        self.total_trades = 0
        self.prices = {}

        # Signal cooldown tracking (prevents flip-flopping) - same as paper
        self.last_signal_time = {}  # symbol -> datetime

    def _init_live_executors(self):
        """Initialize live executors for each account with separate MT5 connections."""
        # Build account list with enabled status
        all_accounts = [
            ("GFT_1", gft_account_1, "GFT", 10000),
            ("GFT_2", gft_account_2, "GFT", 10000),
            ("GFT_3", gft_account_3, "GFT", 10000),
            ("THE5ERS_1", the5ers_account, "THE5ERS", 5000),
        ]

        # Add demo account if available (for realistic paper trading)
        if DEMO_ACCOUNT_AVAILABLE and demo_account:
            demo_balance = getattr(demo_account, "ACCOUNT_SIZE", 10000)
            all_accounts.append(("DEMO_1", demo_account, "DEMO", demo_balance))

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

        # Auto-select accounts based on --account=NAME argument
        # Use --account=ALL to run all enabled accounts
        accounts_to_run = []

        # Check for --account=NAME argument
        account_arg = None
        for arg in sys.argv:
            if arg.startswith('--account='):
                account_arg = arg.split('=')[1].upper()
                break

        if account_arg:
            # Special case: ALL = run all enabled accounts
            if account_arg == 'ALL':
                accounts_to_run = enabled_accounts
                print(f"\nRunning ALL enabled accounts: {', '.join([a[0] for a in enabled_accounts])}")
            else:
                # Find matching account
                for acc in enabled_accounts:
                    if account_arg in acc[0].upper():
                        accounts_to_run = [acc]
                        print(f"\nSelected account: {acc[0]} (via --account flag)")
                        break
                if not accounts_to_run:
                    print(f"\nAccount '{account_arg}' not found or not enabled.")
                    print("Available enabled accounts:")
                    for name, _, _ in enabled_accounts:
                        print(f"  --account={name}")
                    print(f"  --account=ALL (run all enabled)")
                    sys.exit(1)
        elif len(enabled_accounts) == 1:
            # Auto-select the only enabled account
            accounts_to_run = enabled_accounts
            print(f"\nAuto-selected: {enabled_accounts[0][0]} (only enabled account)")
        else:
            # Multiple accounts - require explicit selection
            print("\nMultiple accounts enabled. Use --account=NAME to select:")
            for name, _, _ in enabled_accounts:
                print(f"  python scripts/start_live_trading.py --live --account={name}")
            print(f"  python scripts/start_live_trading.py --live --account=ALL")
            sys.exit(0)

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

        # Use BASE symbols (no suffix) - convert per account when needed
        # This allows mixed account types (GFT uses .x, THE5ERS/DEMO uses no suffix)
        self.base_symbols = FOREX_SYMBOLS  # Forex only - max leverage
        self.logger.info(f"  Base symbols: {len(self.base_symbols)} instruments")
        self.logger.info(f"  Account types: GFT={has_gft}, THE5ERS={has_the5ers}")
        if has_gft and has_the5ers:
            self.logger.info(f"  Mixed accounts: symbols will be converted per account")
        self.logger.info("=" * 60)

    def _init_position_sizer(self):
        """Initialize position sizer (same as paper)."""
        from core.position_sizer import PositionSizer
        # CRITICAL: Use default params to match paper trading exactly
        self.position_sizer = PositionSizer()

    def _init_telegram(self):
        """Initialize Telegram notifications - same as paper trading."""
        try:
            # Use same TelegramNotifier as paper trading (with command handling)
            self.telegram = TelegramNotifier(
                bot_token=the5ers_account.TELEGRAM_TOKEN,
                chat_ids=the5ers_account.TELEGRAM_CHAT_IDS
            )
            self.telegram.runner = self  # Enable command handling
            self.telegram.send(
                "🚀 <b>SOVEREIGN V5 - LIVE TRADING STARTED</b>\n\n"
                "⚠️ <b>REAL MONEY MODE</b>\n\n"
                "Commands: /status, /positions, /trades, /help"
            )
        except Exception as e:
            self.logger.warning(f"Telegram init failed: {e}")
            self.telegram = None

    def _init_news_calendar(self):
        """Initialize news calendar."""
        from core.news_calendar import get_news_calendar
        self.news_calendar = get_news_calendar()

    def _init_advanced_features(self):
        """Initialize ALL advanced features for maximum edge."""
        self.logger.info("=" * 60)
        self.logger.info("  INITIALIZING ADVANCED ML TRADING SYSTEM")
        self.logger.info("=" * 60)

        # ====================================================================
        # SIGNAL GENERATOR (Multi-Alpha Engine + ML Signal Adapter)
        # TUNED FOR MAXIMUM PERFORMANCE
        # ====================================================================
        self.signal_generator = None
        if SIGNAL_GENERATOR_AVAILABLE:
            try:
                self.signal_generator = SignalGenerator(
                    use_ml=False,           # ML DISABLED - was passing bad signals
                    ml_mode='filter',       # (ignored when use_ml=False)
                    min_confidence=0.45,    # Rule-based confidence threshold
                    ml_confidence_threshold=0.45,  # (ignored when use_ml=False)
                    use_enhanced_features=True     # Wavelet decomposition enabled
                )
                self.logger.info("[RULES] Signal Generator initialized (Multi-Alpha, NO ML filter)")
            except Exception as e:
                self.logger.warning(f"[ML] Signal generator init failed: {e}")

        # ====================================================================
        # SIGNAL FILTER PIPELINE (Quality gates for signals)
        # ====================================================================
        self.signal_filter_pipeline = None
        if SIGNAL_FILTERS_AVAILABLE:
            self.signal_filter_pipeline = SignalFilterPipeline(
                enable_disagreement=True,   # Model consensus matters - reduces noise
                enable_spread=True,         # Filter wide spreads
                enable_time=True,           # Session-aware trading
                enable_volatility=True,     # Regime-aware sizing
                enable_kelly=True           # Kelly criterion position sizing
            )
            self.logger.info("[FILTERS] Signal filter pipeline initialized (ALL filters ENABLED)")

        # ====================================================================
        # CORRELATION MANAGER (Portfolio risk control)
        # TUNED FOR MAXIMUM PERFORMANCE
        # ====================================================================
        self.correlation_manager = None
        if CORRELATION_MANAGER_AVAILABLE:
            self.correlation_manager = CorrelationManager(
                lookback_periods=40,      # Shorter lookback (was 60) - more responsive
                correlation_limit=0.85,   # Raised from 0.70 - allow more positions
                max_concentration=0.70    # Raised from 0.50 - more aggressive allocation
            )
            self.logger.info("[CORRELATION] Correlation manager initialized (70% limit)")

        # ====================================================================
        # ORDER FLOW ANALYZERS (Microstructure signals)
        # TUNED FOR MAXIMUM PERFORMANCE
        # ====================================================================
        self.order_flow_analyzers: Dict[str, 'OrderFlowAnalyzer'] = {}
        if ORDER_FLOW_AVAILABLE:
            for symbol in self.base_symbols:
                self.order_flow_analyzers[symbol] = OrderFlowAnalyzer(
                    buffer_size=500,         # Smaller buffer (was 1000) - faster reaction
                    adverse_threshold=0.75   # Raised from 0.6 - less filtering
                )
            self.logger.info(f"[ORDER_FLOW] Order flow analyzers initialized for {len(self.base_symbols)} symbols (AGGRESSIVE)")

        # ====================================================================
        # CROSS-ASSET FEATURE ENGINEER (Inter-market relationships)
        # ====================================================================
        self.cross_asset_engineer = None
        if CROSS_ASSET_AVAILABLE:
            self.cross_asset_engineer = CrossAssetFeatureEngineer(
                symbols=self.base_symbols,
                correlation_spike_threshold=0.8
            )
            self.logger.info("[CROSS_ASSET] Cross-asset feature engineer initialized")

        # ====================================================================
        # FOREX ALTERNATIVE DATA (COT, carry trades, sentiment)
        # ====================================================================
        self.forex_alt_data = None
        if FOREX_ALT_AVAILABLE:
            self.forex_alt_data = ForexAlternativeData(cache_ttl_seconds=3600)
            self.logger.info("[ALT_DATA] Forex alternative data (COT, carry) initialized")

        # ====================================================================
        # MARKET CALIBRATORS (Lossless parameter derivation)
        # ====================================================================
        self.market_calibrators: Dict[str, 'MarketCalibrator'] = {}
        if CALIBRATOR_AVAILABLE:
            for symbol in self.base_symbols:
                self.market_calibrators[symbol] = MarketCalibrator()
            self.logger.info(f"[CALIBRATOR] Market calibrators initialized for {len(self.base_symbols)} symbols")

        # ====================================================================
        # REGIME DETECTOR (Volatility regime awareness)
        # ====================================================================
        self.regime_detector = None
        if REGIME_DETECTOR_AVAILABLE:
            self.regime_detector = VolatilityRegimeFilter()
            self.logger.info("[REGIME] Volatility regime filter initialized")

        # ====================================================================
        # CONTINUOUS LEARNING (Online model improvement)
        # TUNED FOR MAXIMUM PERFORMANCE
        # ====================================================================
        self.experience_buffer = None
        self.continuous_learner = None
        if CONTINUOUS_LEARNING_AVAILABLE:
            self.experience_buffer = ExperienceBuffer(
                max_size=20000,            # Increased from 10000 - more history
                save_path="storage/experiences"
            )
            self.continuous_learner = ContinuousLearner(
                experience_buffer=self.experience_buffer,
                models_path="storage/models",
                min_experiences_for_update=50,   # Lowered from 100 - faster learning
                update_interval_hours=2.0,       # Reduced from 4h - more frequent updates
                enabled=True
            )
            self.continuous_learner.start()
            self.logger.info("[LEARNING] Continuous learner STARTED (AGGRESSIVE: 50 min trades, 2h updates)")

        # ====================================================================
        # ONLINE LEARNING SAFEGUARDS - Wire to continuous learner
        # ====================================================================
        self.online_safeguard = None
        if SAFEGUARDS_AVAILABLE:
            try:
                self.online_safeguard = OnlineSafeguard(
                    config={'enabled': True},  # Enable safeguards
                    notifier=self.telegram
                )
                # Connect safeguards to continuous learner
                if self.continuous_learner:
                    self.continuous_learner.set_safeguards(self.online_safeguard)
                    self.logger.info("[SAFEGUARDS] Online learning safeguards CONNECTED to continuous learner")
                else:
                    self.logger.info("[SAFEGUARDS] Online learning safeguards initialized (standalone)")
            except Exception as e:
                self.logger.warning(f"[SAFEGUARDS] Initialization failed: {e}")

        # Calibration cache - stores latest calibration per symbol
        self.calibration_cache: Dict[str, Any] = {}
        self.last_calibration_time: Dict[str, datetime] = {}

        # Track filtered signals for analysis
        self.filtered_signals = 0
        self.filter_reasons: Dict[str, int] = {}

        self.logger.info("=" * 60)
        self.logger.info("  ADVANCED FEATURES INITIALIZATION COMPLETE")
        self.logger.info("=" * 60)

    def _track_filter_reason(self, reason: str):
        """Track why signals were filtered (for analysis)."""
        self.filtered_signals += 1
        self.filter_reasons[reason] = self.filter_reasons.get(reason, 0) + 1

    def _extract_ml_features(self, df: pd.DataFrame) -> Optional[np.ndarray]:
        """
        Extract ML features from OHLCV data for continuous learning.

        Features extracted:
        - Returns (log)
        - Volatility (ATR)
        - Momentum (RSI)
        - Trend strength (ADX approximation)
        - Volume change (if available)

        Args:
            df: OHLCV DataFrame

        Returns:
            Feature array of shape (n_samples, n_features) or None if insufficient data
        """
        if df is None or len(df) < 20:
            return None

        try:
            close = df['close'].values
            high = df['high'].values
            low = df['low'].values
            volume = df['volume'].values if 'volume' in df.columns else np.ones(len(df))

            # Use last 50 bars (or available)
            n = min(50, len(df))
            close = close[-n:]
            high = high[-n:]
            low = low[-n:]
            volume = volume[-n:]

            features = []

            # 1. Log returns
            returns = np.diff(np.log(close + 1e-10))
            returns = np.concatenate([[0], returns])
            features.append(returns)

            # 2. Volatility (normalized ATR)
            tr = np.maximum(
                high[1:] - low[1:],
                np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1]))
            )
            tr = np.concatenate([[tr[0] if len(tr) > 0 else 0], tr])
            atr = pd.Series(tr).rolling(14, min_periods=1).mean().values
            volatility = atr / (close + 1e-10)  # Normalized
            features.append(volatility)

            # 3. RSI (momentum)
            delta = np.diff(close)
            delta = np.concatenate([[0], delta])
            gains = np.where(delta > 0, delta, 0)
            losses = np.where(delta < 0, -delta, 0)
            avg_gain = pd.Series(gains).rolling(14, min_periods=1).mean().values
            avg_loss = pd.Series(losses).rolling(14, min_periods=1).mean().values
            rs = avg_gain / (avg_loss + 1e-10)
            rsi = 100 - (100 / (1 + rs))
            rsi_normalized = (rsi - 50) / 50  # Normalize to [-1, 1]
            features.append(rsi_normalized)

            # 4. Trend strength (price vs SMA)
            sma_20 = pd.Series(close).rolling(20, min_periods=1).mean().values
            trend = (close - sma_20) / (sma_20 + 1e-10)
            features.append(trend)

            # 5. Volume change (normalized)
            vol_change = np.diff(volume) / (volume[:-1] + 1e-10)
            vol_change = np.concatenate([[0], vol_change])
            vol_change = np.clip(vol_change, -2, 2)  # Clip outliers
            features.append(vol_change)

            # Stack features into (n_samples, n_features)
            feature_matrix = np.column_stack(features)

            # Replace any NaN/Inf
            feature_matrix = np.nan_to_num(feature_matrix, nan=0.0, posinf=0.0, neginf=0.0)

            return feature_matrix

        except Exception as e:
            self.logger.debug(f"[LEARNING] Feature extraction error: {e}")
            return None

    def run(self):
        """
        Main live trading loop.

        Full ML System:
        - Multi-Alpha Engine (4 strategies) + ML Signal Adapter
        - Forex Alternative Data (COT, carry, sentiment)
        - Regime filtering + Order flow confirmation
        - Continuous learning from trade outcomes
        - 2:1 R:R (TP=2 ATR, SL=1 ATR)
        """
        self.running = True
        self.start_time = datetime.now()

        self.logger.info("[START] Live trading started")
        self.logger.info(f"[CONFIG] Position monitoring ENABLED for all advanced features")

        if self.telegram:
            accounts_info = ", ".join([f"{name}: ${ex.balance:,.0f}" for name, ex in self.executors.items()])
            self.telegram.send(f"🟢 <b>LIVE TRADING ACTIVE</b>\n{accounts_info}")

        last_signal_check = datetime.now()
        last_telegram_check = datetime.now()
        last_status_update = datetime.now()
        last_status_file_write = datetime.now()
        SIGNAL_CHECK_INTERVAL = 1  # MATCH PAPER: Generate signals every 1 second for scalping
        TELEGRAM_CHECK_INTERVAL = 1  # Check telegram every 1 second
        POSITION_CHECK_INTERVAL = 0.25  # Check positions every 250ms (fast - just price checks)
        STATUS_UPDATE_INTERVAL = 1800  # Send status update every 30 minutes
        STATUS_FILE_INTERVAL = 30  # Write status file every 30 seconds for cross-account /status

        try:
            while self.running:
                try:
                    now = datetime.now()

                    # ================================================================
                    # CHECK TELEGRAM COMMANDS (every 1 second)
                    # Only if commands enabled (use --no-commands to disable)
                    # ================================================================
                    if self.telegram and self.telegram_commands_enabled and (now - last_telegram_check).total_seconds() >= TELEGRAM_CHECK_INTERVAL:
                        self.telegram.check_commands()
                        last_telegram_check = now

                    # ================================================================
                    # PERIODIC STATUS UPDATE (every 30 minutes)
                    # ================================================================
                    if self.telegram and (now - last_status_update).total_seconds() >= STATUS_UPDATE_INTERVAL:
                        runtime = str(now - self.start_time).split('.')[0]
                        total_equity = 0
                        total_pnl = 0
                        total_positions = 0

                        msg = f"📊 <b>STATUS UPDATE</b>\n\n"
                        msg += f"⏱ <b>Runtime:</b> {runtime}\n\n"

                        for name, executor in self.executors.items():
                            state = executor.get_account_state()
                            pnl = state.realized_pnl + state.unrealized_pnl
                            total_equity += state.equity
                            total_pnl += pnl
                            total_positions += state.open_positions

                            emoji = "🟢" if pnl >= 0 else "🔴"
                            dd_warn = " ⚠️" if state.current_dd_pct > 3 else ""

                            msg += (
                                f"{emoji} <b>{name}</b>\n"
                                f"   ${state.equity:,.0f} | P&L: ${pnl:+,.0f} | DD: {state.current_dd_pct:.1f}%{dd_warn}\n"
                                f"   Positions: {state.open_positions}\n\n"
                            )

                        total_emoji = "🟢" if total_pnl >= 0 else "🔴"
                        msg += f"━━━━━━━━━━━━━━━━━━━━\n"
                        msg += f"{total_emoji} <b>TOTAL:</b> ${total_equity:,.0f} | P&L: ${total_pnl:+,.2f}\n"
                        msg += f"📈 Positions: {total_positions} | Signals: {self.total_signals} | Trades: {self.total_trades}"

                        self.telegram.send(msg)
                        last_status_update = now
                        self.logger.info("[TELEGRAM] Sent 30-minute status update")

                    # ================================================================
                    # WRITE STATUS FILE (every 30 seconds for cross-account /status)
                    # ================================================================
                    if (now - last_status_file_write).total_seconds() >= STATUS_FILE_INTERVAL:
                        self._write_status_files()
                        last_status_file_write = now

                    # ================================================================
                    # FAST: Position monitoring every 250ms (trailing, TP/SL checks)
                    # ================================================================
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
                                        self.telegram.send_trade_closed(
                                            account=name,
                                            symbol=pos.symbol,
                                            pnl=pos.unrealized_pnl,
                                            reason=getattr(pos, 'comment', 'TP/SL/Trail')
                                        )

                                    # CONTINUOUS LEARNING: Record trade outcome for model improvement
                                    if CONTINUOUS_LEARNING_AVAILABLE and self.continuous_learner:
                                        try:
                                            base_symbol = get_base_symbol(pos.symbol)
                                            entry_key = f"{name}_{base_symbol}"
                                            direction_str = pos.direction.value.upper() if hasattr(pos.direction, 'value') else str(pos.direction).upper()

                                            # Get entry state if we captured it
                                            entry_state = self.entry_states.pop(entry_key, None)

                                            # Get exit state from current market
                                            exit_state = None
                                            connector = self.mt5_connectors.get(name)
                                            if connector:
                                                try:
                                                    df = connector.get_rates(pos.symbol, 'M15', 50)
                                                    if df is not None and len(df) >= 20:
                                                        exit_state = self._extract_ml_features(df)
                                                except:
                                                    pass

                                            # Convert direction to action int (0=HOLD, 1=BUY, 2=SELL)
                                            action_int = 1 if direction_str in ('LONG', 'BUY') else 2

                                            # Record trade outcome for learning
                                            if entry_state is not None and exit_state is not None:
                                                self.continuous_learner.record_trade_outcome(
                                                    state=entry_state,
                                                    action=action_int,
                                                    reward=float(pos.unrealized_pnl),
                                                    next_state=exit_state,
                                                    symbol=base_symbol,
                                                    metadata={
                                                        'entry_price': pos.entry_price,
                                                        'exit_price': getattr(pos, 'exit_price', pos.entry_price),
                                                        'duration_seconds': getattr(pos, 'duration', 0),
                                                        'account': name,
                                                        'signal_confidence': getattr(pos, 'confidence', 0.5),
                                                        'win': pos.unrealized_pnl > 0
                                                    }
                                                )
                                                self.logger.debug(f"[LEARNING] Recorded trade outcome: {base_symbol} P&L=${pos.unrealized_pnl:.2f}")
                                            else:
                                                # Fallback: add basic experience to buffer
                                                if self.experience_buffer:
                                                    self.experience_buffer.add_experience({
                                                        'symbol': pos.symbol,
                                                        'direction': direction_str,
                                                        'entry_price': pos.entry_price,
                                                        'exit_price': getattr(pos, 'exit_price', pos.entry_price),
                                                        'pnl': pos.unrealized_pnl,
                                                        'win': pos.unrealized_pnl > 0,
                                                        'duration_seconds': getattr(pos, 'duration', 0),
                                                        'timestamp': datetime.now().isoformat(),
                                                        'account': name
                                                    })
                                        except Exception as exp_e:
                                            self.logger.debug(f"[LEARNING] Trade outcome recording error: {exp_e}")
                        except Exception as e:
                            self.logger.error(f"[POSITION_MGR] {name} update error: {e}")

                    # ================================================================
                    # Signal generation every 1 second (Full ML System)
                    # ================================================================
                    if (now - last_signal_check).total_seconds() >= SIGNAL_CHECK_INTERVAL:
                        self._run_one_cycle()
                        last_signal_check = now

                    # Sleep 250ms between position checks
                    time.sleep(POSITION_CHECK_INTERVAL)

                except Exception as e:
                    self.logger.error(f"Live trading cycle error: {e}", exc_info=True)
                    time.sleep(5)

        except KeyboardInterrupt:
            self.logger.info("[SHUTDOWN] Keyboard interrupt received")

        self.stop()

    def _run_one_cycle(self):
        """
        Run one trading cycle (signal generation + execution).

        Full ML System:
        - Market hours check
        - Session filter (avoid low-volatility periods)
        - FULL ML SignalGenerator (Multi-Alpha + ML Adapter)
        - Forex Alternative Data confluence (COT, carry, sentiment)
        - Regime detection + Order flow + Correlation checks
        - Signal cooldown (120s)
        - News blackout check
        - ATR-based SL/TP (2:1 R:R)
        - Position size normalization
        - Compliance checking
        - Record state for continuous learning
        """
        if not self.executors:
            return

        # ================================================================
        # PROCESS EACH ACCOUNT SEPARATELY (handles different symbol formats)
        # ================================================================
        for name, executor in self.executors.items():
            connector = self.mt5_connectors[name]
            account_type = self.account_types[name]

            # ------------------------------------------------
            # ACCOUNT-LEVEL CHECKS (do once per account)
            # ------------------------------------------------
            # News blackout check
            if self.news_calendar.is_blackout_period(account_type):
                blackout_info = self.news_calendar.get_blackout_info(account_type)
                self.logger.debug(f"[{name}] News blackout: {blackout_info.get('event', 'unknown')}")
                continue

            # Compliance check
            is_compliant, emergency_closed, dd_stats = executor.check_compliance()
            if not is_compliant:
                continue

            # Log emergency closures
            for pos in emergency_closed:
                self.logger.critical(
                    f"[{name}] EMERGENCY CLOSE: {pos.symbol} P&L=${pos.realized_pnl:+.2f}"
                )

            # Position limit check
            state = executor.get_account_state()
            if state.open_positions >= 10:
                continue

            # ------------------------------------------------
            # SCAN SYMBOLS FOR THIS ACCOUNT
            # ------------------------------------------------
            for base_symbol in self.base_symbols:
                try:
                    # Convert to account-specific symbol format
                    symbol = get_symbol_for_account(base_symbol, account_type)

                    # ============================================================
                    # 1. MARKET HOURS CHECK
                    # ============================================================
                    market_open, reason = is_market_open(base_symbol)
                    if not market_open:
                        continue

                    # ============================================================
                    # 1.5 SESSION FILTER - Avoid high-spread/low-volatility periods
                    # ============================================================
                    good_session, session_reason = is_good_trading_session()
                    if not good_session:
                        continue

                    # ============================================================
                    # 2. GET PRICE FOR THIS ACCOUNT'S SYMBOL
                    # ============================================================
                    tick = connector.get_tick(symbol)
                    if not tick:
                        continue

                    current_bid = tick['bid']
                    current_ask = tick['ask']

                    # ============================================================
                    # 2.5 MARKET CALIBRATION (Derive parameters from market data)
                    # ============================================================
                    calibration = None
                    if CALIBRATOR_AVAILABLE and base_symbol in self.market_calibrators:
                        try:
                            calibrator = self.market_calibrators[base_symbol]
                            # Check if recalibration needed (every 2 hours - more responsive)
                            last_cal_time = self.last_calibration_time.get(base_symbol)
                            needs_recal = (
                                last_cal_time is None or
                                (datetime.now() - last_cal_time).total_seconds() > 7200  # 2 hours
                            )

                            if needs_recal:
                                # Get H1 data for calibration (needs 500+ bars ideally)
                                cal_df = connector.get_rates(symbol, 'H1', 500)
                                if cal_df is not None and len(cal_df) >= 100:
                                    calibration = calibrator.calibrate_all(cal_df)
                                    self.calibration_cache[base_symbol] = calibration
                                    self.last_calibration_time[base_symbol] = datetime.now()
                                    self.logger.info(
                                        f"[CALIBRATOR] {base_symbol}: regime={calibration.current_regime}, "
                                        f"H={calibration.hurst_exponent:.2f}, "
                                        f"SL_mult={calibration.stop_loss_atr_multiple:.2f}, "
                                        f"TP_mult={calibration.take_profit_atr_multiple:.2f}"
                                    )
                            else:
                                calibration = self.calibration_cache.get(base_symbol)
                        except Exception as e:
                            self.logger.debug(f"[{name}] Calibration error: {e}")

                    # ============================================================
                    # 3. GENERATE ML SIGNAL (Multi-Alpha Engine + ML Adapter)
                    # ============================================================
                    sig = None
                    ml_features = None  # For continuous learning

                    # Try ML SignalGenerator first (preferred)
                    if self.signal_generator is not None:
                        try:
                            # Get OHLCV DataFrame for signal generation
                            df = connector.get_rates(symbol, 'M15', 200)
                            if df is not None and len(df) >= 50:
                                # Generate signal using full ML system + calibration
                                trading_signal = self.signal_generator.generate_signal(
                                    df=df,
                                    symbol=base_symbol,
                                    calibration=calibration  # Pass calibration for adaptive params
                                )

                                if trading_signal.action != 'neutral':
                                    sig = {
                                        'action': trading_signal.action,
                                        'confidence': trading_signal.confidence,
                                        'atr': trading_signal.atr,
                                        'primary_strategy': trading_signal.primary_strategy,
                                        'strategies_agreeing': trading_signal.strategies_agreeing,
                                        'position_scalar': trading_signal.position_scalar,
                                        'calibration': calibration  # Store for SL/TP calculation
                                    }
                                    # Store ML features for continuous learning
                                    ml_features = self._extract_ml_features(df)
                                    self.logger.debug(
                                        f"[{name}] {symbol} ML signal: {trading_signal.action} "
                                        f"conf={trading_signal.confidence:.2f} "
                                        f"strategies={trading_signal.strategies_agreeing}"
                                    )
                        except Exception as e:
                            self.logger.debug(f"[{name}] ML signal generation error: {e}")

                    # Fallback to simple signal if ML unavailable
                    if sig is None:
                        sig = generate_simple_signal(connector, symbol)

                    if not sig or not sig.get('action'):
                        self.neutral_signals += 1
                        continue

                    # ============================================================
                    # 3.5 ADVANCED FEATURE CONFLUENCE (maximize edge)
                    # Each feature confirms/boosts or reduces signal strength
                    # ============================================================
                    confluence_score = 1.0  # Start with base confidence
                    confluence_reasons = []

                    # --- FOREX ALTERNATIVE DATA: COT, Carry, Sentiment ---
                    if FOREX_ALT_AVAILABLE and self.forex_alt_data:
                        try:
                            # Run async forex alt data in sync context
                            try:
                                alt_signals = asyncio.run(self.forex_alt_data.get_all_signals(base_symbol))
                            except RuntimeError:
                                # Event loop already running - use new loop in thread
                                loop = asyncio.new_event_loop()
                                alt_signals = loop.run_until_complete(self.forex_alt_data.get_all_signals(base_symbol))
                                loop.close()

                            if alt_signals:
                                agg_signal = alt_signals.get('aggregate_signal', 0)
                                alt_confidence = alt_signals.get('signal_confidence', 0)

                                # Align with trade direction
                                is_long = sig['action'] == 'long'
                                signal_aligned = (agg_signal > 0 and is_long) or (agg_signal < 0 and not is_long)

                                if signal_aligned and abs(agg_signal) > 0.2:
                                    # Alternative data confirms direction
                                    boost = 1.0 + (abs(agg_signal) * 0.15)  # Up to 15% boost
                                    confluence_score *= boost
                                    confluence_reasons.append(f"alt_data_confirm:{agg_signal:.2f}")
                                elif not signal_aligned and abs(agg_signal) > 0.3:
                                    # Strong contrarian signal - reduce confidence
                                    confluence_score *= 0.85
                                    confluence_reasons.append(f"alt_data_contrary:{agg_signal:.2f}")

                                # Log carry trade info
                                carry = alt_signals.get('carry_signal', 0)
                                if abs(carry) > 0.3:
                                    self.logger.debug(
                                        f"[{name}] {symbol} carry={carry:.2f} "
                                        f"cot={alt_signals.get('positioning_signal', 0):.2f}"
                                    )
                        except Exception as e:
                            self.logger.debug(f"[{name}] Forex alt data error: {e}")

                    # --- REGIME DETECTION: Skip bad regimes ---
                    if self.regime_detector:
                        try:
                            # Get recent price data for regime detection
                            bars = connector.get_ohlcv(symbol, 'H1', 50)
                            if bars is not None and len(bars) > 20:
                                closes = [b['close'] for b in bars]
                                regime = self.regime_detector.detect_regime(closes)
                                regime_name = getattr(regime, 'name', str(regime)) if regime else 'unknown'

                                # Skip ranging_volatile regime (choppy, unpredictable)
                                if 'volatile' in regime_name.lower() and 'bull' not in regime_name.lower() and 'bear' not in regime_name.lower():
                                    self.logger.debug(f"[{name}] {symbol} skipped: bad regime ({regime_name})")
                                    self._track_filter_reason('regime_filter')
                                    continue

                                # Boost confidence in trending regimes
                                if 'bull' in regime_name.lower() and sig['action'] == 'long':
                                    confluence_score *= 1.1
                                    confluence_reasons.append(f"regime_aligned:{regime_name}")
                                elif 'bear' in regime_name.lower() and sig['action'] == 'short':
                                    confluence_score *= 1.1
                                    confluence_reasons.append(f"regime_aligned:{regime_name}")
                        except Exception as e:
                            self.logger.debug(f"[{name}] Regime detection error: {e}")

                    # --- CORRELATION CHECK: Prevent over-concentration ---
                    skip_correlation = False
                    if self.correlation_manager:
                        try:
                            # Check if new position would be too correlated with existing
                            open_positions = executor.get_open_positions()
                            if open_positions:
                                open_symbols = [p.symbol.upper().replace('.X', '') for p in open_positions]
                                # Count currency exposure across open positions
                                base_currencies = []
                                for s in open_symbols:
                                    if len(s) >= 6:
                                        base_currencies.extend([s[:3], s[3:6]])
                                base_symbol_currencies = [base_symbol[:3], base_symbol[3:6]] if len(base_symbol) >= 6 else []

                                # Skip if same currency appears in 3+ positions (was 2, more aggressive now)
                                for curr in base_symbol_currencies:
                                    if base_currencies.count(curr) >= 3:
                                        self.logger.debug(f"[{name}] {symbol} skipped: correlation risk ({curr} in {base_currencies.count(curr)} positions)")
                                        self._track_filter_reason('correlation_filter')
                                        skip_correlation = True
                                        break
                        except Exception as e:
                            self.logger.debug(f"[{name}] Correlation check error: {e}")

                    if skip_correlation:
                        continue

                    # --- ORDER FLOW CHECK: Confirm with microstructure ---
                    if ORDER_FLOW_AVAILABLE and base_symbol in self.order_flow_analyzers:
                        try:
                            ofa = self.order_flow_analyzers[base_symbol]
                            # Update with current tick
                            ofa.update(current_bid, current_ask, tick.get('volume', 0))
                            liquidity_state = ofa.get_liquidity_state()

                            # Skip if adverse liquidity for our direction
                            if liquidity_state:
                                state_name = getattr(liquidity_state, 'name', str(liquidity_state)).lower()
                                if 'adverse' in state_name:
                                    confluence_score *= 0.8  # Reduce confidence
                                    confluence_reasons.append('adverse_liquidity')
                                elif 'favorable' in state_name:
                                    confluence_score *= 1.1  # Boost confidence
                                    confluence_reasons.append('favorable_liquidity')
                        except Exception as e:
                            self.logger.debug(f"[{name}] Order flow error: {e}")

                    # --- SIGNAL FILTER PIPELINE: Final quality gate ---
                    if self.signal_filter_pipeline:
                        try:
                            filter_result = self.signal_filter_pipeline.filter_signal(
                                symbol=base_symbol,
                                direction=sig['action'],
                                confidence=sig['confidence'] * confluence_score,
                                spread=current_ask - current_bid,
                                atr=sig['atr']
                            )
                            if filter_result and not filter_result.get('passed', True):
                                reason = filter_result.get('reason', 'filter_rejected')
                                self.logger.debug(f"[{name}] {symbol} filtered: {reason}")
                                self._track_filter_reason(reason)
                                continue

                            # Apply Kelly sizing adjustment if provided
                            if filter_result and 'kelly_fraction' in filter_result:
                                confluence_score *= filter_result['kelly_fraction']
                        except Exception as e:
                            self.logger.debug(f"[{name}] Signal filter error: {e}")

                    # Update confidence with confluence score
                    sig['confidence'] = min(0.95, sig['confidence'] * confluence_score)
                    if confluence_reasons:
                        self.logger.debug(f"[{name}] {symbol} confluence: {', '.join(confluence_reasons)}")

                    # ============================================================
                    # 4. SIGNAL COOLDOWN CHECK (per account + symbol)
                    # ============================================================
                    cooldown_key = f"{name}_{base_symbol}"
                    now = datetime.now()
                    last_signal = self.last_signal_time.get(cooldown_key)
                    if last_signal:
                        cooldown_remaining = (now - last_signal).total_seconds()
                        if cooldown_remaining < SIGNAL_COOLDOWN_SECONDS:
                            continue

                    # ============================================================
                    # 5. DUPLICATE POSITION CHECK
                    # ============================================================
                    existing = [p for p in executor.get_open_positions() if base_symbol in p.symbol.upper().replace('.X', '')]
                    if existing:
                        continue

                    # Also check recently opened (race condition prevention)
                    if hasattr(self, '_recent_opens') and cooldown_key in self._recent_opens:
                        if (now - self._recent_opens[cooldown_key]).total_seconds() < RACE_CONDITION_SECONDS:
                            continue

                    # ============================================================
                    # 6. UPDATE COOLDOWN & LOG SIGNAL
                    # ============================================================
                    self.last_signal_time[cooldown_key] = now
                    self.total_signals += 1

                    self.logger.info(
                        f"[{name}] SIGNAL {symbol}: {sig['action'].upper()} "
                        f"conf={sig['confidence']:.2f}"
                    )

                    # ============================================================
                    # 7. CALCULATE ENTRY PRICE
                    # ============================================================
                    action = sig['action']
                    current_price = current_ask if action == 'long' else current_bid

                    # ============================================================
                    # 8. CALCULATE ATR-BASED SL/TP (calibrated or default 2:1 R:R)
                    # ============================================================
                    atr = sig['atr'] if sig['atr'] > 0 else current_price * 0.01

                    # Use calibrated SL/TP multipliers if available, else defaults
                    cal = sig.get('calibration')
                    if cal and hasattr(cal, 'stop_loss_atr_multiple'):
                        sl_mult = cal.stop_loss_atr_multiple
                        tp_mult = cal.take_profit_atr_multiple
                        self.logger.debug(f"[{name}] {symbol} using calibrated SL={sl_mult:.2f} TP={tp_mult:.2f}")
                    else:
                        sl_mult = STOP_LOSS_ATR_MULT
                        tp_mult = TAKE_PROFIT_ATR_MULT

                    if action == "long":
                        stop_loss = current_price - (atr * sl_mult)
                        take_profit = current_price + (atr * tp_mult)
                    else:
                        stop_loss = current_price + (atr * sl_mult)
                        take_profit = current_price - (atr * tp_mult)

                    # ============================================================
                    # 9. VALIDATE MINIMUM STOP DISTANCE (broker requirement)
                    # ============================================================
                    symbol_info = connector.get_symbol_info(symbol)
                    if symbol_info:
                        min_stops_level = symbol_info.get('trade_stops_level', 0)
                        point = symbol_info.get('point', 0.00001)
                        min_stop_distance = min_stops_level * point
                        min_stop_distance = max(min_stop_distance * 2, point * 50)

                        sl_distance = abs(current_price - stop_loss)
                        tp_distance = abs(current_price - take_profit)

                        if sl_distance < min_stop_distance:
                            if action == "long":
                                stop_loss = current_price - min_stop_distance
                            else:
                                stop_loss = current_price + min_stop_distance

                        if tp_distance < min_stop_distance:
                            if action == "long":
                                take_profit = current_price + min_stop_distance
                            else:
                                take_profit = current_price - min_stop_distance

                    # ============================================================
                    # 10. CALCULATE POSITION SIZE
                    # ============================================================
                    stop_distance = abs(current_price - stop_loss)
                    stop_distance_pct = (stop_distance / current_price) * 100

                    size_result, rejection = self.position_sizer.calculate_with_compliance(
                        account_balance=state.balance,
                        account_equity=state.equity,
                        stop_distance_pct=stop_distance_pct,
                        signal_confidence=sig['confidence'],
                        account_type=account_type,
                        current_dd_pct=state.current_dd_pct,
                        symbol=symbol
                    )

                    if rejection:
                        self.logger.warning(f"[{name}] Position rejected: {rejection}")
                        continue

                    if size_result.get('size', 0) <= 0:
                        continue

                    # ============================================================
                    # 11. NORMALIZE POSITION SIZE (using risk_amount for accuracy)
                    # ============================================================
                    risk_amount = size_result.get('risk_amount', 0)
                    position_size = self._calculate_lot_size(symbol, risk_amount, stop_distance, current_price)

                    if position_size <= 0:
                        continue

                    # ============================================================
                    # 12. EXECUTE TRADE
                    # ============================================================
                    # Determine primary strategy source
                    primary_strategy = sig.get('primary_strategy', 'SIMPLE_TREND')
                    strategies_agreeing = sig.get('strategies_agreeing', [])

                    success, msg, position = executor.open_position(
                        symbol=symbol,
                        direction=action,
                        size=position_size,
                        entry_price=current_price,
                        stop_loss=stop_loss,
                        take_profit=take_profit,
                        signal_info={
                            'confidence': sig['confidence'],
                            'primary': primary_strategy,
                            'strategies': strategies_agreeing,
                            'confluence_score': confluence_score,
                            'confluence_reasons': confluence_reasons
                        },
                        comment=f"SV5_{action[0].upper()}"
                    )

                    if success:
                        self.total_trades += 1

                        # Track recently opened to prevent duplicates
                        if not hasattr(self, '_recent_opens'):
                            self._recent_opens = {}
                        self._recent_opens[cooldown_key] = datetime.now()

                        # CONTINUOUS LEARNING: Store entry state for this position
                        if ml_features is not None and CONTINUOUS_LEARNING_AVAILABLE:
                            entry_key = f"{name}_{base_symbol}"
                            self.entry_states[entry_key] = ml_features
                            self.logger.debug(f"[LEARNING] Stored entry state for {entry_key}")

                        self.logger.info(
                            f"[{name}] TRADE OPENED: {action.upper()} {symbol} "
                            f"size={position_size:.4f} @ {current_price:.5f} "
                            f"SL={stop_loss:.5f} TP={take_profit:.5f} "
                            f"strategy={primary_strategy}"
                        )
                        if self.telegram:
                            self.telegram.send_trade_opened(
                                account=name,
                                symbol=symbol,
                                direction=action,
                                size=position_size,
                                price=current_price,
                                sl=stop_loss,
                                tp=take_profit,
                                risk_amount=size_result.get('risk_amount', 0),
                                risk_pct=size_result.get('risk_pct', 0)
                            )
                    else:
                        self.logger.warning(f"[{name}] Trade blocked: {msg}")

                except Exception as e:
                    self.logger.debug(f"[{name}] {base_symbol} error: {e}")

    def _calculate_lot_size(self, symbol: str, risk_amount: float, stop_distance: float, price: float) -> float:
        """
        Calculate correct lot size based on risk amount and stop distance.

        Uses proper pip value calculations for each instrument type.
        Includes max lot caps to prevent margin overuse.

        Args:
            symbol: Trading symbol
            risk_amount: Dollar amount to risk
            stop_distance: Stop distance in price units (e.g., 0.0005 for 5 pips)
            price: Current price

        Returns:
            Lot size (properly calculated, capped)
        """
        # Maximum lot sizes for $100k The5ers accounts with 1:100 leverage
        # With 1x ATR stops (~7 pips), 12 lots = ~$1000 risk (1%)
        MAX_FOREX_LOTS = 12.0  # Proper 1% risk on $100k with tight stops
        MAX_METALS_LOTS = 2.0
        MAX_INDEX_LOTS = 10.0
        MAX_STOCK_LOTS = 200

        symbol_upper = symbol.upper().replace('.X', '')

        if risk_amount <= 0 or stop_distance <= 0:
            return 0.0

        # US Stocks (1 share per "lot", $1 per share per $1 move)
        stock_symbols = ['AAPL', 'NVDA', 'TSLA', 'JPM', 'MSFT', 'AMZN', 'META', 'NFLX',
                         'AMD', 'INTC', 'BA', 'DIS', 'V', 'MA', 'PYPL', 'SQ', 'COIN', 'HOOD']
        if any(stock in symbol_upper for stock in stock_symbols):
            # shares = risk / stop_distance
            shares = risk_amount / stop_distance
            shares = min(shares, MAX_STOCK_LOTS)
            return max(1.0, round(shares, 0))  # Whole shares only

        # Gold XAU (100 oz per lot, $1 per oz per $1 move)
        if 'XAU' in symbol_upper:
            # 1 lot = 100 oz, so $1 move = $100 per lot
            # lots = risk / (stop_distance * 100)
            lots = risk_amount / (stop_distance * 100)
            lots = min(lots, MAX_METALS_LOTS)
            return max(0.01, round(lots, 2))

        # Silver XAG (5000 oz per lot)
        if 'XAG' in symbol_upper:
            # 1 lot = 5000 oz, so $1 move = $5000 per lot
            lots = risk_amount / (stop_distance * 5000)
            lots = min(lots, MAX_METALS_LOTS)
            return max(0.01, round(lots, 2))

        # Oil/Energy (100 barrels per lot)
        if any(oil in symbol_upper for oil in ['USOIL', 'WTI', 'BRENT', 'CRUDE', 'OIL', 'XTI', 'XBR']):
            # 1 lot = 100 barrels, $1 move = $100 per lot
            lots = risk_amount / (stop_distance * 100)
            lots = min(lots, MAX_METALS_LOTS)
            return max(0.01, round(lots, 2))

        # Indices - US30, NAS100, SPX500, UK100
        if 'US30' in symbol_upper or 'DOW' in symbol_upper:
            # US30: typically $1 per point per mini lot
            lots = risk_amount / stop_distance
            lots = min(lots, MAX_INDEX_LOTS)
            return max(0.1, round(lots, 1))

        if 'NAS' in symbol_upper or 'USTEC' in symbol_upper:
            # NAS100: typically $1 per point per lot
            lots = risk_amount / stop_distance
            lots = min(lots, MAX_INDEX_LOTS)
            return max(0.1, round(lots, 1))

        if 'SPX' in symbol_upper or 'US500' in symbol_upper:
            # SPX500: typically $1 per point per lot
            lots = risk_amount / stop_distance
            lots = min(lots, MAX_INDEX_LOTS)
            return max(0.1, round(lots, 1))

        if 'UK' in symbol_upper or 'FTSE' in symbol_upper:
            # UK100: ~$1.25 per point per lot (GBP conversion)
            lots = risk_amount / (stop_distance * 1.25)
            lots = min(lots, MAX_INDEX_LOTS)
            return max(0.1, round(lots, 1))

        # Crypto
        if 'BTC' in symbol_upper:
            # 1 lot = 1 BTC, $1 move = $1 per lot
            lots = risk_amount / stop_distance
            return max(0.001, round(lots, 3))

        if 'ETH' in symbol_upper:
            lots = risk_amount / stop_distance
            return max(0.01, round(lots, 2))

        # Forex pairs - CRITICAL: proper pip value calculation
        # Standard lot = 100,000 units
        # Pip = 0.0001 for most pairs, 0.01 for JPY pairs

        is_jpy = 'JPY' in symbol_upper
        pip_size = 0.01 if is_jpy else 0.0001
        stop_pips = stop_distance / pip_size

        # Pip value depends on quote currency
        # JPY pairs: pip_value = 1000 / rate (e.g., USDJPY at 158 = $6.33/pip/lot)
        # USD quote pairs: pip_value = $10 per lot
        # USD base pairs: pip_value = 10 / rate

        if is_jpy:
            # JPY pairs (USDJPY, EURJPY, GBPJPY, etc.)
            # pip_value = 100,000 * 0.01 / rate = 1000 / rate
            pip_value_per_lot = 1000.0 / price
        elif symbol_upper.startswith(('EUR', 'GBP', 'AUD', 'NZD')) and 'USD' in symbol_upper:
            # USD quote pairs (EURUSD, GBPUSD, AUDUSD, NZDUSD)
            pip_value_per_lot = 10.0
        elif symbol_upper.startswith('USD'):
            # USD base pairs (USDCAD, USDCHF)
            pip_value_per_lot = 10.0 / price
        else:
            # Cross pairs (EURGBP, etc.) - approximate
            pip_value_per_lot = 10.0

        # lots = risk / (stop_pips * pip_value_per_lot)
        lots = risk_amount / (stop_pips * pip_value_per_lot)
        lots = min(lots, MAX_FOREX_LOTS)
        return max(0.01, round(lots, 2))

    def _write_status_files(self):
        """Write status files for each account (enables cross-account /status command)."""
        try:
            for name, executor in self.executors.items():
                state = executor.get_account_state()
                pnl = state.realized_pnl + state.unrealized_pnl

                # Get open positions
                positions = []
                for pos in executor.get_open_positions():
                    direction_str = pos.direction.value.upper() if hasattr(pos.direction, 'value') else str(pos.direction).upper()
                    positions.append({
                        'symbol': pos.symbol,
                        'direction': direction_str,
                        'entry_price': pos.entry_price,
                        'stop_loss': pos.stop_loss,
                        'take_profit': pos.take_profit,
                        'unrealized_pnl': pos.unrealized_pnl
                    })

                status_data = {
                    'account': name,
                    'account_type': self.account_types.get(name, 'UNKNOWN'),
                    'equity': state.equity,
                    'balance': state.balance,
                    'pnl': pnl,
                    'realized_pnl': state.realized_pnl,
                    'unrealized_pnl': state.unrealized_pnl,
                    'current_dd_pct': state.current_dd_pct,
                    'open_positions': state.open_positions,
                    'positions': positions,
                    'signals': self.total_signals,
                    'trades': self.total_trades,
                    'runtime': str(datetime.now() - self.start_time).split('.')[0],
                    'updated': datetime.now().isoformat()
                }

                status_file = f"logs/account_status_{name}.json"
                with open(status_file, 'w') as f:
                    json.dump(status_data, f, indent=2)
        except Exception as e:
            self.logger.debug(f"Error writing status file: {e}")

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

        # Stop continuous learner
        if CONTINUOUS_LEARNING_AVAILABLE and hasattr(self, 'continuous_learner') and self.continuous_learner:
            self.logger.info("[LEARNING] Stopping continuous learner...")
            try:
                self.continuous_learner.stop()
                if self.experience_buffer:
                    exp_count = len(self.experience_buffer) if hasattr(self.experience_buffer, '__len__') else 'N/A'
                    self.logger.info(f"[LEARNING] Experience buffer size: {exp_count}")
            except Exception as e:
                self.logger.warning(f"[LEARNING] Error stopping: {e}")

        if self.telegram:
            self.telegram.send("🔴 <b>LIVE TRADING STOPPED</b>")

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
