"""
Signal Logger for XGBoost Training Data Collection

Logs every mean reversion signal at entry with all features needed for
XGBoost model training. Captures outcome when trade closes.

CSV Format:
timestamp, symbol, direction, rsi, zscore, spread_pct, atr_pct, hour_est,
day_of_week, session, ema20_distance_pct, ema50_distance_pct, volume_ratio,
momentum_10, entry_price, sl_price, tp_price, outcome

Outcome values: TP (take profit hit), SL (stop loss hit), TIMEOUT (manual close)
"""

import os
import csv
import threading
from datetime import datetime
from typing import Optional, Dict, Any
from pathlib import Path

import pytz


class SignalLogger:
    """
    CSV logger for signal data collection.

    Thread-safe append-mode logging for XGBoost training data.
    """

    # CSV columns
    COLUMNS = [
        'timestamp',
        'symbol',
        'direction',
        'rsi',
        'zscore',
        'spread_pct',
        'atr_pct',
        'hour_est',
        'day_of_week',
        'session',
        'ema20_distance_pct',
        'ema50_distance_pct',
        'volume_ratio',
        'momentum_10',
        'entry_price',
        'sl_price',
        'tp_price',
        'outcome',
        'trade_id'
    ]

    def __init__(self, log_path: str = "logs/signal_data.csv"):
        """
        Initialize signal logger.

        Args:
            log_path: Path to CSV file (created if doesn't exist)
        """
        self.log_path = Path(log_path)
        self.lock = threading.Lock()
        self.est_tz = pytz.timezone('America/New_York')

        # Track open trades for outcome updates
        self._open_trades: Dict[str, Dict[str, Any]] = {}

        # Ensure directory exists
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

        # Create file with headers if doesn't exist
        if not self.log_path.exists():
            self._write_headers()

    def _write_headers(self):
        """Write CSV headers."""
        with open(self.log_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(self.COLUMNS)

    def _get_session(self, hour_est: int) -> str:
        """Determine trading session from EST hour."""
        if 23 <= hour_est or hour_est < 4:
            return "asian"
        elif 4 <= hour_est < 8:
            return "london"
        elif 8 <= hour_est < 12:
            return "ny_morning"
        elif 12 <= hour_est < 17:
            return "ny_afternoon"
        else:
            return "evening"

    def log_entry(
        self,
        symbol: str,
        direction: float,
        rsi: float,
        zscore: float,
        spread_pct: float,
        atr_pct: float,
        ema20_distance_pct: float,
        ema50_distance_pct: float,
        volume_ratio: float,
        momentum_10: float,
        entry_price: float,
        sl_price: float,
        tp_price: float,
        trade_id: str
    ) -> None:
        """
        Log signal entry with all features.

        Args:
            symbol: Trading pair
            direction: Signal direction (-1.0 to 1.0)
            rsi: RSI value (0-100)
            zscore: Z-score of price vs mean
            spread_pct: Spread as % of TP distance
            atr_pct: ATR as % of price
            ema20_distance_pct: Distance from EMA20 as %
            ema50_distance_pct: Distance from EMA50 as %
            volume_ratio: Current volume / 20-bar avg
            momentum_10: 10-bar momentum %
            entry_price: Entry price
            sl_price: Stop loss price
            tp_price: Take profit price
            trade_id: Unique trade identifier
        """
        now = datetime.now(self.est_tz)
        hour_est = now.hour
        day_of_week = now.strftime('%A')
        session = self._get_session(hour_est)

        row = {
            'timestamp': now.isoformat(),
            'symbol': symbol,
            'direction': round(direction, 4),
            'rsi': round(rsi, 2),
            'zscore': round(zscore, 4),
            'spread_pct': round(spread_pct, 4),
            'atr_pct': round(atr_pct, 4),
            'hour_est': hour_est,
            'day_of_week': day_of_week,
            'session': session,
            'ema20_distance_pct': round(ema20_distance_pct, 4),
            'ema50_distance_pct': round(ema50_distance_pct, 4),
            'volume_ratio': round(volume_ratio, 4),
            'momentum_10': round(momentum_10, 4),
            'entry_price': round(entry_price, 5),
            'sl_price': round(sl_price, 5),
            'tp_price': round(tp_price, 5),
            'outcome': '',  # Filled when trade closes
            'trade_id': trade_id
        }

        # Store for outcome update
        with self.lock:
            self._open_trades[trade_id] = row

        # Write to CSV
        self._append_row(row)

    def log_outcome(self, trade_id: str, outcome: str) -> bool:
        """
        Update trade outcome when closed.

        Args:
            trade_id: Trade identifier
            outcome: 'TP', 'SL', or 'TIMEOUT'

        Returns:
            True if trade found and updated
        """
        with self.lock:
            if trade_id not in self._open_trades:
                return False

            # Remove from open trades
            trade_data = self._open_trades.pop(trade_id)

        # Rewrite the row with outcome - for simplicity, append a new row
        # In production, you'd want to update in place or use a database
        trade_data['outcome'] = outcome
        trade_data['timestamp'] = trade_data['timestamp'] + f" [CLOSED:{outcome}]"

        self._append_row(trade_data)
        return True

    def _append_row(self, row: Dict[str, Any]) -> None:
        """Append row to CSV file."""
        with self.lock:
            with open(self.log_path, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self.COLUMNS)
                writer.writerow(row)

    def get_stats(self) -> Dict[str, Any]:
        """Get logging statistics."""
        with self.lock:
            open_count = len(self._open_trades)

        # Count rows in file
        total_rows = 0
        if self.log_path.exists():
            with open(self.log_path, 'r') as f:
                total_rows = sum(1 for _ in f) - 1  # Subtract header

        return {
            'log_path': str(self.log_path),
            'total_entries': total_rows,
            'open_trades': open_count
        }


# Global instance for easy access
_signal_logger: Optional[SignalLogger] = None


def get_signal_logger() -> SignalLogger:
    """Get or create global signal logger instance."""
    global _signal_logger
    if _signal_logger is None:
        _signal_logger = SignalLogger()
    return _signal_logger
