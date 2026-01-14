#!/usr/bin/env python3
"""
Debug script to analyze ML model predictions in real-time.

Runs paper trading with ML debug mode enabled, showing:
- Feature normalization statistics
- Individual model predictions (HireVAE, Mamba, DT, MetaLearner)
- Confidence scores and agreement values
- Rejection reasons for each signal

Usage:
    python scripts/debug_ml_signals.py [--duration SECONDS]

Example:
    python scripts/debug_ml_signals.py --duration 120  # Run for 2 minutes
"""

import argparse
import os
import sys
import time
import signal as sig

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Enable debug mode via environment variable
os.environ['DEBUG_ML_PREDICTIONS'] = '1'

# Fix Windows console Unicode encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

from signals.ml_signal_adapter import MLSignalAdapter
from signals.generator import SignalGenerator
from data.paper_fetcher import PaperDataFetcher
import pandas as pd
import numpy as np

# Global flag for graceful shutdown
running = True

def signal_handler(signum, frame):
    global running
    print("\n\n[DEBUG] Received shutdown signal, printing summary...")
    running = False

def main():
    parser = argparse.ArgumentParser(description="Debug ML signal predictions")
    parser.add_argument('--duration', type=int, default=120, help='Duration in seconds (default: 120)')
    parser.add_argument('--symbols', type=str, default='XAUUSD,EURUSD,NAS100', help='Comma-separated symbols')
    args = parser.parse_args()

    # Set up graceful shutdown
    sig.signal(sig.SIGINT, signal_handler)
    if hasattr(sig, 'SIGTERM'):
        sig.signal(sig.SIGTERM, signal_handler)

    print("=" * 60)
    print("ML SIGNAL DEBUG MODE")
    print("=" * 60)
    print(f"Duration: {args.duration} seconds")
    print(f"Symbols: {args.symbols}")
    print("=" * 60)

    # Initialize components
    print("\n[1/3] Initializing ML Signal Adapter...")
    ml_adapter = MLSignalAdapter(mode='filter', confidence_threshold=0.35)

    if not ml_adapter.is_ready():
        print("[ERROR] ML models not loaded! Check models/ folder.")
        print("\nModel status:")
        status = ml_adapter.get_model_status()
        for key, value in status.items():
            print(f"  {key}: {value}")
        return 1

    # Enable debug mode explicitly
    ml_adapter.enable_debug(True)

    print("\n[2/3] Initializing Signal Generator...")
    signal_gen = SignalGenerator(min_confidence=0.30)

    # Get the ml_adapter from signal generator and enable debug there too
    if signal_gen.ml_adapter is not None:
        signal_gen.ml_adapter.enable_debug(True)
        print("[OK] Signal Generator ML adapter debug enabled")

    print("\n[3/3] Initializing Data Fetcher...")
    data_fetcher = PaperDataFetcher()

    symbols = [s.strip() for s in args.symbols.split(',')]

    print("\n" + "=" * 60)
    print("Starting ML prediction monitoring...")
    print("Press Ctrl+C to stop and get summary")
    print("=" * 60 + "\n")

    start_time = time.time()
    signal_count = 0

    while running and (time.time() - start_time) < args.duration:
        for symbol in symbols:
            if not running:
                break

            try:
                # Fetch data
                df = data_fetcher.fetch(symbol)

                if df is None or len(df) < 60:
                    continue

                # Generate signal - this triggers ML prediction internally
                signal = signal_gen.generate_signal(df, symbol)
                signal_count += 1

            except Exception as e:
                print(f"[ERROR] {symbol}: {e}")
                continue

        # Wait before next iteration
        if running:
            time.sleep(1)

    # Print final summary
    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"DEBUG SESSION COMPLETE - {elapsed:.1f} seconds")
    print("=" * 60)

    # Get summary from signal generator's ML adapter
    if signal_gen.ml_adapter is not None:
        signal_gen.ml_adapter.print_debug_summary()
    else:
        ml_adapter.print_debug_summary()

    print(f"\nTotal signal generation attempts: {signal_count}")

    return 0

if __name__ == "__main__":
    sys.exit(main())
