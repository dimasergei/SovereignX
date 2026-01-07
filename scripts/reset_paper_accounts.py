#!/usr/bin/env python3
"""
Reset all paper trading accounts to starting balance.

GFT_1, GFT_2, GFT_3: $10,000 each
THE5ERS_1: $5,000

Removes any existing state files so accounts start fresh.
"""

import os
import json
import glob
import shutil

# State file locations to check
STATE_DIRS = [
    "storage/state",
    "../storage/state",
    ".",
]

ACCOUNTS = {
    "GFT_1": {"initial_balance": 10000.0, "account_type": "GFT"},
    "GFT_2": {"initial_balance": 10000.0, "account_type": "GFT"},
    "GFT_3": {"initial_balance": 10000.0, "account_type": "GFT"},
    "THE5ERS_1": {"initial_balance": 5000.0, "account_type": "THE5ERS"},
}


def find_and_delete_state_files():
    """Find and delete all paper state files."""
    deleted = []

    # Check each possible directory
    for state_dir in STATE_DIRS:
        pattern = os.path.join(state_dir, "*_paper.json")
        for filepath in glob.glob(pattern):
            try:
                os.remove(filepath)
                deleted.append(filepath)
                print(f"  Deleted: {filepath}")
            except Exception as e:
                print(f"  Failed to delete {filepath}: {e}")

    # Also check for state files in common locations
    for account_name in ACCOUNTS.keys():
        for state_dir in STATE_DIRS:
            filepath = os.path.join(state_dir, f"{account_name}_paper.json")
            if os.path.exists(filepath):
                try:
                    os.remove(filepath)
                    deleted.append(filepath)
                    print(f"  Deleted: {filepath}")
                except Exception as e:
                    print(f"  Failed to delete {filepath}: {e}")

    return deleted


def create_fresh_state_files():
    """Create fresh state files for all accounts."""
    # Ensure directory exists
    os.makedirs("storage/state", exist_ok=True)

    for account_name, config in ACCOUNTS.items():
        balance = config["initial_balance"]
        state = {
            "balance": balance,
            "equity": balance,
            "equity_hwm": balance,
            "max_dd_pct": 0.0,
            "daily_starting_equity": balance,
            "daily_pnl": 0.0,
            "total_trades": 0,
            "winning_trades": 0,
            "losing_trades": 0,
            "total_wins": 0.0,
            "total_losses": 0.0,
            "trading_blocked": False,
            "trading_blocked_reason": None,
            "open_positions": [],
            "trade_history": []
        }

        filepath = f"storage/state/{account_name}_paper.json"
        with open(filepath, 'w') as f:
            json.dump(state, f, indent=2)

        print(f"  Created: {filepath} (${balance:,.0f})")


def main():
    print("=" * 60)
    print("  PAPER TRADING ACCOUNT RESET")
    print("=" * 60)

    print("\n1. Deleting existing state files...")
    deleted = find_and_delete_state_files()
    if not deleted:
        print("  No existing state files found")

    print("\n2. Creating fresh state files...")
    create_fresh_state_files()

    print("\n" + "=" * 60)
    print("  ACCOUNTS RESET COMPLETE")
    print("=" * 60)
    print("\n  Account balances:")
    for account_name, config in ACCOUNTS.items():
        print(f"    {account_name}: ${config['initial_balance']:,.0f} ({config['account_type']})")
    print(f"\n  All accounts at 0% drawdown")
    print("=" * 60)


if __name__ == "__main__":
    main()
