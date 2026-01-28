import pickle
import sys
sys.path.insert(0, '.')

from scripts.train_models import fetch_mt5_data

symbols = ['XAUUSD','XAGUSD','NAS100','UK100','SPX500','EURUSD','BTCUSD','ETHUSD']

print("Fetching 2 years of data from MT5...")
raw_data = fetch_mt5_data(symbols, timeframe='H1', bars_per_symbol=17520)

if not raw_data:
    print("Failed to fetch data!")
    exit(1)

train_data = {}
test_data = {}

for symbol, df in raw_data.items():
    # Split 80/20
    split_idx = int(len(df) * 0.8)
    train_data[symbol] = df.iloc[:split_idx].copy()
    test_data[symbol] = df.iloc[split_idx:].copy()
    print(f"  {symbol}: {len(df)} bars (train: {split_idx}, test: {len(df)-split_idx})")

with open('training_data.pkl', 'wb') as f:
    pickle.dump({'train': train_data, 'test': test_data}, f)

print(f"\nSaved training_data.pkl ({len(train_data)} symbols)")