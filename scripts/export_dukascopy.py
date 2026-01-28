import requests
import struct
import lzma
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc

SYMBOLS = [
    "EURUSD", "USDJPY", "GBPUSD", "USDCHF", "AUDUSD",
    "USDCAD", "EURJPY", "GBPJPY", "XAUUSD", "XAGUSD"
]

def fetch_hour(args):
    url, date, hour, symbol = args
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200 and len(resp.content) > 0:
            return decompress_bi5(resp.content, date, hour, symbol)
    except:
        pass
    return []

def decompress_bi5(data, date, hour, symbol):
    try:
        decompressed = lzma.decompress(data)
    except:
        return []
    
    ticks = []
    row_size = 20
    divisor = 1000 if symbol in ["XAUUSD", "XAGUSD"] else 100000
    
    for i in range(0, len(decompressed), row_size):
        row = decompressed[i:i+row_size]
        if len(row) == row_size:
            ms, ask, bid, ask_vol, bid_vol = struct.unpack('>IIIff', row)
            timestamp = datetime(date.year, date.month, date.day, hour) + timedelta(milliseconds=ms)
            ticks.append([timestamp, ask/divisor, bid/divisor, ask_vol, bid_vol])
    
    return ticks

def download_dukascopy(symbol, start_date, end_date, output_dir="data/dukascopy"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    outfile = f"{output_dir}/{symbol}_ticks.csv"
    
    # Skip if already downloaded
    if Path(outfile).exists():
        size_mb = Path(outfile).stat().st_size / 1024 / 1024
        if size_mb > 100:  # If file > 100MB, assume complete
            print(f"✓ {symbol} already downloaded ({size_mb:.0f} MB), skipping...")
            return
    
    base_url = "https://datafeed.dukascopy.com/datafeed"
    
    # Process in monthly chunks to save memory
    current_month_start = start_date.replace(day=1)
    all_ticks_file = open(outfile, 'w')
    all_ticks_file.write("time,ask,bid,ask_vol,bid_vol\n")
    
    total_ticks = 0
    
    while current_month_start <= end_date:
        month_end = (current_month_start + timedelta(days=32)).replace(day=1) - timedelta(days=1)
        if month_end > end_date:
            month_end = end_date
        
        # Build tasks for this month only
        tasks = []
        current = current_month_start
        while current <= month_end:
            for hour in range(24):
                url = f"{base_url}/{symbol}/{current.year}/{current.month-1:02d}/{current.day:02d}/{hour:02d}h_ticks.bi5"
                tasks.append((url, current, hour, symbol))
            current += timedelta(days=1)
        
        month_ticks = []
        
        # Use fewer threads to reduce memory pressure
        with ThreadPoolExecutor(max_workers=20) as executor:
            futures = {executor.submit(fetch_hour, task): task for task in tasks}
            for future in as_completed(futures):
                ticks = future.result()
                month_ticks.extend(ticks)
        
        # Sort and write this month's ticks immediately
        if month_ticks:
            month_ticks.sort(key=lambda x: x[0])
            for tick in month_ticks:
                all_ticks_file.write(f"{tick[0]},{tick[1]},{tick[2]},{tick[3]},{tick[4]}\n")
            total_ticks += len(month_ticks)
        
        print(f"{symbol} | {current_month_start.strftime('%Y-%m')} | {len(month_ticks):,} ticks | Total: {total_ticks:,}")
        
        # Clear memory
        del month_ticks
        gc.collect()
        
        # Move to next month
        current_month_start = (current_month_start + timedelta(days=32)).replace(day=1)
    
    all_ticks_file.close()
    print(f"✓ {symbol}: {total_ticks:,} ticks saved\n")

if __name__ == "__main__":
    start = datetime(2015, 1, 1)
    end = datetime(2024, 12, 31)
    
    for symbol in SYMBOLS:
        print(f"\n{'='*60}")
        print(f"Downloading {symbol}: {start.date()} to {end.date()}")
        print('='*60)
        download_dukascopy(symbol, start, end)
    
    print("\n" + "="*60)
    print("ALL DOWNLOADS COMPLETE")
    print("="*60)