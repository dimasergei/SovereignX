import MetaTrader5 as mt5 
mt5.initialize(path=r'C:\MT5_GFT\terminal64.exe') 
for tf in ['M1','M5','M15']: 
    rates = mt5.copy_rates_from_pos('EURUSD.x', getattr(mt5, f'TIMEFRAME_{tf}'), 0, 999999) 
    print(f'{tf}: {len(rates) if rates else 0} bars') 
