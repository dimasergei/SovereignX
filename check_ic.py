import MetaTrader5 as mt5

if not mt5.initialize(path=r'C:\Program Files\MetaTrader 5 IC Markets Global\terminal64.exe'):
    print(f'Failed to connect: {mt5.last_error()}')
else:
    print(f'Connected: {mt5.terminal_info().name}')
    symbols = mt5.symbols_get()
    print(f'Total: {len(symbols)}')
    for s in symbols:
        print(s.name)
    mt5.shutdown()