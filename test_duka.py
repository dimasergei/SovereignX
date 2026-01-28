from duka.app import app
from datetime import date

app('EURUSD', date(2024, 12, 1), date(2024, 12, 2), 1, 'tick', './', True)
print('Done - check for EURUSD tick file')