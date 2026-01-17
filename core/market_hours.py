"""
Market Hours Detection Module.

Determines if markets are currently open for trading.
"""

import logging
from datetime import datetime, time
from typing import Optional
import pytz

logger = logging.getLogger(__name__)

# Eastern Time zone (for forex sessions)
ET = pytz.timezone('US/Eastern')


def is_market_open(symbol: str, current_time: Optional[datetime] = None) -> bool:
    """
    Check if the market is open for a given symbol.

    Args:
        symbol: Trading symbol (e.g., 'XAUUSD', 'NAS100', 'BTCUSD')
        current_time: Optional time to check (defaults to now)

    Returns:
        True if market is open, False otherwise
    """
    if current_time is None:
        current_time = datetime.now(ET)
    elif current_time.tzinfo is None:
        # Assume UTC if no timezone provided
        current_time = pytz.utc.localize(current_time).astimezone(ET)
    else:
        current_time = current_time.astimezone(ET)

    symbol_upper = symbol.upper()

    # Crypto symbols - always open (24/7)
    crypto_symbols = ['BTCUSD', 'ETHUSD', 'LTCUSD', 'XRPUSD', 'BCHUSD', 'ADAUSD',
                      'DOTUSD', 'SOLUSD', 'DOGEUSD', 'AVAXUSD', 'LINKUSD', 'MATICUSD', 'BNBUSD']
    # Also check for .x suffix (paper trading) and common variations
    if any(symbol_upper.startswith(crypto.replace('USD', '')) for crypto in crypto_symbols):
        logger.debug(f"[{symbol}] Market open: True (crypto 24/7)")
        return True
    # Fallback pattern check for any crypto
    crypto_patterns = ['BTC', 'ETH', 'LTC', 'SOL', 'BCH', 'BNB', 'XRP', 'DOGE', 'ADA', 'DOT', 'AVAX', 'LINK', 'MATIC', 'CRYPTO']
    if any(c in symbol_upper for c in crypto_patterns):
        logger.debug(f"[{symbol}] Market open: True (crypto 24/7)")
        return True

    # Forex symbols - Sunday 5pm ET to Friday 5pm ET
    forex_symbols = ['XAUUSD', 'XAGUSD', 'EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD',
                     'USDCAD', 'NZDUSD', 'USDCHF', 'EURGBP', 'EURJPY', 'GBPJPY',
                     'AUDJPY', 'EURAUD', 'EURCHF', 'GBPCHF', 'CADJPY', 'AUDCAD',
                     'AUDNZD', 'NZDCAD', 'NZDJPY', 'CHFJPY', 'EURNZD', 'GBPAUD',
                     'GBPCAD', 'GBPNZD', 'AUDCHF', 'CADCHF', 'NZDCHF']
    # Check if forex (most currency pairs contain USD, EUR, GBP, JPY, etc.)
    is_forex = (any(symbol_upper.startswith(fx.replace('USD', '').replace('.X', ''))
                    for fx in forex_symbols) or
                symbol_upper.startswith('XAU') or
                symbol_upper.startswith('XAG') or
                ('USD' in symbol_upper and not any(idx in symbol_upper for idx in ['NAS', 'SPX', 'DOW'])))

    if is_forex:
        is_open = _is_forex_open(current_time)
        if not is_open:
            weekday = current_time.weekday()
            if weekday == 5:
                reason = "weekend (Saturday)"
            elif weekday == 6:
                reason = "weekend (Sunday before 5PM ET)"
            else:
                reason = "Friday after 5PM ET"
            logger.debug(f"[{symbol}] Market closed: {reason}")
        else:
            logger.debug(f"[{symbol}] Market open: True (forex)")
        return is_open

    # Index symbols - specific trading hours
    index_symbols = {
        'NAS100': (9, 30, 16, 0),   # NASDAQ: 9:30 AM - 4:00 PM ET
        'SPX500': (9, 30, 16, 0),   # S&P 500: 9:30 AM - 4:00 PM ET
        'US500': (9, 30, 16, 0),    # S&P 500 alt name
        'US30': (9, 30, 16, 0),     # Dow Jones
        'DJ30': (9, 30, 16, 0),     # Dow Jones alt name
        'US100': (9, 30, 16, 0),    # NASDAQ alt name
        'UK100': (3, 0, 11, 30),    # FTSE 100: 3:00 AM - 11:30 AM ET (8am-4:30pm London)
        'GER40': (3, 0, 11, 30),    # DAX: 3:00 AM - 11:30 AM ET (9am-5:30pm Frankfurt)
        'DE40': (3, 0, 11, 30),     # DAX alt name
        'FRA40': (3, 0, 11, 30),    # CAC 40
        'JP225': (19, 0, 1, 0),     # Nikkei: overnight ET (9am-3pm Tokyo next day)
        'JPN225': (19, 0, 1, 0),    # Nikkei alt name
        'AUS200': (18, 0, 0, 0),    # ASX 200: 6pm-midnight ET (10am-4pm Sydney next day)
        'HK50': (21, 30, 4, 0),     # Hang Seng: overnight ET
    }

    for idx_name, hours in index_symbols.items():
        if idx_name in symbol_upper or symbol_upper.startswith(idx_name.replace('.X', '')):
            is_open = _is_index_open(current_time, hours)
            if not is_open:
                logger.debug(f"[{symbol}] Market closed: outside index trading hours")
            else:
                logger.debug(f"[{symbol}] Market open: True (index)")
            return is_open

    # Default: assume forex hours for unknown symbols
    logger.debug(f"[{symbol}] Unknown symbol, using forex hours")
    return _is_forex_open(current_time)


def _is_forex_open(et_time: datetime) -> bool:
    """
    Check if forex market is open.
    Forex: Sunday 5pm ET to Friday 5pm ET.
    """
    weekday = et_time.weekday()  # 0=Monday, 6=Sunday
    hour = et_time.hour
    minute = et_time.minute

    # Friday after 5pm ET - closed
    if weekday == 4 and (hour > 17 or (hour == 17 and minute > 0)):
        return False

    # Saturday - closed
    if weekday == 5:
        return False

    # Sunday before 5pm ET - closed
    if weekday == 6 and hour < 17:
        return False

    return True


def _is_index_open(et_time: datetime, hours: tuple) -> bool:
    """
    Check if an index is within trading hours.

    Args:
        et_time: Current time in Eastern
        hours: Tuple of (open_hour, open_min, close_hour, close_min)
    """
    open_hour, open_min, close_hour, close_min = hours
    weekday = et_time.weekday()

    # Indices don't trade on weekends
    if weekday >= 5:  # Saturday or Sunday
        return False

    current_minutes = et_time.hour * 60 + et_time.minute
    open_minutes = open_hour * 60 + open_min
    close_minutes = close_hour * 60 + close_min

    # Handle overnight sessions (close < open means session crosses midnight)
    if close_minutes < open_minutes:
        # Overnight session: open PM to close AM
        return current_minutes >= open_minutes or current_minutes < close_minutes
    else:
        # Normal session: open AM to close PM
        return open_minutes <= current_minutes < close_minutes


def get_next_market_open(symbol: str, current_time: Optional[datetime] = None) -> Optional[datetime]:
    """
    Get the next market open time for a symbol.

    Args:
        symbol: Trading symbol
        current_time: Current time (defaults to now)

    Returns:
        Next market open datetime, or None if always open (crypto)
    """
    if current_time is None:
        current_time = datetime.now(ET)
    elif current_time.tzinfo is None:
        current_time = pytz.utc.localize(current_time).astimezone(ET)
    else:
        current_time = current_time.astimezone(ET)

    symbol_upper = symbol.upper()

    # Crypto is always open (BTC, ETH, LTC, SOL, BCH, BNB, XRP, DOGE, ADA, DOT, AVAX, LINK, MATIC)
    crypto_patterns = ['BTC', 'ETH', 'LTC', 'SOL', 'BCH', 'BNB', 'XRP', 'DOGE', 'ADA', 'DOT', 'AVAX', 'LINK', 'MATIC']
    if any(pattern in symbol_upper for pattern in crypto_patterns):
        return None

    # For forex, find next Sunday 5pm or Monday if currently closed
    if not _is_forex_open(current_time):
        weekday = current_time.weekday()
        if weekday == 5:  # Saturday
            days_until_sunday = 1
        elif weekday == 6:  # Sunday
            days_until_sunday = 0 if current_time.hour < 17 else 7
        else:  # Friday after close
            days_until_sunday = 6 - weekday

        next_open = current_time.replace(hour=17, minute=0, second=0, microsecond=0)
        from datetime import timedelta
        next_open += timedelta(days=days_until_sunday)
        return next_open

    return current_time  # Already open
