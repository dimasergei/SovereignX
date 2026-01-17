"""
MT5 Connector - Production-Grade MetaTrader 5 Connection Management.

Features:
- Thread-safe connection management
- Auto-reconnect with exponential backoff
- Heartbeat monitoring
- Connection state tracking
- Graceful degradation
"""

# MT5 is optional - only available on Windows
try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    mt5 = None
    MT5_AVAILABLE = False

import time
import threading
import logging
from typing import Optional, Dict, Any, Callable, List, Tuple
from datetime import datetime
from dataclasses import dataclass
from enum import Enum
from contextlib import contextmanager

from .exceptions import ConnectionError, ReconnectionFailed


logger = logging.getLogger(__name__)


class ConnectionState(Enum):
    """MT5 connection states."""
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    FAILED = "failed"


@dataclass
class MT5Credentials:
    """MT5 login credentials."""
    login: int
    password: str
    server: str
    path: str  # Path to terminal64.exe
    timeout: int = 60000  # Connection timeout in ms


class MT5Connector:
    """
    Thread-safe MT5 connection manager with auto-recovery.
    
    Usage:
        connector = MT5Connector(credentials)
        connector.connect()
        
        # Auto-reconnect wrapper for any MT5 operation
        account_info = connector.get_account_info()
        
        # Or use context manager for safe operations
        with connector.safe_operation():
            positions = mt5.positions_get()
    """
    
    MAX_RECONNECT_ATTEMPTS = 5
    INITIAL_BACKOFF_SECONDS = 1
    MAX_BACKOFF_SECONDS = 60
    HEARTBEAT_INTERVAL_SECONDS = 30
    
    def __init__(
        self,
        credentials: MT5Credentials,
        on_disconnect_callback: Optional[Callable] = None,
        on_reconnect_callback: Optional[Callable] = None
    ):
        """
        Initialize MT5 connector.
        
        Args:
            credentials: MT5 login credentials
            on_disconnect_callback: Called when connection lost
            on_reconnect_callback: Called when reconnected
        """
        self.credentials = credentials
        self.on_disconnect = on_disconnect_callback
        self.on_reconnect = on_reconnect_callback
        
        self.state = ConnectionState.DISCONNECTED
        self.last_heartbeat: Optional[datetime] = None
        self.reconnect_count = 0
        self.total_disconnects = 0
        self.connected_since: Optional[datetime] = None
        
        self._lock = threading.RLock()
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._stop_heartbeat = threading.Event()
        
        logger.info(f"MT5Connector initialized for login {credentials.login}")
    
    def connect(self) -> bool:
        """
        Establish connection to MT5 terminal.
        
        Returns:
            True if connection successful, False otherwise
        """
        with self._lock:
            self.state = ConnectionState.CONNECTING
            logger.info(f"Connecting to MT5: {self.credentials.server}")
            
            # Initialize MT5
            if not mt5.initialize(
                path=self.credentials.path,
                login=self.credentials.login,
                password=self.credentials.password,
                server=self.credentials.server,
                timeout=self.credentials.timeout
            ):
                error = mt5.last_error()
                logger.error(f"MT5 initialization failed: {error}")
                self.state = ConnectionState.FAILED
                return False
            
            # Verify connection
            account_info = mt5.account_info()
            if account_info is None:
                logger.error("Failed to get account info after connection")
                self.state = ConnectionState.FAILED
                return False
            
            logger.info(
                f"Connected to MT5: Account #{account_info.login}, "
                f"Balance: ${account_info.balance:.2f}, "
                f"Server: {account_info.server}"
            )
            
            self.state = ConnectionState.CONNECTED
            self.last_heartbeat = datetime.now()
            self.connected_since = datetime.now()
            self.reconnect_count = 0
            
            # Start heartbeat monitoring
            self._start_heartbeat_monitor()
            
            return True
    
    def disconnect(self):
        """Gracefully disconnect from MT5."""
        with self._lock:
            logger.info("Disconnecting from MT5...")
            
            # Stop heartbeat monitor
            self._stop_heartbeat.set()
            if self._heartbeat_thread and self._heartbeat_thread.is_alive():
                self._heartbeat_thread.join(timeout=5)
            
            # Shutdown MT5
            mt5.shutdown()
            self.state = ConnectionState.DISCONNECTED
            self.connected_since = None
            
            logger.info("Disconnected from MT5")
    
    def reconnect(self) -> bool:
        """
        Attempt to reconnect with exponential backoff.
        
        Returns:
            True if reconnection successful, False after all attempts exhausted
        """
        with self._lock:
            self.state = ConnectionState.RECONNECTING
            self.total_disconnects += 1
            
            logger.warning(f"Connection lost. Total disconnects: {self.total_disconnects}")
            
            if self.on_disconnect:
                try:
                    self.on_disconnect(self.reconnect_count, self.total_disconnects)
                except Exception as e:
                    logger.error(f"Disconnect callback error: {e}")
            
            for attempt in range(1, self.MAX_RECONNECT_ATTEMPTS + 1):
                self.reconnect_count = attempt
                
                # Calculate backoff with exponential increase
                backoff = min(
                    self.INITIAL_BACKOFF_SECONDS * (2 ** (attempt - 1)),
                    self.MAX_BACKOFF_SECONDS
                )
                
                logger.warning(
                    f"Reconnection attempt {attempt}/{self.MAX_RECONNECT_ATTEMPTS} "
                    f"in {backoff}s..."
                )
                time.sleep(backoff)
                
                # Shutdown existing connection first
                try:
                    mt5.shutdown()
                except:
                    pass
                time.sleep(1)
                
                # Try to connect
                if self.connect():
                    logger.info(f"Reconnected successfully on attempt {attempt}")
                    
                    if self.on_reconnect:
                        try:
                            self.on_reconnect(attempt)
                        except Exception as e:
                            logger.error(f"Reconnect callback error: {e}")
                    
                    return True
            
            self.state = ConnectionState.FAILED
            logger.critical(
                f"Failed to reconnect after {self.MAX_RECONNECT_ATTEMPTS} attempts"
            )
            return False
    
    def is_connected(self) -> bool:
        """
        Check if connection is alive.
        
        Returns:
            True if connected and responsive
        """
        if self.state != ConnectionState.CONNECTED:
            return False
        
        try:
            info = mt5.terminal_info()
            if info is None:
                return False
            return info.connected
        except Exception:
            return False
    
    def ensure_connected(self) -> bool:
        """
        Ensure connection is active, reconnect if needed.
        
        Returns:
            True if connected (or reconnected), False if failed
        """
        if self.is_connected():
            return True
        
        logger.warning("Connection check failed, attempting reconnect...")
        return self.reconnect()
    
    @contextmanager
    def safe_operation(self):
        """
        Context manager for safe MT5 operations with auto-reconnect.
        
        Usage:
            with connector.safe_operation():
                positions = mt5.positions_get()
        """
        if not self.ensure_connected():
            raise ReconnectionFailed("Could not establish MT5 connection")
        
        try:
            yield
        except Exception as e:
            logger.error(f"MT5 operation failed: {e}")
            if not self.is_connected():
                self.reconnect()
            raise
    
    def get_account_info(self) -> Optional[Dict[str, Any]]:
        """
        Get current account information.
        
        Returns:
            Dictionary with account details or None if failed
        """
        if not self.ensure_connected():
            return None
        
        info = mt5.account_info()
        if info is None:
            return None
        
        return {
            "login": info.login,
            "balance": info.balance,
            "equity": info.equity,
            "margin": info.margin,
            "free_margin": info.margin_free,
            "margin_level": info.margin_level if info.margin > 0 else 0,
            "profit": info.profit,
            "leverage": info.leverage,
            "currency": info.currency,
            "server": info.server,
            "trade_allowed": info.trade_allowed,
            "trade_expert": info.trade_expert,
        }
    
    def get_symbol_info(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Get symbol specifications.
        
        Args:
            symbol: Trading symbol (e.g., "BTCUSD.x")
            
        Returns:
            Dictionary with symbol details or None if not found
        """
        if not self.ensure_connected():
            return None
        
        # Ensure symbol is available
        if not mt5.symbol_select(symbol, True):
            logger.warning(f"Symbol {symbol} not available")
            return None
        
        info = mt5.symbol_info(symbol)
        if info is None:
            return None
        
        return {
            "name": info.name,
            "description": info.description,
            "point": info.point,
            "digits": info.digits,
            "spread": info.spread,
            "trade_tick_value": info.trade_tick_value,
            "trade_tick_size": info.trade_tick_size,
            "trade_contract_size": info.trade_contract_size,
            "volume_min": info.volume_min,
            "volume_max": info.volume_max,
            "volume_step": info.volume_step,
            "bid": info.bid,
            "ask": info.ask,
            "trade_mode": info.trade_mode,
            "trade_stops_level": info.trade_stops_level,  # Minimum stop distance in points
            "trade_freeze_level": info.trade_freeze_level,  # Freeze level in points
        }
    
    def get_positions(self, symbol: str = None) -> list:
        """
        Get open positions.
        
        Args:
            symbol: Filter by symbol (optional)
            
        Returns:
            List of position dictionaries
        """
        if not self.ensure_connected():
            return []
        
        if symbol:
            positions = mt5.positions_get(symbol=symbol)
        else:
            positions = mt5.positions_get()
        
        if positions is None:
            return []
        
        return [
            {
                "ticket": p.ticket,
                "symbol": p.symbol,
                "type": "buy" if p.type == mt5.POSITION_TYPE_BUY else "sell",
                "volume": p.volume,
                "price_open": p.price_open,
                "price_current": p.price_current,
                "sl": p.sl,
                "tp": p.tp,
                "profit": p.profit,
                "swap": p.swap,
                "time": datetime.fromtimestamp(p.time),
                "magic": p.magic,
                "comment": p.comment,
            }
            for p in positions
        ]
    
    def get_tick(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Get current tick data for a symbol.

        Args:
            symbol: Trading symbol

        Returns:
            Dictionary with bid, ask, time or None if failed
        """
        if not self.ensure_connected():
            return None

        # Ensure symbol is selected
        if not mt5.symbol_select(symbol, True):
            return None

        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return None

        return {
            "bid": tick.bid,
            "ask": tick.ask,
            "time": datetime.fromtimestamp(tick.time),
            "volume": tick.volume,
            "last": tick.last,
        }

    def get_rates(self, symbol: str, timeframe: str, count: int) -> Optional[list]:
        """
        Get historical OHLCV bars.

        Args:
            symbol: Trading symbol
            timeframe: Timeframe string (M1, M5, M15, M30, H1, H4, D1)
            count: Number of bars to retrieve

        Returns:
            List of bar dictionaries or None if failed
        """
        import pandas as pd

        if not self.ensure_connected():
            return None

        # Map timeframe string to MT5 constant
        tf_map = {
            'M1': mt5.TIMEFRAME_M1,
            'M5': mt5.TIMEFRAME_M5,
            'M15': mt5.TIMEFRAME_M15,
            'M30': mt5.TIMEFRAME_M30,
            'H1': mt5.TIMEFRAME_H1,
            'H4': mt5.TIMEFRAME_H4,
            'D1': mt5.TIMEFRAME_D1,
            'W1': mt5.TIMEFRAME_W1,
            'MN1': mt5.TIMEFRAME_MN1,
        }

        mt5_tf = tf_map.get(timeframe.upper())
        if mt5_tf is None:
            logger.warning(f"Unknown timeframe: {timeframe}")
            return None

        # Ensure symbol is selected
        if not mt5.symbol_select(symbol, True):
            return None

        rates = mt5.copy_rates_from_pos(symbol, mt5_tf, 0, count)
        if rates is None or len(rates) == 0:
            return None

        # Convert to DataFrame for compatibility with signal generator
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)

        # Rename columns to standard OHLCV format
        df = df.rename(columns={
            'open': 'open',
            'high': 'high',
            'low': 'low',
            'close': 'close',
            'tick_volume': 'volume'
        })

        return df

    def get_connection_stats(self) -> Dict[str, Any]:
        """Get connection statistics."""
        return {
            "state": self.state.value,
            "is_connected": self.is_connected(),
            "connected_since": self.connected_since.isoformat() if self.connected_since else None,
            "last_heartbeat": self.last_heartbeat.isoformat() if self.last_heartbeat else None,
            "total_disconnects": self.total_disconnects,
            "current_reconnect_attempts": self.reconnect_count,
        }
    
    def _start_heartbeat_monitor(self):
        """Start background heartbeat monitoring thread."""
        self._stop_heartbeat.clear()
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            daemon=True,
            name="MT5Heartbeat"
        )
        self._heartbeat_thread.start()
        logger.debug("Heartbeat monitor started")
    
    def _heartbeat_loop(self):
        """Background loop to monitor connection health."""
        while not self._stop_heartbeat.is_set():
            try:
                if self.state == ConnectionState.CONNECTED:
                    if not self.is_connected():
                        logger.warning("Heartbeat detected connection loss")
                        self.reconnect()
                    else:
                        self.last_heartbeat = datetime.now()
            except Exception as e:
                logger.error(f"Heartbeat error: {e}")
            
            # Wait for next heartbeat check
            self._stop_heartbeat.wait(self.HEARTBEAT_INTERVAL_SECONDS)
        
        logger.debug("Heartbeat monitor stopped")
    
    def __enter__(self):
        """Context manager entry."""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.disconnect()
        return False

    # ========================================================================
    # ORDER EXECUTION METHODS
    # ========================================================================

    def _get_filling_mode(self, symbol_info) -> int:
        """
        Determine the correct filling mode for a symbol.

        Different brokers support different filling modes:
        - FOK (Fill Or Kill): Must fill entire order or cancel
        - IOC (Immediate Or Cancel): Fill what you can, cancel rest
        - RETURN: Like IOC but returns unfilled part as pending order

        Args:
            symbol_info: MT5 symbol info object

        Returns:
            Appropriate MT5 filling mode constant
        """
        # symbol_info.filling_mode is a bitmask of supported modes:
        # SYMBOL_FILLING_FOK (1) - FOK supported
        # SYMBOL_FILLING_IOC (2) - IOC supported
        # Note: Some symbols only support FOK, some only IOC, some both

        filling_mode = symbol_info.filling_mode

        # Try FOK first (most brokers prefer this)
        if filling_mode & 1:  # SYMBOL_FILLING_FOK
            return mt5.ORDER_FILLING_FOK

        # Then try IOC
        if filling_mode & 2:  # SYMBOL_FILLING_IOC
            return mt5.ORDER_FILLING_IOC

        # Return mode (for exchanges)
        if filling_mode & 4:  # SYMBOL_FILLING_RETURN
            return mt5.ORDER_FILLING_RETURN

        # Default to FOK if nothing specified
        logger.warning(f"Unknown filling mode {filling_mode} for {symbol_info.name}, defaulting to FOK")
        return mt5.ORDER_FILLING_FOK

    def send_order(
        self,
        symbol: str,
        direction: str,
        volume: float,
        price: float = None,
        sl: float = None,
        tp: float = None,
        magic: int = 0,
        comment: str = "",
        deviation: int = 20
    ) -> Dict[str, Any]:
        """
        Send a market order to open a position.

        Args:
            symbol: Trading symbol (e.g., "EURUSD.x")
            direction: "buy" or "sell" (or "long"/"short")
            volume: Position size in lots
            price: Optional price (uses market price if None)
            sl: Stop loss price
            tp: Take profit price
            magic: Magic number for EA identification
            comment: Order comment
            deviation: Max price deviation in points

        Returns:
            Dict with order result: {success, ticket, message, ...}
        """
        if not self.ensure_connected():
            return {"success": False, "message": "Not connected to MT5", "ticket": None}

        # Normalize direction
        direction_lower = direction.lower()
        if direction_lower in ("buy", "long"):
            order_type = mt5.ORDER_TYPE_BUY
        elif direction_lower in ("sell", "short"):
            order_type = mt5.ORDER_TYPE_SELL
        else:
            return {"success": False, "message": f"Invalid direction: {direction}", "ticket": None}

        # Ensure symbol is selected
        if not mt5.symbol_select(symbol, True):
            return {"success": False, "message": f"Symbol {symbol} not available", "ticket": None}

        # Get symbol info for price
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            return {"success": False, "message": f"Cannot get info for {symbol}", "ticket": None}

        # Use current market price if not specified
        if price is None:
            if order_type == mt5.ORDER_TYPE_BUY:
                price = symbol_info.ask
            else:
                price = symbol_info.bid

        # Determine the correct filling mode for this symbol
        # Different brokers/symbols support different filling modes
        filling_mode = self._get_filling_mode(symbol_info)

        # Sanitize comment for MT5 (max 31 chars, string only, no special chars)
        if comment:
            # Convert to string and remove non-ASCII chars
            safe_comment = ''.join(c for c in str(comment) if c.isalnum() or c in '_ -')
            safe_comment = safe_comment[:31]  # MT5 limit
        else:
            safe_comment = "SV5"

        # Build order request
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": float(volume),
            "type": order_type,
            "price": price,
            "deviation": deviation,
            "magic": magic,
            "comment": safe_comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": filling_mode,
        }

        # Add SL/TP if specified
        if sl is not None and sl > 0:
            request["sl"] = float(sl)
        if tp is not None and tp > 0:
            request["tp"] = float(tp)

        # Send order
        logger.info(f"Sending order: {direction.upper()} {volume} {symbol} @ {price:.5f}")
        result = mt5.order_send(request)

        if result is None:
            error = mt5.last_error()
            logger.error(f"Order send failed: {error}")
            return {"success": False, "message": f"Order failed: {error}", "ticket": None}

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Order rejected: {result.retcode} - {result.comment}")
            return {
                "success": False,
                "message": f"Order rejected: {result.comment}",
                "retcode": result.retcode,
                "ticket": None
            }

        logger.info(f"Order executed: ticket={result.order}, price={result.price}, volume={result.volume}")
        return {
            "success": True,
            "ticket": result.order,
            "price": result.price,
            "volume": result.volume,
            "message": "Order executed successfully"
        }

    def place_limit_order(
        self,
        symbol: str,
        direction: str,
        volume: float,
        limit_price: float,
        sl: float = None,
        tp: float = None,
        expiry_minutes: int = 60,
        magic: int = 0,
        comment: str = ""
    ) -> Dict[str, Any]:
        """
        Place a pending limit order.

        Args:
            symbol: Trading symbol (e.g., "EURUSD.x")
            direction: "buy" or "sell"
            volume: Position size in lots
            limit_price: Limit order price
            sl: Stop loss price
            tp: Take profit price
            expiry_minutes: Order expiry in minutes (default 60)
            magic: Magic number for EA identification
            comment: Order comment

        Returns:
            Dict with order result: {success, ticket, message, ...}
        """
        if not self.ensure_connected():
            return {"success": False, "message": "Not connected to MT5", "ticket": None}

        # Normalize direction
        direction_lower = direction.lower()
        if direction_lower in ("buy", "long"):
            order_type = mt5.ORDER_TYPE_BUY_LIMIT
        elif direction_lower in ("sell", "short"):
            order_type = mt5.ORDER_TYPE_SELL_LIMIT
        else:
            return {"success": False, "message": f"Invalid direction: {direction}", "ticket": None}

        # Ensure symbol is selected
        if not mt5.symbol_select(symbol, True):
            return {"success": False, "message": f"Symbol {symbol} not available", "ticket": None}

        # Get symbol info
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            return {"success": False, "message": f"Cannot get info for {symbol}", "ticket": None}

        # Validate limit price against current market
        # SELL LIMIT must be >= ask, BUY LIMIT must be <= bid
        # REJECT invalid prices - don't adjust (preserves limit order intent)
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return {"success": False, "message": f"Cannot get tick for {symbol}", "ticket": None}

        if direction_lower in ("sell", "short") and limit_price < tick.ask:
            logger.warning(
                f"[{symbol}] SELL LIMIT {limit_price:.5f} below ask {tick.ask:.5f} - "
                f"rejecting (would instant fill or be invalid)"
            )
            return {"success": False, "message": f"SELL LIMIT price {limit_price:.5f} below ask {tick.ask:.5f}", "ticket": None}

        if direction_lower in ("buy", "long") and limit_price > tick.bid:
            logger.warning(
                f"[{symbol}] BUY LIMIT {limit_price:.5f} above bid {tick.bid:.5f} - "
                f"rejecting (would instant fill or be invalid)"
            )
            return {"success": False, "message": f"BUY LIMIT price {limit_price:.5f} above bid {tick.bid:.5f}", "ticket": None}

        # Calculate expiration time
        from datetime import datetime, timedelta
        expiry_time = datetime.now() + timedelta(minutes=expiry_minutes)

        # Determine the correct filling mode
        filling_mode = self._get_filling_mode(symbol_info)

        # Sanitize comment
        if comment:
            safe_comment = ''.join(c for c in str(comment) if c.isalnum() or c in '_ -')
            safe_comment = safe_comment[:31]
        else:
            safe_comment = "SV5_LIMIT"

        # Build order request
        # Use ORDER_TIME_GTC (Good Till Cancelled) - bot manages expiry
        # GFT MT5 rejects ORDER_TIME_SPECIFIED
        request = {
            "action": mt5.TRADE_ACTION_PENDING,
            "symbol": symbol,
            "volume": float(volume),
            "type": order_type,
            "price": float(limit_price),
            "magic": magic,
            "comment": safe_comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": filling_mode,
        }

        # Add SL/TP if specified
        if sl is not None and sl > 0:
            request["sl"] = float(sl)
        if tp is not None and tp > 0:
            request["tp"] = float(tp)

        # Send order
        logger.info(
            f"Placing limit order: {direction.upper()} LIMIT {volume} {symbol} @ {limit_price:.5f} "
            f"(bot-managed expiry: {expiry_minutes}min)"
        )
        result = mt5.order_send(request)

        if result is None:
            error = mt5.last_error()
            logger.error(f"Limit order failed: {error}")
            return {"success": False, "message": f"Limit order failed: {error}", "ticket": None}

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Limit order rejected: {result.retcode} - {result.comment}")
            return {
                "success": False,
                "message": f"Limit order rejected: {result.comment}",
                "retcode": result.retcode,
                "ticket": None
            }

        logger.info(f"Limit order placed: ticket={result.order}, price={limit_price:.5f}")
        return {
            "success": True,
            "ticket": result.order,
            "price": limit_price,
            "volume": volume,
            "expiry": expiry_time,
            "message": "Limit order placed successfully"
        }

    def cancel_order(self, ticket: int) -> Dict[str, Any]:
        """
        Cancel a pending order.

        Args:
            ticket: Order ticket to cancel

        Returns:
            Dict with result: {success, message}
        """
        if not self.ensure_connected():
            return {"success": False, "message": "Not connected to MT5"}

        # Build cancel request
        request = {
            "action": mt5.TRADE_ACTION_REMOVE,
            "order": ticket,
        }

        logger.info(f"Cancelling order: ticket={ticket}")
        result = mt5.order_send(request)

        if result is None:
            error = mt5.last_error()
            logger.error(f"Order cancel failed: {error}")
            return {"success": False, "message": f"Cancel failed: {error}"}

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"Order cancel rejected: {result.retcode} - {result.comment}")
            return {
                "success": False,
                "message": f"Cancel rejected: {result.comment}",
                "retcode": result.retcode
            }

        logger.info(f"Order cancelled: ticket={ticket}")
        return {"success": True, "message": "Order cancelled successfully"}

    def get_pending_orders(self, symbol: str = None) -> List[Dict[str, Any]]:
        """
        Get all pending orders (optionally filtered by symbol).

        Args:
            symbol: Optional symbol filter

        Returns:
            List of pending order dicts with: ticket, symbol, type, volume, price, sl, tp, time
        """
        if not self.ensure_connected():
            return []

        # Get orders from MT5
        if symbol:
            orders = mt5.orders_get(symbol=symbol)
        else:
            orders = mt5.orders_get()

        if orders is None:
            return []

        result = []
        for order in orders:
            order_type = "buy_limit" if order.type == mt5.ORDER_TYPE_BUY_LIMIT else \
                        "sell_limit" if order.type == mt5.ORDER_TYPE_SELL_LIMIT else \
                        "buy_stop" if order.type == mt5.ORDER_TYPE_BUY_STOP else \
                        "sell_stop" if order.type == mt5.ORDER_TYPE_SELL_STOP else "unknown"

            result.append({
                "ticket": order.ticket,
                "symbol": order.symbol,
                "type": order_type,
                "volume": order.volume_current,
                "price": order.price_open,
                "sl": order.sl,
                "tp": order.tp,
                "time": datetime.fromtimestamp(order.time_setup),
                "expiration": datetime.fromtimestamp(order.time_expiration) if order.time_expiration else None,
                "comment": order.comment,
                "magic": order.magic
            })

        return result

    def is_order_filled(self, ticket: int) -> Tuple[bool, Optional[int]]:
        """
        Check if a pending order has been filled.

        Args:
            ticket: Order ticket to check

        Returns:
            Tuple of (is_filled, position_ticket if filled else None)
        """
        if not self.ensure_connected():
            return False, None

        # Check if order still exists in pending orders
        orders = mt5.orders_get(ticket=ticket)
        if orders is not None and len(orders) > 0:
            # Order still pending
            return False, None

        # Order not in pending - check if it was filled by looking at history
        from datetime import datetime, timedelta
        now = datetime.now()
        history_start = now - timedelta(days=1)

        # Check deal history
        deals = mt5.history_deals_get(history_start, now, ticket=ticket)
        if deals is not None and len(deals) > 0:
            # Find the position ticket from the deal
            for deal in deals:
                if deal.position_id > 0:
                    return True, deal.position_id

        # Order was likely cancelled or expired
        return False, None

    def close_position(
        self,
        ticket: int = None,
        symbol: str = None,
        volume: float = None,
        deviation: int = 20,
        comment: str = "Close"
    ) -> Dict[str, Any]:
        """
        Close an open position.

        Args:
            ticket: Position ticket to close (required if symbol not specified)
            symbol: Symbol to close all positions for (if ticket not specified)
            volume: Partial close volume (closes full position if None)
            deviation: Max price deviation in points
            comment: Close comment

        Returns:
            Dict with close result: {success, message, ...}
        """
        if not self.ensure_connected():
            return {"success": False, "message": "Not connected to MT5"}

        # Find position by ticket
        if ticket is not None:
            positions = mt5.positions_get(ticket=ticket)
        elif symbol is not None:
            positions = mt5.positions_get(symbol=symbol)
        else:
            return {"success": False, "message": "Must specify ticket or symbol"}

        if positions is None or len(positions) == 0:
            return {"success": False, "message": "Position not found"}

        results = []
        for position in positions:
            # Determine close direction and price
            if position.type == mt5.POSITION_TYPE_BUY:
                close_type = mt5.ORDER_TYPE_SELL
                price = mt5.symbol_info_tick(position.symbol).bid
            else:
                close_type = mt5.ORDER_TYPE_BUY
                price = mt5.symbol_info_tick(position.symbol).ask

            # Use specified volume or full position volume
            close_volume = volume if volume is not None else position.volume

            # Get symbol info for filling mode
            symbol_info = mt5.symbol_info(position.symbol)
            filling_mode = self._get_filling_mode(symbol_info) if symbol_info else mt5.ORDER_FILLING_FOK

            # Sanitize comment for MT5 (max 31 chars)
            safe_comment = ''.join(c for c in str(comment) if c.isalnum() or c in '_ -')[:31] if comment else "Close"

            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": position.symbol,
                "volume": float(close_volume),
                "type": close_type,
                "position": position.ticket,
                "price": price,
                "deviation": deviation,
                "magic": position.magic,
                "comment": safe_comment,
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": filling_mode,
            }

            logger.info(f"Closing position: ticket={position.ticket}, volume={close_volume}")
            result = mt5.order_send(request)

            if result is None:
                error = mt5.last_error()
                results.append({"success": False, "ticket": position.ticket, "message": str(error)})
            elif result.retcode != mt5.TRADE_RETCODE_DONE:
                results.append({"success": False, "ticket": position.ticket, "message": result.comment})
            else:
                logger.info(f"Position closed: ticket={position.ticket}, profit={position.profit}")
                results.append({
                    "success": True,
                    "ticket": position.ticket,
                    "profit": position.profit,
                    "message": "Position closed"
                })

        # Return single result if single position, else list
        if len(results) == 1:
            return results[0]
        return {"success": all(r["success"] for r in results), "results": results}

    def modify_position(
        self,
        ticket: int,
        sl: float = None,
        tp: float = None
    ) -> Dict[str, Any]:
        """
        Modify SL/TP of an open position.

        Args:
            ticket: Position ticket to modify
            sl: New stop loss price (None to keep current)
            tp: New take profit price (None to keep current)

        Returns:
            Dict with modify result: {success, message, ...}
        """
        if not self.ensure_connected():
            return {"success": False, "message": "Not connected to MT5"}

        # Get current position
        positions = mt5.positions_get(ticket=ticket)
        if positions is None or len(positions) == 0:
            return {"success": False, "message": f"Position {ticket} not found"}

        position = positions[0]

        # Use current values if not specified
        new_sl = sl if sl is not None else position.sl
        new_tp = tp if tp is not None else position.tp

        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": position.symbol,
            "position": ticket,
            "sl": float(new_sl) if new_sl else 0.0,
            "tp": float(new_tp) if new_tp else 0.0,
        }

        logger.info(f"Modifying position {ticket}: SL={new_sl}, TP={new_tp}")
        result = mt5.order_send(request)

        if result is None:
            error = mt5.last_error()
            return {"success": False, "message": f"Modify failed: {error}"}

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            return {"success": False, "message": f"Modify rejected: {result.comment}"}

        logger.info(f"Position modified: ticket={ticket}")
        return {"success": True, "message": "Position modified successfully"}

    def close_all_positions(self, symbol: str = None, comment: str = "Close all") -> Dict[str, Any]:
        """
        Close all open positions (optionally filtered by symbol).

        Args:
            symbol: Filter by symbol (closes all if None)
            comment: Close comment

        Returns:
            Dict with results for each position closed
        """
        if not self.ensure_connected():
            return {"success": False, "message": "Not connected to MT5"}

        if symbol:
            positions = mt5.positions_get(symbol=symbol)
        else:
            positions = mt5.positions_get()

        if positions is None or len(positions) == 0:
            return {"success": True, "message": "No positions to close", "closed": 0}

        results = []
        for position in positions:
            result = self.close_position(ticket=position.ticket, comment=comment)
            results.append(result)

        success_count = sum(1 for r in results if r.get("success", False))
        return {
            "success": success_count == len(results),
            "message": f"Closed {success_count}/{len(results)} positions",
            "closed": success_count,
            "results": results
        }
