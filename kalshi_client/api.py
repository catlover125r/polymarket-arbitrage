"""
Kalshi API Client
=================

Client for interacting with Kalshi prediction market exchange.
Supports market data AND authenticated order placement.

API Documentation: https://docs.kalshi.com/getting_started/quick_start_market_data
Authentication: RSA-256 signed requests (KALSHI-ACCESS-KEY/SIGNATURE/TIMESTAMP headers)
"""

import asyncio
import base64
import logging
import time
from datetime import datetime
from typing import Optional, AsyncIterator
import httpx

from kalshi_client.models import (
    KalshiMarket,
    KalshiOrderBook,
    KalshiOrder,
    KalshiFill,
    KalshiEvent,
    KalshiSeries,
)
from polymarket_client.models import PriceLevel, OrderBook

logger = logging.getLogger(__name__)


class KalshiClient:
    """
    Async client for Kalshi prediction market API.

    Supports both public market data (no auth) and authenticated trading endpoints.
    Note: Uses the elections subdomain which provides access to ALL markets.
    """

    BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"

    def __init__(
        self,
        api_key: str = "",
        private_key_pem: str = "",
        timeout: float = 30.0,
        max_retries: int = 3,
        dry_run: bool = True,
    ):
        """
        Initialize Kalshi client.

        Args:
            api_key: Kalshi API key ID (from Kalshi dashboard)
            private_key_pem: RSA private key in PEM format for signing requests
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
            dry_run: If True, log orders but don't submit them
        """
        self.api_key = api_key
        self.private_key_pem = private_key_pem
        self.timeout = timeout
        self.max_retries = max_retries
        self.dry_run = dry_run
        self._client: Optional[httpx.AsyncClient] = None
        self._markets_cache: dict[str, KalshiMarket] = {}
        self._private_key = None  # Cached parsed key

        if private_key_pem:
            self._load_private_key(private_key_pem)

    def _load_private_key(self, pem: str) -> None:
        """Parse and cache the RSA private key."""
        from cryptography.hazmat.primitives import serialization
        try:
            self._private_key = serialization.load_pem_private_key(
                pem.encode(), password=None
            )
        except Exception as e:
            logger.error(f"Failed to load Kalshi private key: {e}")
            self._private_key = None

    def _get_auth_headers(self, method: str, path: str) -> dict:
        """
        Build Kalshi RSA-256 authentication headers.

        The signature covers: timestamp (ms) + METHOD + /trade-api/v2/path
        """
        if not self.api_key or not self._private_key:
            return {}

        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import padding

        ts_ms = str(int(time.time() * 1000))
        message = (ts_ms + method.upper() + path).encode()

        signature = self._private_key.sign(message, padding.PKCS1v15(), hashes.SHA256())

        return {
            "KALSHI-ACCESS-KEY": self.api_key,
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode(),
            "KALSHI-ACCESS-TIMESTAMP": ts_ms,
        }

    @property
    def can_trade(self) -> bool:
        """True if the client has credentials and is not in dry-run mode."""
        return bool(self.api_key and self._private_key and not self.dry_run)
        
    async def __aenter__(self) -> "KalshiClient":
        """Async context manager entry."""
        self._client = httpx.AsyncClient(
            timeout=self.timeout,
            headers={"Accept": "application/json"}
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        if self._client:
            await self._client.aclose()
            self._client = None
    
    async def _get(self, endpoint: str, params: Optional[dict] = None) -> dict:
        """Make an authenticated GET request to the Kalshi API."""
        if not self._client:
            raise RuntimeError("Client not initialized. Use async with context manager.")

        url = f"{self.BASE_URL}{endpoint}"
        auth_headers = self._get_auth_headers("GET", endpoint)

        for attempt in range(self.max_retries):
            try:
                response = await self._client.get(url, params=params, headers=auth_headers)
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 429:
                    wait_time = 2 ** attempt
                    logger.warning(f"Rate limited, waiting {wait_time}s before retry")
                    await asyncio.sleep(wait_time)
                elif e.response.status_code == 404:
                    logger.debug(f"Not found: {endpoint}")
                    return {}
                else:
                    logger.error(f"HTTP error {e.response.status_code}: {e}")
                    raise
            except httpx.RequestError as e:
                logger.warning(f"Request error (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(1)
                else:
                    raise

        return {}

    async def _post(self, endpoint: str, body: dict) -> dict:
        """Make an authenticated POST request to the Kalshi API."""
        if not self._client:
            raise RuntimeError("Client not initialized. Use async with context manager.")

        url = f"{self.BASE_URL}{endpoint}"
        auth_headers = self._get_auth_headers("POST", endpoint)
        auth_headers["Content-Type"] = "application/json"

        for attempt in range(self.max_retries):
            try:
                response = await self._client.post(url, json=body, headers=auth_headers)
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 429:
                    wait_time = 2 ** attempt
                    logger.warning(f"Rate limited, waiting {wait_time}s")
                    await asyncio.sleep(wait_time)
                elif e.response.status_code in (400, 403):
                    body_text = e.response.text
                    logger.error(f"Kalshi order rejected ({e.response.status_code}): {body_text}")
                    return {"error": body_text}
                else:
                    logger.error(f"HTTP error {e.response.status_code}: {e}")
                    raise
            except httpx.RequestError as e:
                logger.warning(f"Request error (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(1)
                else:
                    raise

        return {}

    async def _delete(self, endpoint: str) -> dict:
        """Make an authenticated DELETE request to the Kalshi API."""
        if not self._client:
            raise RuntimeError("Client not initialized. Use async with context manager.")

        url = f"{self.BASE_URL}{endpoint}"
        auth_headers = self._get_auth_headers("DELETE", endpoint)

        try:
            response = await self._client.delete(url, headers=auth_headers)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            logger.error(f"DELETE error {e.response.status_code}: {e}")
            return {}
        except httpx.RequestError as e:
            logger.error(f"DELETE request error: {e}")
            return {}
    
    # =========================================================================
    # SERIES ENDPOINTS
    # =========================================================================
    
    async def get_series(self, series_ticker: str) -> Optional[KalshiSeries]:
        """
        Get information about a series.
        
        Args:
            series_ticker: Series ticker (e.g., "KXHIGHNY")
            
        Returns:
            KalshiSeries object or None if not found
        """
        data = await self._get(f"/series/{series_ticker}")
        if not data or "series" not in data:
            return None
        
        s = data["series"]
        return KalshiSeries(
            ticker=s.get("ticker", series_ticker),
            title=s.get("title", ""),
            frequency=s.get("frequency", ""),
            category=s.get("category", ""),
        )
    
    # =========================================================================
    # EVENTS ENDPOINTS
    # =========================================================================
    
    async def get_event(self, event_ticker: str) -> Optional[KalshiEvent]:
        """
        Get information about an event.
        
        Args:
            event_ticker: Event ticker (e.g., "KXHIGHNY-25DEC08")
            
        Returns:
            KalshiEvent object or None if not found
        """
        data = await self._get(f"/events/{event_ticker}")
        if not data or "event" not in data:
            return None
        
        e = data["event"]
        return KalshiEvent(
            event_ticker=e.get("ticker", event_ticker),
            series_ticker=e.get("series_ticker", ""),
            title=e.get("title", ""),
            category=e.get("category", ""),
        )
    
    # =========================================================================
    # MARKETS ENDPOINTS
    # =========================================================================
    
    async def list_markets(
        self,
        status: str = "open",
        series_ticker: Optional[str] = None,
        event_ticker: Optional[str] = None,
        limit: int = 1000,
        cursor: Optional[str] = None,
    ) -> tuple[list[KalshiMarket], Optional[str]]:
        """
        List markets with optional filters.
        
        Args:
            status: Market status filter (open, closed, settled)
            series_ticker: Filter by series
            event_ticker: Filter by event
            limit: Maximum markets to return (max 1000)
            cursor: Pagination cursor
            
        Returns:
            Tuple of (list of markets, next cursor or None)
        """
        params = {"status": status, "limit": min(limit, 1000)}
        if series_ticker:
            params["series_ticker"] = series_ticker
        if event_ticker:
            params["event_ticker"] = event_ticker
        if cursor:
            params["cursor"] = cursor
        
        data = await self._get("/markets", params=params)
        if not data or "markets" not in data:
            return [], None
        
        markets = []
        for m in data["markets"]:
            market = self._parse_market(m)
            if market:
                markets.append(market)
                self._markets_cache[market.ticker] = market
        
        next_cursor = data.get("cursor")
        return markets, next_cursor
    
    async def list_all_markets(
        self,
        status: str = "open",
        max_markets: int = 10000,
        on_progress: callable = None,  # Callback for progress updates
    ) -> list[KalshiMarket]:
        """
        Fetch all markets with pagination.
        
        Args:
            status: Market status filter
            max_markets: Maximum total markets to fetch
            on_progress: Optional callback(loaded_count) for progress updates
            
        Returns:
            List of all markets
        """
        all_markets = []
        cursor = None
        
        while len(all_markets) < max_markets:
            markets, next_cursor = await self.list_markets(
                status=status,
                limit=1000,
                cursor=cursor,
            )
            
            if not markets:
                break
            
            all_markets.extend(markets)
            logger.info(f"Kalshi: {len(all_markets)} markets loaded...")
            
            # Report progress
            if on_progress:
                try:
                    on_progress(len(all_markets))
                except:
                    pass
            
            if not next_cursor:
                break
            cursor = next_cursor
            
            # Small delay to avoid rate limiting
            await asyncio.sleep(0.2)
        
        logger.info(f"Kalshi: {len(all_markets)} total markets loaded ✓")
        return all_markets[:max_markets]
    
    async def get_market(self, ticker: str) -> Optional[KalshiMarket]:
        """
        Get a specific market by ticker.
        
        Args:
            ticker: Market ticker
            
        Returns:
            KalshiMarket object or None if not found
        """
        # Check cache first
        if ticker in self._markets_cache:
            return self._markets_cache[ticker]
        
        data = await self._get(f"/markets/{ticker}")
        if not data or "market" not in data:
            return None
        
        market = self._parse_market(data["market"])
        if market:
            self._markets_cache[ticker] = market
        return market
    
    def _parse_market(self, data: dict) -> Optional[KalshiMarket]:
        """Parse market data from API response."""
        try:
            # Prices come in cents, convert to dollars
            yes_price = data.get("yes_price", 0) / 100.0 if data.get("yes_price") else 0.0
            no_price = data.get("no_price", 0) / 100.0 if data.get("no_price") else 0.0
            
            # If no_price not given, derive from yes_price
            if no_price == 0 and yes_price > 0:
                no_price = 1.0 - yes_price
            
            # Parse close time
            close_time = None
            if data.get("close_time"):
                try:
                    close_time = datetime.fromisoformat(data["close_time"].replace("Z", "+00:00"))
                except:
                    pass
            
            return KalshiMarket(
                ticker=data.get("ticker", ""),
                event_ticker=data.get("event_ticker", ""),
                series_ticker=data.get("series_ticker", ""),
                title=data.get("title", ""),
                subtitle=data.get("subtitle", ""),
                yes_price=yes_price,
                no_price=no_price,
                status=data.get("status", ""),
                result=data.get("result"),
                volume=data.get("volume", 0),
                open_interest=data.get("open_interest", 0),
                close_time=close_time,
                category=data.get("category", ""),
            )
        except Exception as e:
            logger.warning(f"Failed to parse Kalshi market: {e}")
            return None
    
    # =========================================================================
    # ORDERBOOK ENDPOINTS
    # =========================================================================
    
    async def get_orderbook(self, ticker: str) -> Optional[KalshiOrderBook]:
        """
        Get order book for a market.
        
        Args:
            ticker: Market ticker
            
        Returns:
            KalshiOrderBook object or None if not found
        """
        data = await self._get(f"/markets/{ticker}/orderbook")
        if not data or "orderbook" not in data:
            return None
        
        ob = data["orderbook"]
        
        # Parse YES bids (prices in cents)
        yes_bids = []
        for level in ob.get("yes", []):
            if len(level) >= 2:
                price_cents = level[0]
                quantity = level[1]
                yes_bids.append(PriceLevel(
                    price=price_cents / 100.0,  # Convert to dollars
                    size=float(quantity)
                ))
        
        # Parse NO bids (prices in cents)
        no_bids = []
        for level in ob.get("no", []):
            if len(level) >= 2:
                price_cents = level[0]
                quantity = level[1]
                no_bids.append(PriceLevel(
                    price=price_cents / 100.0,
                    size=float(quantity)
                ))
        
        # Sort bids descending (best/highest first)
        yes_bids.sort(key=lambda x: x.price, reverse=True)
        no_bids.sort(key=lambda x: x.price, reverse=True)
        
        return KalshiOrderBook(
            ticker=ticker,
            yes_bids=yes_bids,
            no_bids=no_bids,
            timestamp=datetime.utcnow(),
        )
    
    async def get_orderbook_unified(self, ticker: str) -> Optional[OrderBook]:
        """
        Get order book in unified format (compatible with Polymarket).
        
        Args:
            ticker: Market ticker
            
        Returns:
            OrderBook object or None if not found
        """
        kalshi_ob = await self.get_orderbook(ticker)
        if not kalshi_ob:
            return None
        return kalshi_ob.to_unified_orderbook()
    
    # =========================================================================
    # STREAMING (Polling-based for public API)
    # =========================================================================
    
    async def stream_orderbooks(
        self,
        tickers: list[str],
        batch_size: int = 100,
        rotation_delay: float = 2.0,
    ) -> AsyncIterator[tuple[str, OrderBook]]:
        """
        Stream order books for multiple markets using polling.
        
        Args:
            tickers: List of market tickers to stream
            batch_size: Number of markets to fetch per batch
            rotation_delay: Delay between batches in seconds
            
        Yields:
            Tuple of (ticker, OrderBook) for each update
        """
        logger.info(f"Starting Kalshi orderbook stream for {len(tickers)} markets")
        
        while True:
            for i in range(0, len(tickers), batch_size):
                batch = tickers[i:i + batch_size]
                logger.debug(f"Fetching Kalshi orderbooks {i+1}-{min(i+batch_size, len(tickers))} of {len(tickers)}")
                
                # Fetch orderbooks in parallel
                tasks = [self.get_orderbook_unified(ticker) for ticker in batch]
                results = await asyncio.gather(*tasks, return_exceptions=True)
                
                for ticker, result in zip(batch, results):
                    if isinstance(result, Exception):
                        logger.debug(f"Failed to get Kalshi orderbook for {ticker}: {result}")
                        continue
                    if result:
                        yield (ticker, result)
                
                await asyncio.sleep(rotation_delay)
    
    # =========================================================================
    # CATEGORY/SEARCH HELPERS
    # =========================================================================
    
    async def get_markets_by_category(self, category: str) -> list[KalshiMarket]:
        """
        Get all open markets in a category.
        
        Common categories: elections, economics, crypto, tech, entertainment
        """
        # Kalshi API doesn't have a direct category filter, so we fetch all
        # and filter client-side
        all_markets = await self.list_all_markets(status="open")
        return [m for m in all_markets if m.category.lower() == category.lower()]
    
    async def search_markets(self, query: str) -> list[KalshiMarket]:
        """Search markets by title."""
        all_markets = await self.list_all_markets(status="open")
        query_lower = query.lower()
        return [
            m for m in all_markets
            if query_lower in m.title.lower() or query_lower in m.subtitle.lower()
        ]

    # =========================================================================
    # ORDER MANAGEMENT (requires authentication)
    # =========================================================================

    async def place_order(
        self,
        ticker: str,
        side: str,
        action: str,
        count: int,
        order_type: str = "market",
        yes_price: Optional[int] = None,
        no_price: Optional[int] = None,
    ) -> Optional[KalshiOrder]:
        """
        Place an order on Kalshi.

        Args:
            ticker: Market ticker (e.g. "KXBTCD-25DEC31-B65000")
            side: "yes" or "no"
            action: "buy" or "sell"
            count: Number of contracts
            order_type: "market" or "limit"
            yes_price: Limit price for YES side in cents (1-99), required for limit orders
            no_price: Limit price for NO side in cents (1-99)

        Returns:
            KalshiOrder if successful, None on failure.
        """
        if self.dry_run:
            import random
            fake_id = f"dry_{ticker}_{side}_{int(time.time())}_{random.randint(1000,9999)}"
            price_cents = yes_price or no_price or 50
            logger.info(
                f"[DRY RUN] Kalshi order: {action} {count} {side.upper()} on {ticker} "
                f"@ {price_cents}c (market order)"
            )
            return KalshiOrder(
                order_id=fake_id,
                ticker=ticker,
                side=side,
                action=action,
                order_type=order_type,
                count=count,
                yes_price=yes_price,
                no_price=no_price,
                status="filled",
                filled_count=count,
                remaining_count=0,
                avg_price=price_cents / 100.0,
            )

        if not self.can_trade:
            logger.error("Cannot place Kalshi order: missing API credentials")
            return None

        payload: dict = {
            "ticker": ticker,
            "side": side,
            "action": action,
            "type": order_type,
            "count": count,
        }

        if order_type == "limit":
            if side == "yes" and yes_price is not None:
                payload["yes_price"] = yes_price
            elif side == "no" and no_price is not None:
                payload["no_price"] = no_price

        logger.info(
            f"Placing Kalshi order: {action} {count} {side.upper()} on {ticker} "
            f"({'market' if order_type == 'market' else f'limit @ {yes_price or no_price}c'})"
        )

        data = await self._post("/portfolio/orders", payload)
        if not data or "order" in data is False or "error" in data:
            logger.error(f"Kalshi order failed: {data}")
            return None

        return self._parse_order(data.get("order", data))

    async def get_order(self, order_id: str) -> Optional[KalshiOrder]:
        """Fetch the current status of an order."""
        data = await self._get(f"/portfolio/orders/{order_id}")
        if not data or "order" not in data:
            return None
        return self._parse_order(data["order"])

    async def cancel_order(self, order_id: str) -> bool:
        """Cancel a resting order. Returns True if successful."""
        if self.dry_run:
            logger.info(f"[DRY RUN] Cancel Kalshi order {order_id}")
            return True

        data = await self._delete(f"/portfolio/orders/{order_id}")
        return bool(data)

    async def get_balance(self) -> float:
        """Return available balance in dollars."""
        data = await self._get("/portfolio/balance")
        if not data:
            return 0.0
        # Kalshi returns balance in cents
        return data.get("balance", 0) / 100.0

    def _parse_order(self, data: dict) -> KalshiOrder:
        """Parse an order from the API response dict."""
        created_at = datetime.utcnow()
        if data.get("created_time"):
            try:
                created_at = datetime.fromisoformat(
                    data["created_time"].replace("Z", "+00:00")
                )
            except Exception:
                pass

        return KalshiOrder(
            order_id=data.get("order_id", ""),
            ticker=data.get("ticker", ""),
            side=data.get("side", "yes"),
            action=data.get("action", "buy"),
            order_type=data.get("type", "market"),
            count=data.get("count", 0),
            yes_price=data.get("yes_price"),
            no_price=data.get("no_price"),
            status=data.get("status", "resting"),
            filled_count=data.get("filled_count", 0),
            remaining_count=data.get("remaining_count", data.get("count", 0)),
            avg_price=(
                data.get("avg_yes_price", data.get("avg_no_price", 0)) / 100.0
                if data.get("avg_yes_price") or data.get("avg_no_price")
                else None
            ),
            created_at=created_at,
        )

