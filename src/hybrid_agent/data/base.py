"""Market data provider interfaces and abstractions."""

import math
from abc import ABC, abstractmethod
from datetime import datetime, timedelta

from hybrid_agent.core.models import Bar, Quote, Tick, Timeframe

# Shortest regular session among supported markets (US equities, 6.5h); markets that trade
# longer simply return more bars than requested.
_MIN_SESSION_SECONDS = 6.5 * 3600.0
_HOLIDAY_BUFFER_DAYS = 4


def lookback_start(end: datetime, timeframe: Timeframe, bar_count: int) -> datetime:
    """Return a start time early enough for `bar_count` bars despite nights, weekends & holidays."""
    if bar_count <= 0:
        raise ValueError(f"bar_count must be positive, got {bar_count}")
    step = timeframe.timedelta
    if step >= timedelta(days=7):
        return end - step * (bar_count + 1)
    session_seconds = min(step.total_seconds(), _MIN_SESSION_SECONDS)
    trading_days = math.ceil(bar_count * session_seconds / _MIN_SESSION_SECONDS)
    calendar_days = math.ceil(trading_days * 7 / 5) + _HOLIDAY_BUFFER_DAYS
    return end - timedelta(days=calendar_days)


class ProviderError(Exception):
    """Base exception for market data provider errors."""


class ProviderConnectionError(ProviderError):
    """Network, connection, or remote service failure when communicating with provider."""


class ProviderRateLimitError(ProviderError):
    """Rate limit or request quota exceeded on provider API."""


class MarketDataProvider(ABC):
    """Abstract base class for all market data providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Returns provider identification name."""
        raise NotImplementedError


class HistoricalMarketDataProvider(MarketDataProvider):
    """Abstract interface defining required capabilities for historical market data retrieval."""

    @abstractmethod
    def get_historical_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
    ) -> list[Bar]:
        """
        Retrieves historical OHLCV bars for the specified instrument and timeframe.
        start and end must be timezone-aware UTC datetimes with end > start.
        """
        raise NotImplementedError

    @abstractmethod
    def is_available(self) -> bool:
        """Checks whether the historical data service is reachable and responsive."""
        raise NotImplementedError


class LiveMarketDataProvider(MarketDataProvider):
    """Abstract interface for streaming live or simulated current market data."""

    @abstractmethod
    def connect(self) -> None:
        """Establishes connection to the data feed."""
        raise NotImplementedError

    @abstractmethod
    def disconnect(self) -> None:
        """Closes connection to the data feed cleanly."""
        raise NotImplementedError

    @abstractmethod
    def is_connected(self) -> bool:
        """Returns True if the feed is active and connected."""
        raise NotImplementedError

    @abstractmethod
    def subscribe(self, symbols: list[str]) -> None:
        """Subscribes to live quotes/ticks for the given symbols."""
        raise NotImplementedError

    @abstractmethod
    def unsubscribe(self, symbols: list[str]) -> None:
        """Unsubscribes from live quotes/ticks for the given symbols."""
        raise NotImplementedError

    @abstractmethod
    def get_latest_quote(self, symbol: str) -> Quote | None:
        """Returns the most recent Quote snapshot for the symbol, or None if unavailable."""
        raise NotImplementedError

    @abstractmethod
    def get_latest_tick(self, symbol: str) -> Tick | None:
        """Returns the most recent Tick for the symbol, or None if unavailable."""
        raise NotImplementedError
