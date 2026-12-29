"""Market-sourced exchange rates for instruments that do not settle in the account currency."""

import logging
import math
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from hybrid_agent.core.constants import CurrencyConversionError
from hybrid_agent.core.models import (
    Bar,
    InstrumentSpecification,
    Timeframe,
    validate_utc_timestamp,
)
from hybrid_agent.data.base import HistoricalMarketDataProvider
from hybrid_agent.execution.backtest.portfolio.currency import (
    ConversionResult,
    DuplicateFXObservationError,
    FXRateObservation,
    TimestampedCurrencyConverter,
)
from hybrid_agent.execution.base import BaseBroker
from hybrid_agent.risk.policy import CurrencyConverter

logger = logging.getLogger(__name__)

# FX markets close from Friday to Sunday, plus the odd holiday
FX_MAX_AGE = timedelta(days=5)
_REFRESH_AFTER = timedelta(hours=2)
_RETRY_SECONDS = 60.0

# Market convention for which currency is quoted first (USDJPY, not JPYUSD)
_QUOTE_PRIORITY = ("EUR", "GBP", "AUD", "NZD", "USD", "CAD", "CHF", "JPY")

RateFetcher = Callable[[str, datetime], Sequence[Bar]]


def conventional_pair(first: str, second: str) -> tuple[str, str]:
    """Order two currencies as (base, quote) the way brokers and data vendors list them."""

    def rank(currency: str) -> int:
        if currency in _QUOTE_PRIORITY:
            return _QUOTE_PRIORITY.index(currency)
        return len(_QUOTE_PRIORITY)

    return (first, second) if rank(first) <= rank(second) else (second, first)


def _quotes_account_currency(spec: InstrumentSpecification, account_currency: str) -> bool:
    """True for pairs such as USDJPY on a USD account, whose price is itself the rate needed."""
    base, quote = spec.base_currency.upper(), spec.profit_currency.upper()
    letters = "".join(ch for ch in spec.symbol.upper() if ch.isalpha())
    return base == account_currency.upper() != quote and base + quote in letters


def own_price_rates(
    bars: Sequence[Bar], spec: InstrumentSpecification, account_currency: str
) -> tuple[FXRateObservation, ...]:
    """Read rates off the instrument itself when it quotes the account currency (USDJPY for USD)."""
    if not _quotes_account_currency(spec, account_currency):
        return ()
    return _bars_to_rates(bars, spec.base_currency, spec.profit_currency)


def _bars_to_rates(bars: Sequence[Bar], base: str, quote: str) -> tuple[FXRateObservation, ...]:
    return tuple(
        FXRateObservation(base, quote, Decimal(str(b.close)), b.end_time, source=b.symbol)
        for b in bars
    )


def historical_fx_rates(
    provider: HistoricalMarketDataProvider,
    spec: InstrumentSpecification,
    account_currency: str,
    timeframe: Timeframe,
    start: datetime,
    end: datetime,
) -> tuple[FXRateObservation, ...]:
    """Fetch the rates a backtest needs; empty when the instrument's own prices are enough."""
    account, profit = account_currency.upper(), spec.profit_currency.upper()
    if account == profit or _quotes_account_currency(spec, account):
        return ()
    base, quote = conventional_pair(profit, account)
    bars = provider.get_historical_bars(base + quote, timeframe, start - FX_MAX_AGE, end)
    return _bars_to_rates(bars, base, quote)


class MarketFXConverter(TimestampedCurrencyConverter):
    """Timestamped converter that fetches missing or ageing rates on demand.

    Still fails closed: without a rate from the last few days, conversion raises.
    """

    def __init__(self, account_currency: str, fetch: RateFetcher | None = None) -> None:
        super().__init__(default_max_age=FX_MAX_AGE, pivot_currency=account_currency)
        self._fetch = fetch
        self._next_fetch: dict[tuple[str, str, datetime], float] = {}

    def record(self, observations: Sequence[FXRateObservation]) -> None:
        """Add rates, keeping the first one seen for any given timestamp."""
        for obs in observations:
            try:
                self.add_rate(obs)
            except DuplicateFXObservationError:
                continue

    def latest_rates(self) -> list[FXRateObservation]:
        """Return the newest rate of every known pair."""
        return [observations[-1] for observations in self._rates.values() if observations]

    def convert(
        self,
        amount: Decimal,
        from_currency: str,
        to_currency: str,
        as_of: datetime,
        max_age: timedelta | None = None,
    ) -> ConversionResult:
        src, dst = from_currency.strip().upper(), to_currency.strip().upper()
        if src != dst and self._fetch is not None:
            self._refresh(*conventional_pair(src, dst), validate_utc_timestamp(as_of))
        return super().convert(amount, src, dst, as_of, max_age)

    def _refresh(self, base: str, quote: str, as_of: datetime) -> None:
        assert self._fetch is not None
        known = self._get_latest_rate_before(base, quote, as_of)
        if known is not None and as_of - known.timestamp < _REFRESH_AFTER:
            return
        # At most one successful fetch per pair and hour, so weekends do not hammer the source
        key = (base, quote, as_of.replace(minute=0, second=0, microsecond=0))
        if time.monotonic() < self._next_fetch.get(key, -math.inf):
            return
        self._next_fetch[key] = time.monotonic() + _RETRY_SECONDS
        try:
            bars = self._fetch(base + quote, as_of)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not fetch %s/%s exchange rate: %s", base, quote, exc)
            return
        if bars:
            self.record(_bars_to_rates(bars, base, quote))
            self._next_fetch[key] = math.inf


class LiveCurrencyAdapter(CurrencyConverter):
    """Lets RiskEngine use timestamped market rates at the current time."""

    def __init__(self, converter: TimestampedCurrencyConverter) -> None:
        self._converter = converter

    def convert(self, amount: float, from_currency: str, to_currency: str) -> float:
        if not math.isfinite(amount):
            raise CurrencyConversionError(f"Cannot convert non-finite amount: {amount}")
        result = self._converter.convert(
            Decimal(str(amount)), from_currency, to_currency, datetime.now(UTC)
        )
        return float(result.converted_amount)

    def observe_bar(self, bar: Bar, spec: InstrumentSpecification) -> None:
        if isinstance(self._converter, MarketFXConverter):
            self._converter.record(own_price_rates([bar], spec, self._converter.pivot_currency))


def currency_converter_for(broker: BaseBroker, account_currency: str = "USD") -> CurrencyConverter:
    """Build the RiskEngine converter that takes its rates from the connected broker."""
    existing = getattr(broker, "converter", None)
    if isinstance(existing, MarketFXConverter):
        return LiveCurrencyAdapter(existing)
    get_bars = getattr(broker, "get_latest_bars", None)
    fetch: RateFetcher | None = None
    if callable(get_bars):

        def fetch(pair: str, as_of: datetime) -> Sequence[Bar]:
            bars: Sequence[Bar] = get_bars(pair, Timeframe.H1, 120)
            return bars

    return LiveCurrencyAdapter(MarketFXConverter(account_currency, fetch))
