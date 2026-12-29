"""Tests that instruments priced in another currency are sized, charged and reported in USD."""

import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from hybrid_agent.app.observability import get_experiment_strategies
from hybrid_agent.cli import default_spec
from hybrid_agent.config.settings import AppSettings
from hybrid_agent.core.constants import CurrencyConversionError, OrderSide, OrderStatus, OrderType
from hybrid_agent.core.models import (
    Bar,
    InstrumentSpecification,
    Order,
    Timeframe,
    VolumeType,
)
from hybrid_agent.execution.backtest.runner import BacktestConfig, BacktestRunner
from hybrid_agent.execution.brokers.paper import PaperBroker
from hybrid_agent.execution.fx import (
    MarketFXConverter,
    conventional_pair,
    currency_converter_for,
    historical_fx_rates,
    own_price_rates,
)
from hybrid_agent.execution.live_runner import LiveTradingAgent
from hybrid_agent.risk.policy import RiskEngine
from hybrid_agent.strategy.base import BaseStrategy, StrategyContext, StrategySignal
from hybrid_agent.strategy.trend_momentum import TrendMomentumStrategy

_NOW = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
_T0 = _NOW - timedelta(hours=80)


def _bar(symbol: str, idx: int, px: float, start: datetime = _T0) -> Bar:
    begin = start + timedelta(hours=idx)
    return Bar(
        symbol=symbol,
        start_time=begin,
        end_time=begin + timedelta(hours=1),
        open=px,
        high=px * 1.0001,
        low=px * 0.9999,
        close=px,
        volume=1e9,
        volume_type=VolumeType.REAL_TRADED,
        timeframe=Timeframe.H1,
    )


class _Provider:
    """Serves flat hourly prices per symbol and counts requests."""

    def __init__(self, prices: dict[str, float]) -> None:
        self.prices = prices
        self.requests: list[str] = []

    def get_historical_bars(
        self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime
    ) -> list[Bar]:
        self.requests.append(symbol)
        px = self.prices[symbol]
        return [b for i in range(80) if (b := _bar(symbol, i, px)).end_time <= end]


class _ForcedLong(BaseStrategy):
    """Real TrendMomentum sizing on a made-up bullish setup."""

    @property
    def name(self) -> str:
        return "forced"

    def evaluate(
        self, ctx: StrategyContext, spec: InstrumentSpecification
    ) -> StrategySignal | None:
        return None

    def on_bar(self, ctx: StrategyContext, spec: InstrumentSpecification) -> Order | None:
        if ctx.position is not None:
            return None
        px = float(ctx.bar.close)
        assert isinstance(ctx.features, dict)
        ctx.features.update(
            ema_20=px * 0.98,
            sma_50=px * 0.95,
            macd_hist=1.0,
            rsi_14=60.0,
            atr_14=px * 0.01,
            adx_14=30.0,
        )
        return TrendMomentumStrategy().on_bar(ctx, spec)


def _agent(broker: PaperBroker, symbol: str) -> LiveTradingAgent:
    return LiveTradingAgent(
        broker=broker,
        strategy=_ForcedLong(),
        risk_engine=RiskEngine(AppSettings(), currency_converter_for(broker)),
        specs=broker.specs,
        timeframe=Timeframe.H1,
    )


def _order(symbol: str, side: OrderSide, qty: float, px: float, idx: int) -> Order:
    at = _T0 + timedelta(hours=idx + 1)
    sign = 1.0 if side == OrderSide.BUY else -1.0
    return Order(
        id=f"o{idx}",
        symbol=symbol,
        side=side,
        order_type=OrderType.MARKET,
        quantity=qty,
        stop_loss_price=px * (1 - 0.05 * sign),
        take_profit_price=px * (1 + 0.5 * sign),
        status=OrderStatus.APPROVED,
        created_at=at,
        updated_at=at,
    )


@pytest.mark.parametrize(
    ("symbol", "currency"),
    [
        ("USDJPY", "JPY"),
        ("EURJPY", "JPY"),
        ("USDJPYm", "JPY"),
        ("USDJPY=X", "JPY"),
        ("BTC-JPY", "JPY"),
        ("USDCHF", "CHF"),
        ("EURUSD", "USD"),
        ("XAUUSD", "USD"),
        ("BTC-USD", "USD"),
        ("BTC/USDT:USDT", "USD"),
        ("AAPL", "USD"),
        ("BRK-B", "USD"),
        ("MARUTI.NS", "USD"),
    ],
)
def test_default_spec_uses_the_quote_currency(symbol: str, currency: str) -> None:
    spec = default_spec(symbol)
    assert (spec.profit_currency, spec.quote_currency) == (currency, currency)


def test_pairs_follow_market_convention() -> None:
    assert conventional_pair("JPY", "USD") == ("USD", "JPY")
    assert conventional_pair("USD", "GBP") == ("GBP", "USD")
    assert conventional_pair("INR", "USD") == ("USD", "INR")


@pytest.mark.parametrize(
    ("symbol", "price", "usd_per_quote", "fetched"),
    [
        ("USDJPY", 150.0, 1 / 150, set()),
        ("EURJPY", 165.0, 1 / 150, {"USDJPY"}),
        ("EURGBP", 0.85, 1.25, {"GBPUSD"}),
        ("EURUSD", 1.1, 1.0, set()),
    ],
)
def test_live_order_is_sized_in_usd(
    symbol: str, price: float, usd_per_quote: float, fetched: set[str]
) -> None:
    provider = _Provider({symbol: price, "USDJPY": 150.0, "GBPUSD": 1.25})
    broker = PaperBroker(
        specs={symbol: default_spec(symbol)},
        data_provider=provider,  # type: ignore[arg-type]
    )
    (order,) = _agent(broker, symbol).run_once([symbol])

    notional_usd = order.quantity * price * usd_per_quote
    assert notional_usd == pytest.approx(800.0, rel=0.01)  # strategy cap: 8% of 10,000 USD
    assert set(provider.requests) - {symbol} == fetched
    (reservation,) = broker.snapshot_paper_state()["risk_reservations"]
    assert order.stop_loss_price is not None
    risk_usd = (price - order.stop_loss_price) * order.quantity * usd_per_quote
    assert float(reservation["monetary_risk"]) == pytest.approx(risk_usd)


def test_order_is_not_sent_without_an_exchange_rate() -> None:
    provider = _Provider({"EURJPY": 165.0})  # USDJPY lookup fails
    broker = PaperBroker(
        specs={"EURJPY": default_spec("EURJPY")},
        data_provider=provider,  # type: ignore[arg-type]
    )
    assert _agent(broker, "EURJPY").run_once(["EURJPY"]) == []
    assert provider.requests.count("USDJPY") == 1  # failed lookups are not hammered
    with pytest.raises(CurrencyConversionError):
        broker.converter.convert(Decimal(1), "JPY", "USD", _NOW)


def test_yen_profit_fees_and_dashboard_are_in_usd(tmp_path: Path) -> None:
    broker = PaperBroker(
        specs={"USDJPY": default_spec("USDJPY")}, commission_rate=0.001, spread_bps=0.0
    )
    broker.process_bar(_bar("USDJPY", 0, 150.0))
    broker.submit_order(_order("USDJPY", OrderSide.BUY, 1000.0, 150.0, 0))
    broker.process_bar(_bar("USDJPY", 1, 150.0))
    broker.process_bar(_bar("USDJPY", 2, 153.0))

    (pos,) = broker.get_positions()
    assert pos.unrealized_pnl == pytest.approx(3.0 * 1000 / 153, rel=1e-3)  # not 3,000

    exp = tmp_path / "exp"
    exp.mkdir()
    saved = json.loads(json.dumps(broker.snapshot_paper_state()))
    state = {"slots": {"strategy_a_technical": {"broker_state": saved}}}
    (exp / "state.json").write_text(json.dumps(state), encoding="utf-8")
    view = get_experiment_strategies(tmp_path, "exp")
    assert view is not None
    (shown,) = view["strategies"]["strategy_a_technical"]["open_positions"]
    assert shown["unrealized_pnl"] == pytest.approx(pos.unrealized_pnl)

    # A restarted broker can value the position before it sees a new bar
    restored = PaperBroker(specs=broker.specs)
    restored.restore_paper_state(saved)
    assert restored.get_equity() == pytest.approx(broker.get_equity())

    broker.submit_order(_order("USDJPY", OrderSide.SELL, 1000.0, 153.0, 2))
    broker.process_bar(_bar("USDJPY", 3, 153.0))
    (trade,) = broker.get_closed_trades()
    assert trade["gross_pnl"] == pytest.approx(3.0 * 1000 / 153, rel=1e-3)
    assert trade["commission"] == pytest.approx(2.0, rel=0.01)  # 0.1% of ~1,000 USD, twice
    assert broker.get_equity() == pytest.approx(10_000 + trade["pnl"], abs=0.05)
    assert broker.get_cash_balance() == pytest.approx(broker.get_equity())


def test_rates_survive_a_weekend_but_not_longer() -> None:
    spec = default_spec("USDJPY")
    converter = MarketFXConverter("USD")
    friday = datetime(2026, 3, 6, 21, 0, tzinfo=UTC)
    converter.record(own_price_rates([_bar("USDJPY", 0, 150.0, friday)], spec, "USD"))
    sunday = friday + timedelta(days=2)
    assert converter.convert(Decimal(300), "JPY", "USD", sunday).converted_amount == Decimal(2)
    with pytest.raises(CurrencyConversionError):
        converter.convert(Decimal(300), "JPY", "USD", friday + timedelta(days=8))


def test_only_a_real_currency_pair_supplies_its_own_rate() -> None:
    index = default_spec("USDJPY").model_copy(update={"symbol": "JP225"})
    assert own_price_rates([_bar("JP225", 0, 40_000.0)], index, "USD") == ()


class _BuyThenHold(BaseStrategy):
    def __init__(self) -> None:
        self.quantities: list[float] = []

    @property
    def name(self) -> str:
        return "buy-then-hold"

    def evaluate(
        self, ctx: StrategyContext, spec: InstrumentSpecification
    ) -> StrategySignal | None:
        return None

    def on_bar(self, ctx: StrategyContext, spec: InstrumentSpecification) -> Order | None:
        if self.quantities or ctx.position is not None:
            return None
        px = float(ctx.bar.close)
        qty = float(int(ctx.equity * 0.09 / (px * ctx.fx_rate)))
        self.quantities.append(qty)
        order = _order(ctx.symbol, OrderSide.BUY, qty, px, 0)
        return order.model_copy(
            update={
                "status": OrderStatus.PENDING_RISK,
                "take_profit_price": px * 1.01,
                "created_at": ctx.bar.end_time,
                "updated_at": ctx.bar.end_time,
            }
        )


def _run_backtest(symbol: str, prices: Sequence[float], cfg: BacktestConfig) -> tuple[float, float]:
    strat = _BuyThenHold()
    bars = [_bar(symbol, i, px) for i, px in enumerate(prices)]
    result = BacktestRunner(cfg, strat, default_spec(symbol)).run(bars)
    assert result.closed_trades == 1
    # Trade P&L uses the rate at the fill, final equity the last rate: close, not identical
    assert result.net_profit == pytest.approx(result.expectancy, rel=0.03)
    return strat.quantities[0], result.net_profit


def test_backtest_of_yen_pair_reports_usd() -> None:
    qty, profit = _run_backtest("USDJPY", [150.0] * 5 + [153.0] * 5, BacktestConfig(spread_bps=0.0))
    assert qty == pytest.approx(900, abs=1)
    assert 8.0 < profit < 20.0  # 1-2% of 900 USD; it was four-digit "dollars" of yen before


def test_backtest_of_yen_cross_needs_and_uses_usdjpy() -> None:
    spec = default_spec("EURJPY")
    prices = [165.0] * 5 + [168.3] * 5
    with pytest.raises(CurrencyConversionError):
        _run_backtest("EURJPY", prices, BacktestConfig())
    rates = historical_fx_rates(
        _Provider({"USDJPY": 150.0}),  # type: ignore[arg-type]
        spec,
        "USD",
        Timeframe.H1,
        _T0,
        _NOW,
    )
    # The first signal comes at the end of bar 0, when the first rate is known
    qty, profit = _run_backtest("EURJPY", prices, BacktestConfig(spread_bps=0.0, fx_rates=rates))
    assert qty * 165 / 150 == pytest.approx(900, abs=2)
    assert 8.0 < profit < 20.0
