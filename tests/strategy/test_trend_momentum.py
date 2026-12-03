"""Unit tests for TrendMomentumStrategy."""

from datetime import UTC, datetime, timedelta

from hybrid_agent.core.constants import OrderSide, OrderType
from hybrid_agent.core.models import Bar, InstrumentSpecification, Position
from hybrid_agent.strategy import SignalDirection, StrategyContext, TrendMomentumStrategy


def _make_spec(symbol: str = "EURUSD") -> InstrumentSpecification:
    return InstrumentSpecification(
        symbol=symbol,
        tick_size=0.0001,
        contract_size=1.0,
        min_volume=100.0,
        volume_step=100.0,
        price_precision=5,
        profit_currency="USD",
        quote_currency="USD",
        base_currency="EUR",
    )


def _make_bar(close: float = 1.1000) -> Bar:
    t0 = datetime(2025, 1, 10, 12, 0, tzinfo=UTC)
    return Bar(
        symbol="EURUSD",
        start_time=t0,
        end_time=t0 + timedelta(hours=1),
        open=close - 0.001,
        high=close + 0.002,
        low=close - 0.002,
        close=close,
        volume=1000.0,
    )


def test_trend_momentum_generates_long_order_with_brackets() -> None:
    strat = TrendMomentumStrategy()
    spec = _make_spec()
    bar = _make_bar(1.1000)
    ctx = StrategyContext(
        symbol="EURUSD",
        bar=bar,
        features={
            "ema_20": 1.0950,
            "sma_50": 1.0900,
            "macd_hist": 0.0005,
            "rsi_14": 58.0,
            "atr_14": 0.0020,
            "adx_14": 25.0,
        },
        position=None,
        equity=10_000.0,
        sentiment_score=0.2,
    )

    sig = strat.evaluate(ctx, spec)
    assert sig is not None
    assert sig.direction == SignalDirection.LONG
    assert sig.side == OrderSide.BUY
    assert sig.stop_loss_price is not None and sig.stop_loss_price < 1.1000
    assert sig.take_profit_price is not None and sig.take_profit_price > 1.1000

    order = strat.on_bar(ctx, spec)
    assert order is not None
    assert order.order_type == OrderType.MARKET
    assert order.side == OrderSide.BUY
    assert order.quantity >= spec.min_volume
    assert order.stop_loss_price == sig.stop_loss_price
    assert order.take_profit_price == sig.take_profit_price


def test_trend_momentum_generates_short_order_when_allowed() -> None:
    strat = TrendMomentumStrategy()
    spec = _make_spec()
    bar = _make_bar(1.0800)
    ctx = StrategyContext(
        symbol="EURUSD",
        bar=bar,
        features={
            "ema_20": 1.0850,
            "sma_50": 1.0900,
            "macd_hist": -0.0005,
            "rsi_14": 42.0,
            "atr_14": 0.0020,
            "adx_14": 28.0,
        },
        position=None,
        equity=10_000.0,
        sentiment_score=-0.1,
        allow_short=True,
    )

    order = strat.on_bar(ctx, spec)
    assert order is not None
    assert order.side == OrderSide.SELL
    assert order.stop_loss_price is not None and order.stop_loss_price > 1.0800
    assert order.take_profit_price is not None and order.take_profit_price < 1.0800


def test_trend_momentum_skips_when_position_open_or_sentiment_vetoed() -> None:
    strat = TrendMomentumStrategy(sentiment_veto_threshold=0.3)
    spec = _make_spec()
    bar = _make_bar(1.1000)
    bullish_features = {
        "ema_20": 1.0950,
        "sma_50": 1.0900,
        "macd_hist": 0.0005,
        "rsi_14": 58.0,
        "atr_14": 0.0020,
        "adx_14": 25.0,
    }

    # Adverse sentiment vetoes long entry
    vetoed_ctx = StrategyContext(
        symbol="EURUSD",
        bar=bar,
        features=bullish_features,
        position=None,
        equity=10_000.0,
        sentiment_score=-0.6,
    )
    assert strat.on_bar(vetoed_ctx, spec) is None

    # Open position prevents duplicate entry
    open_pos = Position(
        symbol="EURUSD",
        side=OrderSide.BUY,
        quantity=100.0,
        average_entry_price=1.0980,
        current_price=1.1000,
    )
    open_ctx = StrategyContext(
        symbol="EURUSD",
        bar=bar,
        features=bullish_features,
        position=open_pos,
        equity=10_000.0,
        sentiment_score=0.2,
    )
    assert strat.on_bar(open_ctx, spec) is None
