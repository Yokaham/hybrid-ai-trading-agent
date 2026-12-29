"""Backtests on contiguous bars, where one bar closes at the instant the next one opens."""

from datetime import UTC, datetime, timedelta

import pytest

from hybrid_agent.core.constants import OrderSide, OrderStatus, OrderType
from hybrid_agent.core.models import Bar, InstrumentSpecification, Order
from hybrid_agent.execution.backtest import BacktestConfig, BacktestMetrics, BacktestRunner
from hybrid_agent.execution.brokers.paper import PaperBroker
from hybrid_agent.strategy.base import BaseStrategy, StrategyContext, StrategySignal

_T0 = datetime(2026, 3, 2, tzinfo=UTC)
_SPEC = InstrumentSpecification(
    symbol="XAUUSD", tick_size=0.01, min_volume=1.0, volume_step=1.0, base_currency="XAU"
)
# (open, high, low, close): the first take-profit at 102 is hit during bar 2
_PRICES = [
    (100.0, 100.5, 99.5, 100.0),
    (100.0, 100.5, 99.5, 100.0),
    (100.0, 103.0, 99.5, 101.0),
    (101.0, 101.5, 100.5, 101.0),
    (101.0, 104.0, 100.5, 103.0),
    (103.0, 103.5, 102.5, 103.0),
]


def _bars(gap: timedelta) -> list[Bar]:
    return [
        Bar(
            symbol="XAUUSD",
            start_time=_T0 + timedelta(hours=i) + gap,
            end_time=_T0 + timedelta(hours=i + 1),
            open=o,
            high=h,
            low=low,
            close=c,
            volume=1000.0,
        )
        for i, (o, h, low, c) in enumerate(_PRICES)
    ]


def _order(order_id: str, at: datetime, price: float) -> Order:
    return Order(
        id=order_id,
        symbol="XAUUSD",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=2.0,
        stop_loss_price=price - 5.0,
        take_profit_price=price + 2.0,
        status=OrderStatus.PENDING_RISK,
        created_at=at,
        updated_at=at,
    )


class _EnterOnBars0And2(BaseStrategy):
    """Re-enters on the same bar whose take-profit closes the first trade."""

    def __init__(self) -> None:
        self._bar = -1

    @property
    def name(self) -> str:
        return "enter-0-2"

    def evaluate(
        self, ctx: StrategyContext, spec: InstrumentSpecification
    ) -> StrategySignal | None:
        return None

    def on_bar(self, ctx: StrategyContext, spec: InstrumentSpecification) -> Order | None:
        self._bar += 1
        if self._bar not in (0, 2):
            return None
        return _order(f"entry-{self._bar}", ctx.bar.end_time, float(ctx.bar.close))


def _run(gap: timedelta, commission_rate: float) -> BacktestMetrics:
    config = BacktestConfig(commission_rate=commission_rate, spread_bps=0.0)
    return BacktestRunner(config, _EnterOnBars0And2(), _SPEC).run(_bars(gap))


@pytest.mark.parametrize("commission_rate", [0.0, 0.0002])
def test_exit_at_close_and_entry_at_next_open(commission_rate: float) -> None:
    result = _run(timedelta(0), commission_rate)

    assert result.total_fills == 4
    assert result.closed_trades == 2
    fees = commission_rate * 2.0 * (100.0 + 102.0 + 101.0 + 103.0)
    spread = 2 * 2.0 * 0.01  # both market entries pay the engine's one-tick minimum
    assert result.net_profit == pytest.approx(2.0 * 2.0 + 2.0 * 2.0 - spread - fees, abs=1e-4)
    assert len(result.equity_curve) == len(_PRICES)
    # A tiny pause between bars must not change the outcome
    assert result.net_profit == pytest.approx(
        _run(timedelta(seconds=1), commission_rate).net_profit
    )


def test_order_manager_can_roll_back_with_filled_orders() -> None:
    broker = PaperBroker(specs={"XAUUSD": _SPEC})
    bars = _bars(timedelta(0))
    broker.process_bar(bars[0])
    broker.submit_order(_order("entry", bars[0].end_time, 100.0))
    broker.process_bar(bars[1])

    before = broker.order_manager.snapshot_state()
    broker.order_manager.restore_state(before)

    assert broker.order_manager.get_execution_state("entry").status == OrderStatus.FILLED
    assert broker.order_manager.snapshot_state() == before
