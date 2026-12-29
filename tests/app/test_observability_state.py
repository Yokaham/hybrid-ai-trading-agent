"""Tests that dashboard telemetry matches the state PaperBroker really persists."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from hybrid_agent.app.observability import get_experiment_strategies
from hybrid_agent.cli import default_spec
from hybrid_agent.core.constants import OrderSide, OrderStatus, OrderType
from hybrid_agent.core.models import Bar, Order, Timeframe, VolumeType
from hybrid_agent.execution.backtest.portfolio import AccountingClassification
from hybrid_agent.execution.brokers.paper import PaperBroker

_T0 = datetime(2026, 3, 2, 15, 0, tzinfo=UTC)


def _bar(idx: int, px: float) -> Bar:
    start = _T0 + timedelta(hours=idx)
    return Bar(
        symbol="AAPL",
        start_time=start,
        end_time=start + timedelta(hours=1),
        open=px,
        high=px + 1.0,
        low=px - 1.0,
        close=px,
        volume=1_000_000.0,
        volume_type=VolumeType.REAL_TRADED,
        timeframe=Timeframe.H1,
    )


def _submit(broker: PaperBroker, side: OrderSide) -> None:
    now = _T0 + timedelta(hours=1)
    sign = 1.0 if side == OrderSide.BUY else -1.0
    broker.submit_order(
        Order(
            id="entry",
            symbol="AAPL",
            side=side,
            order_type=OrderType.MARKET,
            quantity=5.0,
            stop_loss_price=100.0 - 10.0 * sign,
            take_profit_price=100.0 + 20.0 * sign,
            status=OrderStatus.APPROVED,
            created_at=now,
            updated_at=now,
        )
    )


def _dashboard_view(broker: PaperBroker, root: Path) -> dict[str, object]:
    exp = root / "exp"
    exp.mkdir(exist_ok=True)
    state = {
        "config": {"account_currency": broker.account_currency},
        "slots": {"strategy_a_technical": {"broker_state": broker.snapshot_paper_state()}},
    }
    (exp / "state.json").write_text(json.dumps(state), encoding="utf-8")
    result = get_experiment_strategies(root, "exp")
    assert result is not None
    return dict(result["strategies"]["strategy_a_technical"])


@pytest.mark.parametrize("side", [OrderSide.BUY, OrderSide.SELL])
def test_open_position_and_protective_orders_are_shown(side: OrderSide, tmp_path: Path) -> None:
    broker = PaperBroker(specs={"AAPL": default_spec("AAPL")})
    broker.process_bar(_bar(0, 100.0))
    _submit(broker, side)

    waiting = _dashboard_view(broker, tmp_path)
    assert waiting["open_positions"] == []
    assert [o["id"] for o in waiting["pending_orders"]] == ["entry"]  # type: ignore[attr-defined]
    assert waiting["reserved_risk"] == pytest.approx(50.0)

    broker.process_bar(_bar(1, 100.0))
    broker.process_bar(_bar(2, 103.0))
    actual = broker.get_positions()[0]
    view = _dashboard_view(broker, tmp_path)

    (shown,) = view["open_positions"]  # type: ignore[misc]
    assert (shown["symbol"], shown["side"], shown["quantity"]) == ("AAPL", side.value, 5.0)
    assert shown["current_price"] == actual.current_price
    assert shown["average_entry_price"] == pytest.approx(actual.average_entry_price)
    assert shown["unrealized_pnl"] == pytest.approx(actual.unrealized_pnl)
    assert len(view["pending_orders"]) == 2  # type: ignore[arg-type]
    assert view["cash_balance"] == pytest.approx(broker.get_cash_balance())


def test_reserved_cash_and_account_currency(tmp_path: Path) -> None:
    broker = PaperBroker(
        specs={"AAPL": default_spec("AAPL")},
        accounting_classification=AccountingClassification.CASH_EQUITY,
        commission_rate=0.001,
    )
    broker.process_bar(_bar(0, 100.0))
    _submit(broker, OrderSide.BUY)

    view = _dashboard_view(broker, tmp_path)
    expected = 5 * 100.0 * 1.02 * 1.001  # quantity x price x slippage allowance x fee
    assert view["cash_balance"] == 10_000.0
    assert view["reserved_cash"] == pytest.approx(expected)
    assert view["available_cash"] == pytest.approx(10_000.0 - expected)
