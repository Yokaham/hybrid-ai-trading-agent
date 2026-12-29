"""Tests for Milestone D broker safety, limit routing, idempotency, and recovery."""

import re
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from hybrid_agent.app.desktop import AccountLinkParams
from hybrid_agent.app.web import WebBotRuntime
from hybrid_agent.core.constants import OrderSide, OrderStatus, OrderType
from hybrid_agent.core.models import Order
from hybrid_agent.execution.brokers.alpaca import AlpacaBroker, AlpacaConfig
from hybrid_agent.execution.brokers.ccxt_broker import CCXTBroker, CCXTConfig
from hybrid_agent.execution.brokers.mt5 import MT5Broker, MT5Config


def _sample_limit_order() -> Order:
    now = datetime.now(UTC)
    return Order(
        id="ord-lim-1",
        symbol="AAPL",
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        quantity=10.0,
        limit_price=150.0,
        status=OrderStatus.APPROVED,
        created_at=now,
        updated_at=now,
    )


def test_mt5_limit_routing_partial_fill_and_idempotency() -> None:
    mock_mt5 = MagicMock()
    mock_mt5.TRADE_ACTION_PENDING = 5
    mock_mt5.TRADE_ACTION_DEAL = 1
    mock_mt5.ORDER_TYPE_BUY_LIMIT = 2
    mock_mt5.TRADE_RETCODE_DONE = 10009
    mock_mt5.TRADE_RETCODE_PLACED = 10008
    mock_mt5.symbol_info_tick.return_value = SimpleNamespace(ask=151.0, bid=150.5)
    mock_mt5.order_send.return_value = SimpleNamespace(
        retcode=10008, order=998877, volume=0.0, price=150.0
    )

    broker = MT5Broker(MT5Config(require_demo_account=True), client=mock_mt5)
    res = broker.submit_order(_sample_limit_order())
    assert res.status == OrderStatus.SUBMITTED  # NOT prematurely FILLED
    req = mock_mt5.order_send.call_args[0][0]
    assert req["action"] == 5
    assert req["type"] == 2
    assert broker._broker_order_ids["ord-lim-1"] == "998877"

    # Duplicate submit is idempotent (no second order_send)
    broker.submit_order(_sample_limit_order())
    assert mock_mt5.order_send.call_count == 1

    # Market partial fill stays SUBMITTED (not FILLED)
    now = datetime.now(UTC)
    mkt = Order(
        id="ord-mkt-part",
        symbol="AAPL",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=10.0,
        status=OrderStatus.APPROVED,
        created_at=now,
        updated_at=now,
    )
    mock_mt5.order_send.return_value = SimpleNamespace(
        retcode=10009, order=998878, volume=4.0, price=151.0
    )
    res_part = broker.submit_order(mkt)
    assert res_part.status == OrderStatus.SUBMITTED


def test_alpaca_live_blocked_and_idempotency() -> None:
    with pytest.raises(RuntimeError, match="SAFETY BLOCK"):
        AlpacaBroker(AlpacaConfig(api_key="k", api_secret="s", paper=False))

    broker = AlpacaBroker(AlpacaConfig(api_key="k", api_secret="s", paper=True))
    calls: list[tuple[str, str]] = []

    def fake_req(base: str, path: str, *, method: str = "GET", payload: object = None) -> object:
        calls.append((method, path))
        return {"id": "alp-123", "status": "accepted"}

    broker._request = fake_req  # type: ignore[method-assign]
    res = broker.submit_order(_sample_limit_order())
    assert res.status == OrderStatus.SUBMITTED
    assert broker._broker_order_ids["ord-lim-1"] == "alp-123"
    broker.submit_order(_sample_limit_order())
    assert len(calls) == 1  # idempotent


def test_ccxt_live_blocked_and_idempotency() -> None:
    with pytest.raises(RuntimeError, match="SAFETY BLOCK"):
        CCXTBroker(CCXTConfig(sandbox=False))

    mock_ex = MagicMock()
    mock_ex.create_order.return_value = {"id": "ccxt-99", "status": "open"}
    broker = CCXTBroker(CCXTConfig(sandbox=True), client=mock_ex)
    res = broker.submit_order(_sample_limit_order())
    assert res.status == OrderStatus.SUBMITTED
    assert broker._broker_order_ids["ord-lim-1"] == "ccxt-99"
    broker.submit_order(_sample_limit_order())
    assert mock_ex.create_order.call_count == 1


def _protected_order(stop_loss: float | None = 95.0, take_profit: float | None = 110.0) -> Order:
    now = datetime.now(UTC)
    return Order(
        id="ord-protected",
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=0.01,
        stop_loss_price=stop_loss,
        take_profit_price=take_profit,
        status=OrderStatus.APPROVED,
        created_at=now,
        updated_at=now,
    )


@pytest.mark.parametrize(
    ("stop_loss", "take_profit", "expected"),
    [
        (95.0, 110.0, {"stopLoss": {"triggerPrice": 95.0}, "takeProfit": {"triggerPrice": 110.0}}),
        (95.0, None, {"stopLoss": {"triggerPrice": 95.0}}),
        (None, 110.0, {"takeProfit": {"triggerPrice": 110.0}}),
    ],
)
def test_ccxt_attaches_protective_exits(
    stop_loss: float | None, take_profit: float | None, expected: dict[str, object]
) -> None:
    mock_ex = MagicMock()
    mock_ex.feature_value.return_value = {"price": True}
    mock_ex.create_order.return_value = {"id": "ccxt-1", "status": "open"}
    CCXTBroker(client=mock_ex).submit_order(_protected_order(stop_loss, take_profit))
    params = mock_ex.create_order.call_args.kwargs["params"]
    assert params == {"clientOrderId": "ord-protected", **expected}


@pytest.mark.parametrize("support", [None, False])
def test_ccxt_refuses_order_when_exits_cannot_be_attached(support: object) -> None:
    mock_ex = MagicMock()
    mock_ex.feature_value.return_value = support
    broker = CCXTBroker(client=mock_ex)
    with pytest.raises(RuntimeError, match="SAFETY BLOCK"):
        broker.submit_order(_protected_order())
    mock_ex.create_order.assert_not_called()
    assert "ord-protected" not in broker._broker_order_ids


def test_default_crypto_exchange_supports_attached_exits() -> None:
    """The default exchange must be one the broker will actually place protected orders on."""
    ccxt = pytest.importorskip("ccxt")
    exchange_id = CCXTConfig().exchange_id
    assert AccountLinkParams(broker_type="ccxt").exchange_id == exchange_id
    exchange = getattr(ccxt, exchange_id)()
    assert exchange.feature_value_by_type(
        "swap", "linear", "createOrder", "attachedStopLossTakeProfit"
    )


def test_web_connect_defaults_to_same_crypto_exchange() -> None:
    runtime = WebBotRuntime(api_token="t")
    with patch.object(runtime.controller, "link_account", return_value=1.0) as link:
        runtime.connect({"broker_type": "ccxt", "symbols": ["BTC/USDT:USDT"]})
    assert link.call_args.args[0].exchange_id == CCXTConfig().exchange_id


def test_ccxt_client_order_id_is_exchange_safe() -> None:
    mock_ex = MagicMock()
    mock_ex.create_order.return_value = {"id": "ccxt-1", "status": "open"}
    broker = CCXTBroker(client=mock_ex)
    order = _protected_order().model_copy(
        update={"id": "scalp-1000PEPE/USDT:USDT-1234567-5d38e8", "symbol": "1000PEPE/USDT:USDT"}
    )
    broker.submit_order(order)
    sent = mock_ex.create_order.call_args.kwargs["params"]["clientOrderId"]
    assert re.fullmatch(r"[A-Za-z0-9_-]{1,36}", sent)
    assert sent.endswith("-1234567-5d38e8")
    assert broker._broker_order_ids[order.id] == "ccxt-1"
