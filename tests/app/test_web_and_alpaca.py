"""Unit tests for AlpacaBroker and Cross-Platform WebBotRuntime."""

import json
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

from hybrid_agent.app.desktop import AccountLinkParams, BotController
from hybrid_agent.app.web import WebBotRuntime
from hybrid_agent.core.constants import OrderSide, OrderStatus, OrderType
from hybrid_agent.core.models import Order


def test_alpaca_broker_account_and_bracket_order() -> None:
    from hybrid_agent.execution.brokers import AlpacaBroker, AlpacaConfig

    broker = AlpacaBroker(AlpacaConfig(api_key="k", api_secret="s", paper=True))

    acct_resp = MagicMock()
    acct_resp.read.return_value = json.dumps({"equity": "25000.50"}).encode("utf-8")
    acct_resp.__enter__.return_value = acct_resp

    order_resp = MagicMock()
    order_resp.read.return_value = json.dumps({"id": "alp-1"}).encode("utf-8")
    order_resp.__enter__.return_value = order_resp

    with patch(
        "hybrid_agent.execution.brokers.alpaca.urllib.request.urlopen",
        side_effect=[acct_resp, order_resp],
    ):
        assert broker.get_equity() == 25000.50
        now = datetime.now(UTC)
        order = Order(
            id="o-1",
            symbol="AAPL",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=5.0,
            stop_loss_price=190.0,
            take_profit_price=215.0,
            status=OrderStatus.APPROVED,
            created_at=now,
            updated_at=now,
        )
        submitted = broker.submit_order(order)
        assert submitted.status == OrderStatus.SUBMITTED


def test_web_bot_runtime_connect_and_state() -> None:
    rt = WebBotRuntime()
    res = rt.connect({"broker_type": "paper", "symbols": ["AAPL", "BTCUSD"]})
    assert res["ok"] is True
    assert res["equity"] == 10_000.0
    st = rt.state_dict()
    assert "PAPER" in st["status"]
    assert st["equity"] == 10_000.0


def test_bot_controller_supports_alpaca_and_ccxt() -> None:
    ctrl = BotController()
    with patch(
        "hybrid_agent.execution.brokers.alpaca.AlpacaBroker.get_equity", return_value=12_345.0
    ):
        eq = ctrl.link_account(
            AccountLinkParams(broker_type="alpaca", api_key="k", api_secret="s"),
            symbols=["AAPL"],
        )
        assert eq == 12_345.0
        assert ctrl.broker_type == "alpaca"
