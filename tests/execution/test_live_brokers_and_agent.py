"""Unit tests for PaperBroker, MT5Broker, CCXTBroker, LiveTradingAgent, and CLI."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from hybrid_agent.config.settings import AppSettings
from hybrid_agent.core.constants import OrderSide, OrderStatus, OrderType
from hybrid_agent.core.models import Bar, InstrumentSpecification, Order, Timeframe
from hybrid_agent.execution.brokers import CCXTBroker, CCXTConfig, MT5Broker, MT5Config, PaperBroker
from hybrid_agent.execution.live_runner import LiveTradingAgent
from hybrid_agent.risk.policy import RiskEngine, SimpleFixedRateConverter
from hybrid_agent.strategy import HybridAIStrategy, TrendMomentumStrategy


def _spec(symbol: str = "XAUUSD") -> InstrumentSpecification:
    return InstrumentSpecification(
        symbol=symbol,
        tick_size=0.01,
        contract_size=1.0,
        min_volume=0.01,
        volume_step=0.01,
        price_precision=2,
        profit_currency="USD",
        quote_currency="USD",
        base_currency="XAU",
    )


def _make_bars(symbol: str = "XAUUSD", n: int = 81) -> list[Bar]:
    t0 = datetime.now(UTC) - timedelta(hours=n + 2)
    bars: list[Bar] = []
    price = 2000.0
    for i in range(n):
        if i < 55:
            drift = 1.0 if (i % 2 == 0) else -1.0
        else:
            drift = -2.0 if (i % 3 == 2) else 2.5
        o = price
        c = o + drift
        bars.append(
            Bar(
                symbol=symbol,
                start_time=t0 + timedelta(hours=i),
                end_time=t0 + timedelta(hours=i + 1),
                open=round(o, 2),
                high=round(max(o, c) + 2.0, 2),
                low=round(min(o, c) - 2.0, 2),
                close=round(c, 2),
                volume=1000.0,
            )
        )
        price = c
    return bars


def test_mt5_broker_blocks_live_account_and_submits_demo_order() -> None:
    mock_mt5 = MagicMock()
    mock_mt5.ACCOUNT_TRADE_MODE_DEMO = 0
    mock_mt5.POSITION_TYPE_BUY = 0
    mock_mt5.TRADE_ACTION_DEAL = 1
    mock_mt5.ORDER_TYPE_BUY = 0
    mock_mt5.ORDER_FILLING_IOC = 1
    mock_mt5.ORDER_TIME_GTC = 0
    mock_mt5.TRADE_RETCODE_DONE = 10009
    mock_mt5.initialize.return_value = True

    # 1. Live account (trade_mode=2) MUST be blocked when require_demo_account=True
    mock_mt5.account_info.return_value = SimpleNamespace(login=123, trade_mode=2, equity=10_000.0)
    broker = MT5Broker(MT5Config(require_demo_account=True), client=mock_mt5)
    with pytest.raises(RuntimeError, match="SAFETY BLOCK"):
        broker.connect()

    # 2. Demo account (trade_mode=0) succeeds and sends order with SL/TP
    mock_mt5.account_info.return_value = SimpleNamespace(login=999, trade_mode=0, equity=10_000.0)
    broker.connect()
    assert broker.get_equity() == 10_000.0

    mock_mt5.symbol_info_tick.return_value = SimpleNamespace(bid=2050.0, ask=2050.5)
    mock_mt5.order_send.return_value = SimpleNamespace(retcode=10009, comment="Done")

    now = datetime.now(UTC)
    order = Order(
        id="xm-1",
        symbol="XAUUSD",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=1.0,
        stop_loss_price=2040.0,
        take_profit_price=2070.0,
        status=OrderStatus.APPROVED,
        created_at=now,
        updated_at=now,
    )
    filled = broker.submit_order(order)
    assert filled.status == OrderStatus.FILLED
    sent_req = mock_mt5.order_send.call_args[0][0]
    assert sent_req["sl"] == 2040.0
    assert sent_req["tp"] == 2070.0
    broker.disconnect()


def test_ccxt_broker_submits_order() -> None:
    mock_ex = MagicMock()
    mock_ex.fetch_balance.return_value = {"total": {"USDT": 5000.0}}
    broker = CCXTBroker(CCXTConfig(quote_currency="USDT"), client=mock_ex)
    assert broker.get_equity() == 5000.0

    now = datetime.now(UTC)
    order = Order(
        id="c-1",
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=0.1,
        status=OrderStatus.APPROVED,
        created_at=now,
        updated_at=now,
    )
    submitted = broker.submit_order(order)
    assert submitted.status == OrderStatus.SUBMITTED
    mock_ex.create_order.assert_called_once()


def test_live_trading_agent_runs_cycle_with_paper_broker() -> None:
    spec = _spec("XAUUSD")
    bars = _make_bars("XAUUSD", 81)

    mock_provider = MagicMock()
    mock_provider.get_historical_bars.return_value = bars

    paper = PaperBroker(initial_cash=10_000.0, specs={"XAUUSD": spec}, data_provider=mock_provider)
    settings = AppSettings()
    risk_engine = RiskEngine(settings=settings, converter=SimpleFixedRateConverter({"USD": 1.0}))
    strategy = HybridAIStrategy(base_strategy=TrendMomentumStrategy(adx_min=15.0))

    agent = LiveTradingAgent(
        broker=paper,
        strategy=strategy,
        risk_engine=risk_engine,
        specs={"XAUUSD": spec},
        timeframe=Timeframe.H1,
    )
    orders = agent.run_once(["XAUUSD"])
    assert len(orders) == 1
    assert orders[0].symbol == "XAUUSD"
    assert orders[0].side == OrderSide.BUY

    # Running again on the exact same closed bar does not duplicate the order
    assert agent.run_once(["XAUUSD"]) == []
