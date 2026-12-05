"""End-to-end integration tests for Milestone C paper trading."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

from hybrid_agent.config.settings import AppSettings
from hybrid_agent.core.constants import OrderSide, OrderStatus, OrderType
from hybrid_agent.core.models import (
    Bar,
    DataProvenance,
    DataSourceType,
    InstrumentSpecification,
    Order,
    Timeframe,
    VolumeType,
)
from hybrid_agent.execution.backtest.portfolio import AccountingClassification
from hybrid_agent.execution.backtest.risk_tracker import RiskReservationError
from hybrid_agent.execution.brokers.paper import PaperBroker
from hybrid_agent.execution.live_runner import LiveTradingAgent
from hybrid_agent.risk.policy import RiskEngine, SimpleFixedRateConverter
from hybrid_agent.strategy.base import (
    BaseStrategy,
    SignalDirection,
    StrategyContext,
    StrategySignal,
)


def _spec(symbol: str = "AAPL") -> InstrumentSpecification:
    return InstrumentSpecification(
        symbol=symbol,
        tick_size=0.01,
        contract_size=1.0,
        min_volume=1.0,
        volume_step=1.0,
        price_precision=2,
        profit_currency="USD",
        quote_currency="USD",
        base_currency=symbol,
    )


def _make_bars(count: int, *, base_price: float = 100.0, volume: float = 1000.0) -> list[Bar]:
    t0 = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - timedelta(hours=count + 2)
    prov = DataProvenance(
        source_name="paper_e2e",
        source_type=DataSourceType.HISTORICAL,
        retrieved_at=t0,
        is_synthetic=False,
    )
    bars: list[Bar] = []
    for i in range(count):
        s = t0 + timedelta(hours=i)
        e = s + timedelta(hours=1)
        px = base_price + i * 0.5
        bars.append(
            Bar(
                symbol="AAPL",
                start_time=s,
                end_time=e,
                open=px,
                high=px + 1.0,
                low=px - 0.5,
                close=px + 0.5,
                volume=volume,
                volume_type=VolumeType.REAL_TRADED,
                timeframe=Timeframe.H1,
                provenance=prov,
            )
        )
    return bars


class _OneShotBuyStrategy(BaseStrategy):
    def __init__(self, qty: float = 10.0, *, sl: float | None = 90.0) -> None:
        self.qty = qty
        self.sl = sl
        self.fired = False

    @property
    def name(self) -> str:
        return "one_shot_buy"

    def reset(self) -> None:
        self.fired = False

    def evaluate(self, ctx: StrategyContext) -> StrategySignal:
        if self.fired:
            return StrategySignal(
                symbol=ctx.symbol,
                timestamp=ctx.bar.end_time,
                direction=SignalDirection.FLAT,
                confidence=0.0,
            )
        return StrategySignal(
            symbol=ctx.symbol,
            timestamp=ctx.bar.end_time,
            direction=SignalDirection.LONG,
            confidence=0.9,
            stop_loss_price=self.sl,
        )

    def on_bar(self, ctx: StrategyContext, spec: InstrumentSpecification) -> Order | None:
        if self.fired:
            return None
        self.fired = True
        return Order(
            id=f"e2e-{int(ctx.bar.end_time.timestamp())}",
            symbol=ctx.symbol,
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=self.qty,
            stop_loss_price=self.sl,
            created_at=ctx.bar.end_time,
            updated_at=ctx.bar.end_time,
        )


class _ScriptedDataProvider:
    def __init__(self, bars: list[Bar]) -> None:
        self.bars = bars

    def get_historical_bars(
        self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime
    ) -> list[Bar]:
        return list(self.bars)


def _risk_engine(*, max_risk_pct: float = 0.05) -> RiskEngine:
    settings = AppSettings(
        account_currency="USD",
        max_risk_per_trade_pct=max_risk_pct,
        max_position_size_pct=1.0,
        max_daily_loss_pct=0.10,
        max_drawdown_limit_pct=0.20,
    )
    return RiskEngine(settings=settings, converter=SimpleFixedRateConverter({"USD": 1.0}))


def test_e2e_paper_trading_next_bar_fill_costs_equity_and_duplicate_guard(tmp_path: Path) -> None:
    """Covers scenarios 1, 2, 3, 4, 5, 9, and 10."""
    bars = _make_bars(62, base_price=100.0)
    provider = _ScriptedDataProvider(bars[:60])
    spec = _spec("AAPL")
    broker = PaperBroker(
        initial_cash=10_000.0,
        accounting_classification=AccountingClassification.CASH_EQUITY,
        specs={"AAPL": spec},
        data_provider=provider,
        commission_rate=0.001,
        spread_bps=10.0,
        fixed_slippage=0.05,
    )
    state_file = tmp_path / "agent_state.json"
    audit_file = tmp_path / "audit.jsonl"
    agent = LiveTradingAgent(
        broker=broker,
        strategy=_OneShotBuyStrategy(qty=10.0, sl=90.0),
        risk_engine=_risk_engine(),
        specs={"AAPL": spec},
        timeframe=Timeframe.H1,
        state_path=state_file,
        audit_log_path=audit_file,
    )

    # Bar 60: order submitted; MUST NOT fill on same bar (zero lookahead)
    orders1 = agent.run_once(["AAPL"])
    assert len(orders1) == 1
    assert broker.get_positions() == []
    assert broker.get_cash_balance("USD") == 10_000.0

    # Duplicate bar 60: no-op
    orders_dup = agent.run_once(["AAPL"])
    assert orders_dup == []
    assert broker.get_positions() == []

    # Bar 61 arrives -> eligible fill executes on bar 61 with commission + spread + slippage
    provider.bars = bars[:61]
    agent.run_once(["AAPL"])
    positions = broker.get_positions()
    assert len(positions) == 1
    assert positions[0].quantity == 10.0
    assert positions[0].average_entry_price > bars[60].open  # spread + slippage applied
    assert broker.get_cash_balance("USD") < 10_000.0
    assert broker.get_equity() != 10_000.0  # mark-to-market + friction updated equity
    assert any(e.entry_type.value == "COMMISSION" for e in broker.portfolio.ledger.get_entries())
    assert audit_file.exists()

    # Scenario 10: restart agent from persisted state -> watermark & peak equity restored
    restarted = LiveTradingAgent(
        broker=broker,
        strategy=_OneShotBuyStrategy(qty=10.0, sl=90.0),
        risk_engine=_risk_engine(),
        specs={"AAPL": spec},
        timeframe=Timeframe.H1,
        state_path=state_file,
        audit_log_path=audit_file,
    )
    assert restarted._last_processed_bar_end["AAPL"] == bars[60].end_time
    assert restarted.run_once(["AAPL"]) == []  # does not re-process bar 61


def test_e2e_risk_rejection_insufficient_capital_and_partial_fills() -> None:
    """Covers scenarios 6, 7, and 8."""
    bars = _make_bars(62, base_price=100.0, volume=40.0)
    spec = _spec("AAPL")

    # Scenario 6: RiskEngine rejects oversized risk
    provider_rej = _ScriptedDataProvider(bars[:60])
    broker_rej = PaperBroker(
        initial_cash=10_000.0,
        accounting_classification=AccountingClassification.CASH_EQUITY,
        specs={"AAPL": spec},
        data_provider=provider_rej,
    )
    agent_rej = LiveTradingAgent(
        broker=broker_rej,
        strategy=_OneShotBuyStrategy(qty=100.0, sl=50.0),  # $5,000 risk > 1%
        risk_engine=_risk_engine(max_risk_pct=0.01),
        specs={"AAPL": spec},
        timeframe=Timeframe.H1,
    )
    assert agent_rej.run_once(["AAPL"]) == []

    # Scenario 7: Insufficient capital in PaperBroker reservation
    broker_low = PaperBroker(
        initial_cash=500.0,
        accounting_classification=AccountingClassification.CASH_EQUITY,
        specs={"AAPL": spec},
    )
    t0 = bars[60].end_time
    big_order = Order(
        id="too-big",
        symbol="AAPL",
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        quantity=10.0,
        limit_price=100.0,
        status=OrderStatus.APPROVED,
        created_at=t0,
        updated_at=t0,
    )
    try:
        broker_low.submit_order(big_order)
        raise AssertionError("Expected RiskReservationError")
    except RiskReservationError:
        pass

    # Scenario 8: Partial fill via liquidity cap (10% of 40.0 volume = max 4 shares per bar)
    provider_part = _ScriptedDataProvider(bars[:60])
    broker_part = PaperBroker(
        initial_cash=10_000.0,
        accounting_classification=AccountingClassification.CASH_EQUITY,
        specs={"AAPL": spec},
        data_provider=provider_part,
        max_volume_participation=0.10,
    )
    agent_part = LiveTradingAgent(
        broker=broker_part,
        strategy=_OneShotBuyStrategy(qty=10.0, sl=120.0),  # within risk budget
        risk_engine=_risk_engine(max_risk_pct=0.05),
        specs={"AAPL": spec},
        timeframe=Timeframe.H1,
    )
    submitted = agent_part.run_once(["AAPL"])
    assert len(submitted) == 1
    provider_part.bars = bars[:61]
    agent_part.run_once(["AAPL"])
    pos = broker_part.get_positions()
    assert len(pos) == 1
    assert pos[0].quantity == 4.0  # capped at 10% of 40 bar volume
