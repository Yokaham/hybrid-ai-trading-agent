"""Revision 3.9 Section 19 Complete Verification Matrix tests."""

import dataclasses
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from unittest.mock import patch

import pytest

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
from hybrid_agent.execution.backtest.clock import SimulationClock
from hybrid_agent.execution.backtest.commission import (
    FixedPerOrderCommissionModel,
    PerShareCommissionModel,
    ZeroCommissionModel,
)
from hybrid_agent.execution.backtest.coordinator import (
    CoordinatorPolicyConfig,
    CoordinatorState,
    EngineCoordinator,
)
from hybrid_agent.execution.backtest.event_queue import (
    MAX_SEQUENCE_ID,
    EventQueue,
    PublicationBatchToken,
)
from hybrid_agent.execution.backtest.events import (
    EventPriority,
    MarketBarClosedEvent,
    MarketBarOpenedEvent,
    OrderApprovedEvent,
    OrderSubmittedEvent,
)
from hybrid_agent.execution.backtest.exceptions import (
    EngineHaltedError,
    ForgedPublicationTokenError,
    RetroactiveEventError,
    SequenceIdOverflowError,
)
from hybrid_agent.execution.backtest.execution_models import InvalidModelConfigurationError
from hybrid_agent.execution.backtest.fill_engine import FillEngine, SessionStatus
from hybrid_agent.execution.backtest.liquidity import (
    DefaultLiquidityModel,
    MissingBarVolumePolicy,
)
from hybrid_agent.execution.backtest.order_manager import OrderManager
from hybrid_agent.execution.backtest.portfolio import (
    AccountingClassification,
    InsufficientFundsError,
    Portfolio,
    TimestampedCurrencyConverter,
)
from hybrid_agent.execution.backtest.provenance import (
    OpeningMarketObservation,
    PriorBarVolumeEvidence,
)
from hybrid_agent.execution.backtest.risk_tracker import (
    PortfolioRiskTracker,
    RiskReservationError,
)
from hybrid_agent.execution.backtest.state import FillRecord, OrderSnapshot
from hybrid_agent.risk.policy import RiskEngine, SimpleFixedRateConverter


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


def _real_prov(ts: datetime) -> DataProvenance:
    return DataProvenance(
        source_name="exchange",
        source_type=DataSourceType.HISTORICAL,
        retrieved_at=ts,
        is_synthetic=False,
    )


class _DummySource:
    def __init__(self, events: Sequence[MarketBarClosedEvent | MarketBarOpenedEvent]) -> None:
        self._events = list(events)

    def __iter__(self) -> Iterator[MarketBarClosedEvent | MarketBarOpenedEvent]:
        return iter(self._events)

    def reset(self) -> None:
        return None


class _DummyFeatures:
    def on_bar_closed(self, bar: Bar, timestamp: datetime) -> Mapping[str, Any]:
        return {"close": float(bar.close)}

    def reset(self) -> None:
        return None


class _DummyStrategy:
    def __init__(self, orders_by_ts: dict[datetime, list[Order]] | None = None) -> None:
        self._orders = orders_by_ts or {}

    def on_features(
        self, symbol: str, features: Mapping[str, Any], timestamp: datetime
    ) -> Sequence[Order]:
        return self._orders.get(timestamp, [])

    def reset(self) -> None:
        return None


def _build_coordinator(
    *,
    events: Sequence[MarketBarClosedEvent | MarketBarOpenedEvent],
    strategy: Any = None,
    feature_pipeline: Any = None,
    market_source: Any = None,
    initial_cash: Decimal = Decimal(10000),
    acct_type: AccountingClassification = AccountingClassification.CASH_EQUITY,
) -> EngineCoordinator:
    clock = SimulationClock()
    queue = EventQueue(clock=clock)
    converter = TimestampedCurrencyConverter(pivot_currency="USD")
    portfolio = Portfolio(account_currency="USD", currency_converter=converter)
    comm = ZeroCommissionModel()
    liq = DefaultLiquidityModel(
        missing_bar_volume_policy=MissingBarVolumePolicy.UNLIMITED_WITH_DIAGNOSTIC
    )
    spec = _spec("AAPL")
    fill_engine = FillEngine(
        commission_model=comm, liquidity_model=liq, instrument_specs={"AAPL": spec}
    )
    order_manager = OrderManager()
    settings = AppSettings(
        account_currency="USD",
        max_risk_per_trade_pct=0.05,
        max_position_size_pct=1.0,
        max_daily_loss_pct=0.10,
        max_drawdown_limit_pct=0.20,
    )
    risk_engine = RiskEngine(settings=settings, converter=SimpleFixedRateConverter({"USD": 1.0}))
    risk_tracker = PortfolioRiskTracker(commission_model=comm)
    cfg = CoordinatorPolicyConfig(
        initial_cash=initial_cash,
        account_currency="USD",
        aggregate_portfolio_risk_limit_pct=0.05,
        opening_liquidity_overrun_policy="PRIOR_BAR_REAL_TRADED_PROXY",
        stop_loss_only_brackets_allowed=True,
        short_cfd_mandatory_protective_stop=True,
        daily_loss_reset_boundary="UTC_MIDNIGHT",
    )
    return EngineCoordinator(
        config=cfg,
        clock=clock,
        event_queue=queue,
        market_source=market_source if market_source is not None else _DummySource(events),
        instrument_specs={"AAPL": spec},
        accounting_map={"AAPL": acct_type},
        feature_pipeline=feature_pipeline if feature_pipeline is not None else _DummyFeatures(),
        strategy=strategy if strategy is not None else _DummyStrategy(),
        order_manager=order_manager,
        fill_engine=fill_engine,
        portfolio=portfolio,
        risk_engine=risk_engine,
        risk_tracker=risk_tracker,
    )


def test_delayed_availability_opening_execution() -> None:
    """Rev 3.9 D1: T_exec=09:30:00 < T_avail=09:30:02 is accepted."""
    t_sub = datetime(2026, 1, 2, 9, 29, 59, tzinfo=UTC)
    t_mkt = datetime(2026, 1, 2, 9, 30, 0, tzinfo=UTC)
    t_avail = datetime(2026, 1, 2, 9, 30, 2, tzinfo=UTC)
    obs = OpeningMarketObservation(
        symbol="AAPL",
        open_price=Decimal("100.00"),
        market_time=t_mkt,
        availability_time=t_avail,
        market_event_id="open-delayed",
        provenance=_real_prov(t_avail),
    )
    order = Order(
        id="ord-d1",
        symbol="AAPL",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=10.0,
        status=OrderStatus.APPROVED,
        created_at=t_sub,
        updated_at=t_sub,
    )
    coord = _build_coordinator(events=[MarketBarOpenedEvent(timestamp=t_avail, observation=obs)])
    coord.event_queue.enqueue(
        OrderApprovedEvent(timestamp=t_sub, order=order, reference_price=100.0),
        priority=EventPriority.ORDER_SUBMISSION_RESERVATION,
    )
    coord.initialize()
    res = coord.run()
    assert res.total_fills == 1
    snap = coord.order_manager.get_execution_state("ord-d1")
    assert snap.fills[0].timestamp == t_mkt
    assert snap.last_processing_time == t_avail


def test_same_timestamp_submission_opening_eligibility() -> None:
    """Rev 3.9 D2: Priority 4 submission at 09:30:00 is eligible for Priority 5 open at 09:30:00."""
    t_boundary = datetime(2026, 1, 2, 9, 30, 0, tzinfo=UTC)
    t_prev = datetime(2026, 1, 2, 9, 29, 0, tzinfo=UTC)
    bar_prev = Bar(
        symbol="AAPL",
        start_time=t_prev,
        end_time=t_boundary,
        open=99.0,
        high=101.0,
        low=98.5,
        close=100.0,
        volume=1000.0,
        volume_type=VolumeType.REAL_TRADED,
        timeframe=Timeframe.M1,
        provenance=_real_prov(t_boundary),
    )
    obs = OpeningMarketObservation(
        symbol="AAPL",
        open_price=Decimal("100.00"),
        market_time=t_boundary,
        availability_time=t_boundary,
        market_event_id="open-boundary",
        provenance=_real_prov(t_boundary),
    )
    order = Order(
        id="ord-d2",
        symbol="AAPL",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=5.0,
        created_at=t_boundary,
        updated_at=t_boundary,
    )
    strat = _DummyStrategy(orders_by_ts={t_boundary: [order]})
    coord = _build_coordinator(
        events=[
            MarketBarClosedEvent(timestamp=t_boundary, bar=bar_prev),
            MarketBarOpenedEvent(timestamp=t_boundary, observation=obs),
        ],
        strategy=strat,
    )
    coord.initialize()
    res = coord.run()
    assert res.total_fills == 1
    # Retroactive Priority 4 after Priority 5 at same timestamp is blocked
    q = EventQueue(clock=SimulationClock(t_boundary))
    q.enqueue(
        MarketBarOpenedEvent(timestamp=t_boundary, observation=obs),
        priority=EventPriority.MARKET_BAR_OPENED,
    )
    q.pop()
    with pytest.raises(RetroactiveEventError):
        q.enqueue(
            OrderApprovedEvent(timestamp=t_boundary, order=order, reference_price=100.0),
            priority=EventPriority.ORDER_SUBMISSION_RESERVATION,
        )


def test_execution_and_processing_watermark_separation() -> None:
    """Rev 3.9 D3: Delayed Fill 2 with T_exec < prev T_proc succeeds when T_proc advances."""
    t0 = datetime(2026, 1, 2, 9, 30, 0, tzinfo=UTC)
    t_exec1 = datetime(2026, 1, 2, 9, 30, 0, tzinfo=UTC)
    t_proc1 = datetime(2026, 1, 2, 9, 30, 5, tzinfo=UTC)
    t_exec2 = datetime(2026, 1, 2, 9, 30, 1, tzinfo=UTC)
    t_proc2 = datetime(2026, 1, 2, 9, 30, 6, tzinfo=UTC)

    om = OrderManager()
    spec = _spec("AAPL")
    order = Order(
        id="ord-d3",
        symbol="AAPL",
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        quantity=10.0,
        limit_price=100.0,
        status=OrderStatus.APPROVED,
        created_at=t0,
        updated_at=t0,
    )
    om.register_order(OrderSubmittedEvent(timestamp=t0, order=order, submission_time=t0), spec)
    f1 = FillRecord(
        fill_id="f1",
        order_id="ord-d3",
        symbol="AAPL",
        side=OrderSide.BUY,
        fill_price=Decimal(100),
        fill_quantity=Decimal(5),
        timestamp=t_exec1,
    )
    f2 = FillRecord(
        fill_id="f2",
        order_id="ord-d3",
        symbol="AAPL",
        side=OrderSide.BUY,
        fill_price=Decimal(100),
        fill_quantity=Decimal(5),
        timestamp=t_exec2,
    )
    om.record_fill(f1, processing_time=t_proc1)
    snap2 = om.record_fill(f2, processing_time=t_proc2)
    assert snap2.last_processing_time == t_proc2
    assert snap2.fills[0].timestamp == t_exec1
    assert snap2.fills[1].timestamp == t_exec2


def test_session_survives_expected_queue_scheduling() -> None:
    """Rev 3.9 D4: Staging session survives normal Priority 6 -> Priority 7 scheduling."""
    t0 = datetime(2026, 1, 2, 9, 30, 0, tzinfo=UTC)
    obs = OpeningMarketObservation(
        symbol="AAPL",
        open_price=Decimal(100),
        market_time=t0,
        availability_time=t0,
        market_event_id="open-d4",
        provenance=_real_prov(t0),
    )
    coord = _build_coordinator(events=[MarketBarOpenedEvent(timestamp=t0, observation=obs)])
    coord.initialize()
    coord.run()
    assert len(coord._staged_sessions) == 1
    sess = next(iter(coord._staged_sessions.values()))
    assert sess.status == SessionStatus.COMMITTED


def test_failed_priority7_pop_and_deterministic_replay() -> None:
    """Rev 3.9 D5: Priority 7 failure restores full pre-dispatch state & puts event back in heap."""
    t0 = datetime(2026, 1, 2, 9, 30, 0, tzinfo=UTC)
    obs = OpeningMarketObservation(
        symbol="AAPL",
        open_price=Decimal(100),
        market_time=t0,
        availability_time=t0,
        market_event_id="open-d5",
        provenance=_real_prov(t0),
    )
    order = Order(
        id="ord-d5",
        symbol="AAPL",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=10.0,
        status=OrderStatus.APPROVED,
        created_at=t0,
        updated_at=t0,
    )
    coord = _build_coordinator(
        events=[MarketBarOpenedEvent(timestamp=t0, observation=obs)],
        initial_cash=Decimal(10000),
    )
    coord.initialize()
    coord.event_queue.enqueue(
        OrderApprovedEvent(timestamp=t0, order=order, reference_price=100.0),
        priority=EventPriority.ORDER_SUBMISSION_RESERVATION,
    )
    # Run up to Priority 6 (before Priority 7)
    while coord.event_queue.peek() is not None and (
        coord.event_queue.peek().priority != EventPriority.LEDGER_RECONCILIATION  # type: ignore[union-attr]
    ):
        coord.process_event()

    token_epoch_before = coord.event_queue.token_epoch
    heap_len_before = len(coord.event_queue)
    with (
        patch.object(
            coord.portfolio,
            "apply_fill",
            side_effect=InsufficientFundsError("Injected Stage 5 failure"),
        ),
        pytest.raises(InsufficientFundsError, match="Injected Stage 5 failure"),
    ):
        coord.process_event()

    assert coord.state == CoordinatorState.READY
    assert coord.event_queue.token_epoch == token_epoch_before + 1
    assert len(coord.event_queue) == heap_len_before
    assert coord.portfolio.cashbook.get_balance("USD") == Decimal(10000)
    assert len(coord.fill_engine._processed_events) == 0
    # Deterministic replay succeeds cleanly once failure clears
    res = coord.run()
    assert res.total_fills == 1


def test_opening_observation_prior_volume_provenance() -> None:
    """Rev 3.9 D6: PriorBarVolumeEvidence rejects synthetic or non-REAL_TRADED volume."""
    t0 = datetime(2026, 1, 2, 9, 29, 0, tzinfo=UTC)
    t1 = datetime(2026, 1, 2, 9, 30, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="REAL_TRADED"):
        PriorBarVolumeEvidence(
            symbol="AAPL",
            timeframe=Timeframe.M1,
            bar_start_time=t0,
            bar_end_time=t1,
            volume=Decimal(100),
            volume_type=VolumeType.TICK_COUNT,
            is_synthetic=False,
            provenance=_real_prov(t1),
        )
    with pytest.raises(ValueError, match="synthetic"):
        PriorBarVolumeEvidence(
            symbol="AAPL",
            timeframe=Timeframe.M1,
            bar_start_time=t0,
            bar_end_time=t1,
            volume=Decimal(100),
            volume_type=VolumeType.REAL_TRADED,
            is_synthetic=True,
            provenance=_real_prov(t1),
        )


def test_coordinator_rejects_invalid_collaborator_protocols() -> None:
    """Rev 3.9 D7: Missing protocol methods fail closed at EngineCoordinator construction."""

    class _BadStrategy:
        pass

    with pytest.raises(InvalidModelConfigurationError, match="StrategyProtocol"):
        _build_coordinator(events=[], strategy=_BadStrategy())


def test_forged_token_rejected_by_identity() -> None:
    """Rev 3.9 D8: Copied PublicationBatchToken with identical fields fails object identity check."""
    t0 = datetime(2026, 1, 2, 9, 30, 0, tzinfo=UTC)
    q = EventQueue(clock=SimulationClock(t0))
    order = Order(
        id="ord-tok",
        symbol="AAPL",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=1.0,
        created_at=t0,
        updated_at=t0,
    )
    tok = q.prepare_publication_batch(
        [(OrderApprovedEvent(timestamp=t0, order=order, reference_price=100.0), 4)]
    )
    assert isinstance(tok, PublicationBatchToken)
    forged = dataclasses.replace(tok)
    with pytest.raises(ForgedPublicationTokenError):
        q.commit_publication(forged)


def test_sequence_maximum_boundary() -> None:
    """Rev 3.9 Sec 6.4: Sequence boundary MAX_SEQUENCE_ID allows 1 more, then overflows."""
    t0 = datetime(2026, 1, 2, 9, 30, 0, tzinfo=UTC)
    q = EventQueue(clock=SimulationClock(t0))
    q._sequence_counter = MAX_SEQUENCE_ID
    order = Order(
        id="ord-seq",
        symbol="AAPL",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=1.0,
        created_at=t0,
        updated_at=t0,
    )
    ev = OrderApprovedEvent(timestamp=t0, order=order, reference_price=100.0)
    tok = q.prepare_publication_batch([(ev, 4)])
    assert isinstance(tok, PublicationBatchToken)
    assert tok.last_sequence_id == MAX_SEQUENCE_ID
    q.commit_publication(tok)
    with pytest.raises(SequenceIdOverflowError):
        q.prepare_publication_batch([(ev, 4)])


def test_market_buy_cap_overrun_fail_closed() -> None:
    """Rev 3.9 D9: Market BUY overrun beyond max_execution_price_cap fails closed."""
    t0 = datetime(2026, 1, 2, 9, 30, 0, tzinfo=UTC)
    portfolio = Portfolio(
        account_currency="USD", currency_converter=TimestampedCurrencyConverter("USD")
    )
    portfolio.initialize_cash("USD", Decimal(10000), t0, "init")
    spec = _spec("AAPL")
    tracker = PortfolioRiskTracker(commission_model=ZeroCommissionModel())
    order = Order(
        id="ord-cap",
        symbol="AAPL",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=10.0,
        created_at=t0,
        updated_at=t0,
    )
    tracker.reserve_order(
        order=order,
        spec=spec,
        accounting_classification=AccountingClassification.CASH_EQUITY,
        portfolio=portfolio,
        as_of=t0,
        reference_price=Decimal(100),
        max_slippage_allowance_pct=Decimal("0.01"),
    )
    overrun_fill = FillRecord(
        fill_id="f-overrun",
        order_id="ord-cap",
        symbol="AAPL",
        side=OrderSide.BUY,
        fill_price=Decimal("105.00"),
        fill_quantity=Decimal(10),
        timestamp=t0,
    )
    with pytest.raises(RiskReservationError, match="overrun"):
        tracker.consume_fill(overrun_fill, spec)


def test_multi_fill_same_order_commission() -> None:
    """Rev 3.9 Sec 7: Multi-fill commission previews advance generation ordinals and rollback."""
    t0 = datetime(2026, 1, 2, 9, 30, 0, tzinfo=UTC)
    spec = _spec("AAPL")
    model = FixedPerOrderCommissionModel(fixed_fee="5.00", currency="USD")
    snap_order = OrderSnapshot(
        id="ord-mf",
        symbol="AAPL",
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        quantity=30.0,
        limit_price=100.0,
        stop_loss_price=None,
        take_profit_price=None,
        status=OrderStatus.SUBMITTED,
        created_at=t0,
        updated_at=t0,
    )
    model.begin_transaction("s1")
    staged: dict[str, Any] = {}
    p0 = model.preview_commission(
        "s1", snap_order, Decimal(100), Decimal(10), spec, "f0", 0, None, staged
    )
    p1 = model.preview_commission(
        "s1", snap_order, Decimal(100), Decimal(10), spec, "f1", 1, "f0", staged
    )
    p2 = model.preview_commission(
        "s1", snap_order, Decimal(100), Decimal(10), spec, "f2", 2, "f1", staged
    )
    assert p0.incremental_fee == Decimal("5.00")
    assert p1.incremental_fee == Decimal(0)
    assert p2.incremental_fee == Decimal(0)
    rb_snap = model.snapshot_state()
    model.commit_preview(p0, snap_order, spec)
    model.commit_preview(p1, snap_order, spec)
    model.commit_preview(p2, snap_order, spec)
    assert model.state_generation == 3
    model.restore_state(rb_snap)
    assert model.state_generation == 0
    # Also verify PerShareCommissionModel implements TransactionalCommissionModel
    ps = PerShareCommissionModel(per_share_rate="0.01", currency="USD")
    assert ps.state_generation == 0


def test_snapshot_deep_immutability() -> None:
    """Rev 3.9 D8: PortfolioRollbackSnapshot nested objects are deeply immutable."""
    t0 = datetime(2026, 1, 2, 9, 30, 0, tzinfo=UTC)
    portfolio = Portfolio("USD", TimestampedCurrencyConverter("USD"))
    portfolio.initialize_cash("USD", Decimal(10000), t0, "init")
    portfolio.register_instrument("AAPL", AccountingClassification.CASH_EQUITY, "USD", "USD", 1.0)
    snap = portfolio.snapshot_state()
    with pytest.raises(TypeError):
        snap.cashbook_balances["USD"] = Decimal(0)  # type: ignore[index]
    with pytest.raises(TypeError):
        snap.instrument_identities["MSFT"] = snap.instrument_identities["AAPL"]  # type: ignore[index]


def test_rollback_failure_permanent_halt() -> None:
    """Rev 3.9 Sec 18: Rollback failure transitions coordinator to HALTED permanently."""
    t0 = datetime(2026, 1, 2, 9, 30, 0, tzinfo=UTC)
    obs = OpeningMarketObservation(
        symbol="AAPL",
        open_price=Decimal(100),
        market_time=t0,
        availability_time=t0,
        market_event_id="open-halt",
        provenance=_real_prov(t0),
    )
    coord = _build_coordinator(events=[MarketBarOpenedEvent(timestamp=t0, observation=obs)])
    coord.initialize()
    with (
        patch.object(coord, "_execute_priority_7_transaction", side_effect=RuntimeError("boom")),
        patch.object(coord, "_restore_pre_dispatch_snapshot", side_effect=RuntimeError("rb-boom")),
    ):
        # Advance to Priority 7
        coord.process_event()
        coord.process_event()
        with pytest.raises(RuntimeError, match="boom"):
            coord.process_event()
    # Wait: if _execute_priority_7_transaction is mocked, rollback happens inside it;
    # test rollback failure directly via _restore_pre_dispatch_snapshot during Priority 7 stage failure:
    coord2 = _build_coordinator(events=[MarketBarOpenedEvent(timestamp=t0, observation=obs)])
    coord2.initialize()
    with (
        patch.object(
            coord2.fill_engine, "commit_staged_session", side_effect=RuntimeError("stage3")
        ),
        patch.object(
            coord2, "_restore_pre_dispatch_snapshot", side_effect=RuntimeError("restore-fail")
        ),
    ):
        coord2.process_event()
        coord2.process_event()
        with pytest.raises(EngineHaltedError, match="Rollback failed"):
            coord2.process_event()
    assert coord2.state == CoordinatorState.HALTED
    with pytest.raises(EngineHaltedError):
        coord2.run()
