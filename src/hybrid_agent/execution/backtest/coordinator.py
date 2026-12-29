"""Deterministic event-driven EngineCoordinator (Milestone 3B.5 Rev 3.9)."""

import logging
import uuid
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
from enum import Enum
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from hybrid_agent.core.constants import OrderStatus
from hybrid_agent.core.models import Bar, InstrumentSpecification, Order
from hybrid_agent.execution.backtest.clock import (
    SimulationClock,
    SimulationClockRollbackSnapshot,
)
from hybrid_agent.execution.backtest.commission import (
    CommissionRollbackSnapshot,
    TransactionalCommissionModel,
)
from hybrid_agent.execution.backtest.event_queue import (
    EmptyPublicationBatchToken,
    EventQueue,
    EventQueueRollbackSnapshot,
    PublicationBatchToken,
)
from hybrid_agent.execution.backtest.events import (
    EventPriority,
    MarketBarClosedEvent,
    MarketBarOpenedEvent,
    OrderApprovedEvent,
    OrderCancelRequestEvent,
    OrderMatchingTriggerEvent,
    OrderProposalEvent,
    OrderRejectedEvent,
    OrderSubmittedEvent,
    PortfolioMarkTriggerEvent,
    StagedMatchingCompletedEvent,
    StrategyEvaluationEvent,
)
from hybrid_agent.execution.backtest.exceptions import (
    EngineHaltedError,
    InvalidEventPriorityError,
    UnsupportedEventTypeError,
)
from hybrid_agent.execution.backtest.execution_models import InvalidModelConfigurationError
from hybrid_agent.execution.backtest.fill_engine import (
    FillEngine,
    FillEngineRollbackSnapshot,
    MatchingStagingSession,
    SessionStatus,
)
from hybrid_agent.execution.backtest.liquidity import (
    DefaultLiquidityModel,
    LiquidityRollbackSnapshot,
)
from hybrid_agent.execution.backtest.order_manager import (
    OrderManager,
    OrderManagerRollbackSnapshot,
)
from hybrid_agent.execution.backtest.portfolio import (
    AccountingClassification,
    Portfolio,
    PortfolioRollbackSnapshot,
)
from hybrid_agent.execution.backtest.provenance import OpeningMarketObservation
from hybrid_agent.execution.backtest.risk_tracker import (
    PortfolioRiskTracker,
    RiskReservationError,
    RiskTrackerRollbackSnapshot,
)
from hybrid_agent.risk.policy import RiskEngine


@runtime_checkable
class MarketDataEventSource(Protocol):
    """Protocol for deterministic market-data event sources feeding EngineCoordinator."""

    def __iter__(self) -> Iterator[MarketBarClosedEvent | MarketBarOpenedEvent]: ...

    def reset(self) -> None: ...


@runtime_checkable
class FeaturePipelineProtocol(Protocol):
    """Protocol for causal bar-by-bar feature pipelines."""

    def on_bar_closed(self, bar: Bar, timestamp: datetime) -> Mapping[str, Any]: ...

    def reset(self) -> None: ...


@runtime_checkable
class StrategyProtocol(Protocol):
    """Protocol for strategies evaluated by EngineCoordinator."""

    def on_features(
        self, symbol: str, features: Mapping[str, Any], timestamp: datetime
    ) -> Sequence[Order]: ...

    def reset(self) -> None: ...


class CoordinatorState(str, Enum):
    """Lifecycle states of EngineCoordinator (Rev 3.9 Section 18)."""

    INITIALIZING = "INITIALIZING"
    READY = "READY"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    HALTED = "HALTED"


@dataclass(frozen=True)
class CoordinatorPolicyConfig:
    """Explicitly validated policy configuration (Rev 3.9 Section 20)."""

    initial_cash: Decimal
    account_currency: str
    aggregate_portfolio_risk_limit_pct: float | None
    opening_liquidity_overrun_policy: str | None
    stop_loss_only_brackets_allowed: bool | None
    short_cfd_mandatory_protective_stop: bool | None
    daily_loss_reset_boundary: str | None
    max_slippage_allowance_pct: Decimal = Decimal("0.02")

    def validate_required_policies(self) -> None:
        if self.opening_liquidity_overrun_policy is None:
            raise InvalidModelConfigurationError("opening_liquidity_overrun_policy cannot be None")
        if self.stop_loss_only_brackets_allowed is None:
            raise InvalidModelConfigurationError("stop_loss_only_brackets_allowed cannot be None")
        if self.short_cfd_mandatory_protective_stop is None:
            raise InvalidModelConfigurationError(
                "short_cfd_mandatory_protective_stop cannot be None"
            )
        if self.daily_loss_reset_boundary is None:
            raise InvalidModelConfigurationError("daily_loss_reset_boundary cannot be None")
        if self.initial_cash <= Decimal(0):
            raise InvalidModelConfigurationError("initial_cash must be positive")


@dataclass(frozen=True)
class CoordinatorPreDispatchSnapshot:
    """Complete cross-component pre-dispatch snapshot for Priority 7 rollback."""

    queue_snapshot: EventQueueRollbackSnapshot
    clock_snapshot: SimulationClockRollbackSnapshot
    order_manager_snapshot: OrderManagerRollbackSnapshot
    portfolio_snapshot: PortfolioRollbackSnapshot
    risk_tracker_snapshot: RiskTrackerRollbackSnapshot
    fill_engine_snapshot: FillEngineRollbackSnapshot
    commission_snapshot: CommissionRollbackSnapshot | None
    liquidity_snapshot: LiquidityRollbackSnapshot | None
    staged_sessions: MappingProxyType[str, MatchingStagingSession]
    opening_observations: MappingProxyType[str, OpeningMarketObservation]
    latest_prices: MappingProxyType[str, float]
    peak_equity: float
    total_fills: int


@dataclass(frozen=True)
class BacktestResult:
    """Outcome summary returned by EngineCoordinator.run()."""

    run_id: str
    final_equity: float
    total_fills: int
    total_events_processed: int
    equity_curve: tuple[tuple[datetime, float], ...]
    realized_trade_pnls: tuple[float, ...]
    max_drawdown_pct: float


class EngineCoordinator:
    """Authoritative Priority 1-8 event coordinator with atomic Priority 7 transactions."""

    def __init__(
        self,
        *,
        config: CoordinatorPolicyConfig,
        clock: SimulationClock,
        event_queue: EventQueue,
        market_source: MarketDataEventSource,
        instrument_specs: Mapping[str, InstrumentSpecification],
        accounting_map: Mapping[str, AccountingClassification],
        feature_pipeline: FeaturePipelineProtocol,
        strategy: StrategyProtocol,
        order_manager: OrderManager,
        fill_engine: FillEngine,
        portfolio: Portfolio,
        risk_engine: RiskEngine,
        risk_tracker: PortfolioRiskTracker,
        stage_intrabar_bars: bool = False,
    ) -> None:
        if not isinstance(market_source, MarketDataEventSource):
            raise InvalidModelConfigurationError(
                "market_source must implement MarketDataEventSource"
            )
        if not isinstance(feature_pipeline, FeaturePipelineProtocol):
            raise InvalidModelConfigurationError(
                "feature_pipeline must implement FeaturePipelineProtocol"
            )
        if not isinstance(strategy, StrategyProtocol):
            raise InvalidModelConfigurationError("strategy must implement StrategyProtocol")

        self.config = config
        self.clock = clock
        self.event_queue = event_queue
        self.market_source = market_source
        self.instrument_specs = {k.upper(): v for k, v in instrument_specs.items()}
        self.accounting_map = {k.upper(): v for k, v in accounting_map.items()}
        self.feature_pipeline = feature_pipeline
        self.strategy = strategy
        self.order_manager = order_manager
        self.fill_engine = fill_engine
        self.portfolio = portfolio
        self.risk_engine = risk_engine
        self.risk_tracker = risk_tracker
        self._stage_intrabar_bars = stage_intrabar_bars

        self._state = CoordinatorState.INITIALIZING
        self._run_id = uuid.uuid4().hex
        self._staged_sessions: dict[str, MatchingStagingSession] = {}
        self._awaiting_reconciliation = False
        self._deferred_matching: deque[OrderMatchingTriggerEvent] = deque()
        self._opening_observations: dict[str, OpeningMarketObservation] = {}
        self._latest_bars: dict[str, Bar] = {}
        self._latest_prices: dict[str, float] = {}
        self._peak_equity: float = float(config.initial_cash)
        self._max_drawdown_pct: float = 0.0
        self._total_fills: int = 0
        self._events_processed: int = 0
        self._equity_curve: list[tuple[datetime, float]] = []
        self._trade_pnls: list[float] = []
        self._last_realized_by_curr: dict[str, Decimal] = {}

    @property
    def state(self) -> CoordinatorState:
        return self._state

    @property
    def run_id(self) -> str:
        return self._run_id

    def initialize(self) -> None:
        """Validate policies and collaborators, seed queue, and transition to READY."""
        if self._state == CoordinatorState.HALTED:
            raise EngineHaltedError("Cannot initialize a HALTED EngineCoordinator")
        try:
            self.config.validate_required_policies()
            if not isinstance(self.fill_engine._commission_model, TransactionalCommissionModel):
                raise InvalidModelConfigurationError(
                    "CommissionModel must implement TransactionalCommissionModel"
                )
            for sym, spec in self.instrument_specs.items():
                if sym not in self.accounting_map:
                    raise InvalidModelConfigurationError(
                        f"Missing AccountingClassification for instrument '{sym}'"
                    )
                self.order_manager.register_instrument(spec)
                self.portfolio.register_instrument(
                    symbol=sym,
                    accounting_classification=self.accounting_map[sym],
                    quote_currency=spec.quote_currency,
                    profit_currency=spec.profit_currency,
                    contract_size=spec.contract_size,
                )

            events = list(self.market_source)
            if events:
                peeked = self.event_queue.peek()
                first_ts = (
                    min(events[0].timestamp, peeked.timestamp)
                    if peeked is not None
                    else events[0].timestamp
                )
                if not self.clock.is_initialized:
                    self.clock.initialize(first_ts)
                if self.portfolio.cashbook.get_balance(self.config.account_currency) == Decimal(0):
                    self.portfolio.initialize_cash(
                        currency=self.config.account_currency,
                        amount=self.config.initial_cash,
                        timestamp=first_ts,
                        reference_id=f"init-{self._run_id[:8]}",
                    )
                self.risk_tracker.initialize_session(self.config.initial_cash, first_ts)
                for ev in events:
                    prio = (
                        EventPriority.MARKET_BAR_CLOSED
                        if isinstance(ev, MarketBarClosedEvent)
                        else EventPriority.MARKET_BAR_OPENED
                    )
                    self.event_queue.enqueue(ev, priority=prio)

            self._state = CoordinatorState.READY
        except Exception:
            self._state = CoordinatorState.HALTED
            raise

    def run(self) -> BacktestResult:
        """Execute all queued events deterministically until completion."""
        if self._state == CoordinatorState.HALTED:
            raise EngineHaltedError("EngineCoordinator is HALTED")
        if self._state != CoordinatorState.READY:
            raise EngineHaltedError(f"EngineCoordinator must be READY to run, got {self._state}")

        self._state = CoordinatorState.RUNNING
        while not self.event_queue.is_empty():
            self.process_event()

        self._state = CoordinatorState.COMPLETED
        final_eq = (
            self._equity_curve[-1][1] if self._equity_curve else float(self.config.initial_cash)
        )
        return BacktestResult(
            run_id=self._run_id,
            final_equity=final_eq,
            total_fills=self._total_fills,
            total_events_processed=self._events_processed,
            equity_curve=tuple(self._equity_curve),
            realized_trade_pnls=tuple(self._trade_pnls),
            max_drawdown_pct=self._max_drawdown_pct,
        )

    def _capture_pre_dispatch_snapshot(self) -> CoordinatorPreDispatchSnapshot:
        comm_model = self.fill_engine._commission_model
        liq_model = self.fill_engine._liquidity_model
        return CoordinatorPreDispatchSnapshot(
            queue_snapshot=self.event_queue.snapshot_state(),
            clock_snapshot=self.clock.snapshot_state(),
            order_manager_snapshot=self.order_manager.snapshot_state(),
            portfolio_snapshot=self.portfolio.snapshot_state(),
            risk_tracker_snapshot=self.risk_tracker.snapshot_state(),
            fill_engine_snapshot=self.fill_engine.snapshot_state(),
            commission_snapshot=(
                comm_model.snapshot_state()
                if isinstance(comm_model, TransactionalCommissionModel)
                else None
            ),
            liquidity_snapshot=(
                liq_model.snapshot_state() if isinstance(liq_model, DefaultLiquidityModel) else None
            ),
            staged_sessions=MappingProxyType(dict(self._staged_sessions)),
            opening_observations=MappingProxyType(dict(self._opening_observations)),
            latest_prices=MappingProxyType(dict(self._latest_prices)),
            peak_equity=self._peak_equity,
            total_fills=self._total_fills,
        )

    def _restore_pre_dispatch_snapshot(self, snap: CoordinatorPreDispatchSnapshot) -> None:
        self.risk_tracker.restore_state(snap.risk_tracker_snapshot)
        self.portfolio.restore_state(snap.portfolio_snapshot)
        self.order_manager.restore_state(snap.order_manager_snapshot)
        self.fill_engine.restore_state(snap.fill_engine_snapshot)
        if snap.liquidity_snapshot is not None and isinstance(
            self.fill_engine._liquidity_model, DefaultLiquidityModel
        ):
            self.fill_engine._liquidity_model.restore_state(snap.liquidity_snapshot)
        if snap.commission_snapshot is not None and isinstance(
            self.fill_engine._commission_model, TransactionalCommissionModel
        ):
            self.fill_engine._commission_model.restore_state(snap.commission_snapshot)
        self._staged_sessions = dict(snap.staged_sessions)
        self._opening_observations = dict(snap.opening_observations)
        self._latest_prices = dict(snap.latest_prices)
        self._peak_equity = snap.peak_equity
        self._total_fills = snap.total_fills
        self.event_queue.restore_state(snap.queue_snapshot)
        self.clock.restore_state(snap.clock_snapshot)

    def process_event(self) -> None:
        """Pop and dispatch the next highest-priority event."""
        if self._state == CoordinatorState.HALTED:
            raise EngineHaltedError("EngineCoordinator is HALTED")

        next_item = self.event_queue.peek()
        if next_item is None:
            return

        pre_snap: CoordinatorPreDispatchSnapshot | None = None
        if next_item.priority == EventPriority.LEDGER_RECONCILIATION:
            pre_snap = self._capture_pre_dispatch_snapshot()

        item = self.event_queue.pop()
        self._events_processed += 1
        t_proc = self.clock.now()
        prio = item.priority
        ev = item.event

        if prio < 1 or prio > 8:
            raise InvalidEventPriorityError(f"Unknown event priority: {prio}")

        if prio == EventPriority.MARKET_BAR_CLOSED:
            if not isinstance(ev, MarketBarClosedEvent):
                raise UnsupportedEventTypeError(f"Expected MarketBarClosedEvent, got {type(ev)}")
            sym = ev.bar.symbol.upper()
            self._latest_bars[sym] = ev.bar
            self._latest_prices[sym] = float(ev.bar.close)
            if self._stage_intrabar_bars:
                self.event_queue.enqueue(
                    OrderMatchingTriggerEvent(
                        timestamp=t_proc,
                        symbol=sym,
                        market_event_id=f"bar-close-{sym}-{ev.bar.end_time.isoformat()}",
                    ),
                    priority=EventPriority.ORDER_MATCHING_FILL,
                )
            feats = self.feature_pipeline.on_bar_closed(ev.bar, t_proc)
            self.event_queue.enqueue(
                StrategyEvaluationEvent(
                    timestamp=t_proc,
                    symbol=sym,
                    bar=ev.bar,
                    features=feats,
                ),
                priority=EventPriority.STRATEGY_EVALUATION,
            )
            self.event_queue.enqueue(
                PortfolioMarkTriggerEvent(
                    timestamp=t_proc,
                    symbol=sym,
                    mark_price=float(ev.bar.close),
                ),
                priority=EventPriority.PORTFOLIO_MARK_TO_MARKET,
            )

        elif prio == EventPriority.STRATEGY_EVALUATION:
            if not isinstance(ev, StrategyEvaluationEvent):
                raise UnsupportedEventTypeError(f"Expected StrategyEvaluationEvent, got {type(ev)}")
            orders = self.strategy.on_features(ev.symbol, ev.features, t_proc)
            for order in orders:
                self.event_queue.enqueue(
                    OrderProposalEvent(
                        timestamp=t_proc,
                        order=order,
                        reference_price=float(ev.bar.close),
                    ),
                    priority=EventPriority.ORDER_PROPOSAL_RISK,
                )

        elif prio == EventPriority.ORDER_PROPOSAL_RISK:
            if not isinstance(ev, OrderProposalEvent):
                raise UnsupportedEventTypeError(f"Expected OrderProposalEvent, got {type(ev)}")
            sym = ev.order.symbol.upper()
            spec = self.instrument_specs[sym]
            equity = float(self.portfolio.get_total_equity(as_of=t_proc))
            dd_frac = (
                max(0.0, (self._peak_equity - equity) / self._peak_equity)
                if self._peak_equity > 0
                else 0.0
            )
            check = self.risk_engine.evaluate_order(
                order=ev.order,
                portfolio_equity=equity,
                current_drawdown_pct=dd_frac,
                daily_loss_pct=self.risk_tracker.daily_loss_pct,
                instrument_spec=spec,
                reference_price=ev.reference_price,
            )
            if check.approved:
                self.event_queue.enqueue(
                    OrderApprovedEvent(
                        timestamp=t_proc,
                        order=ev.order,
                        reference_price=ev.reference_price,
                    ),
                    priority=EventPriority.ORDER_SUBMISSION_RESERVATION,
                )
            else:
                self.event_queue.enqueue(
                    OrderRejectedEvent(
                        timestamp=t_proc,
                        order=ev.order,
                        reason=check.reason,
                    ),
                    priority=EventPriority.ORDER_PROPOSAL_RISK,
                )

        elif prio == EventPriority.ORDER_SUBMISSION_RESERVATION:
            if isinstance(ev, OrderCancelRequestEvent):
                self.order_manager.cancel_order(ev.order_id, timestamp=t_proc, reason=ev.reason)
                self.risk_tracker.release_order(ev.order_id)
            elif isinstance(ev, OrderApprovedEvent):
                sym = ev.order.symbol.upper()
                spec = self.instrument_specs[sym]
                acct_type = self.accounting_map[sym]
                try:
                    self.risk_tracker.reserve_order(
                        order=ev.order,
                        spec=spec,
                        accounting_classification=acct_type,
                        portfolio=self.portfolio,
                        as_of=t_proc,
                        reference_price=Decimal(str(ev.reference_price)),
                        max_slippage_allowance_pct=self.config.max_slippage_allowance_pct,
                    )
                except RiskReservationError as exc:
                    self.event_queue.enqueue(
                        OrderRejectedEvent(timestamp=t_proc, order=ev.order, reason=str(exc)),
                        priority=EventPriority.ORDER_SUBMISSION_RESERVATION,
                    )
                    return

                approved_order = ev.order.model_copy(deep=True)
                if approved_order.status == OrderStatus.PENDING_RISK:
                    approved_order.transition_to(OrderStatus.APPROVED, timestamp=t_proc)
                sub_evt = OrderSubmittedEvent(
                    timestamp=t_proc, order=approved_order, submission_time=t_proc
                )
                self.order_manager.register_order(sub_evt, instrument_spec=spec)
            else:
                raise UnsupportedEventTypeError(
                    f"Unsupported Priority 4 event type: {type(ev).__name__}"
                )

        elif prio == EventPriority.MARKET_BAR_OPENED:
            if not isinstance(ev, MarketBarOpenedEvent):
                raise UnsupportedEventTypeError(f"Expected MarketBarOpenedEvent, got {type(ev)}")
            obs = ev.observation
            self._opening_observations[obs.market_event_id] = obs
            self._latest_prices[obs.symbol.upper()] = float(obs.open_price)
            self.event_queue.enqueue(
                OrderMatchingTriggerEvent(
                    timestamp=t_proc,
                    symbol=obs.symbol.upper(),
                    market_event_id=obs.market_event_id,
                ),
                priority=EventPriority.ORDER_MATCHING_FILL,
            )

        elif prio == EventPriority.ORDER_MATCHING_FILL:
            if not isinstance(ev, OrderMatchingTriggerEvent):
                raise UnsupportedEventTypeError(
                    f"Expected OrderMatchingTriggerEvent, got {type(ev)}"
                )
            if self._awaiting_reconciliation:
                # A bar's close and the next bar's open share a timestamp. Matching the open now
                # would use orders and fees from before the close's fills are booked.
                self._deferred_matching.append(ev)
            else:
                self._stage_matching(ev, t_proc)

        elif prio == EventPriority.LEDGER_RECONCILIATION:
            if isinstance(ev, StagedMatchingCompletedEvent):
                assert pre_snap is not None
                self._execute_priority_7_transaction(
                    session_id=ev.session_id,
                    seq_id=item.sequence_id,
                    t_proc=t_proc,
                    pre_snap=pre_snap,
                )
                self._awaiting_reconciliation = False
                if self._deferred_matching:
                    self._stage_matching(self._deferred_matching.popleft(), t_proc)
            else:
                return

        elif prio == EventPriority.PORTFOLIO_MARK_TO_MARKET:
            if not isinstance(ev, PortfolioMarkTriggerEvent):
                raise UnsupportedEventTypeError(
                    f"Expected PortfolioMarkTriggerEvent, got {type(ev)}"
                )
            self._latest_prices[ev.symbol.upper()] = ev.mark_price
            marked = self.portfolio.mark_portfolio(
                timestamp=t_proc,
                current_prices=dict(self._latest_prices),
                peak_equity=self._peak_equity,
            )
            self._peak_equity = max(self._peak_equity, marked.equity)
            self._max_drawdown_pct = max(self._max_drawdown_pct, marked.drawdown_pct)
            self._equity_curve.append((t_proc, marked.equity))
            self.risk_tracker.update_daily_loss(self.portfolio, t_proc)

    def _stage_matching(self, ev: OrderMatchingTriggerEvent, t_proc: datetime) -> None:
        """Match active orders against one market event and queue the fills for reconciliation."""
        active_orders = self.order_manager.get_active_orders(symbol=ev.symbol)
        if ev.market_event_id in self._opening_observations:
            obs = self._opening_observations[ev.market_event_id]
            session = self.fill_engine.stage_opening_observation(
                obs,
                active_orders,
                run_id=self._run_id,
                expected_queue_reset_epoch=self.event_queue.reset_epoch,
            )
        else:
            bar = self._latest_bars[ev.symbol]
            bracket_map: dict[str, str] = {}
            for snap in active_orders:
                b = self.order_manager.get_bracket_for_order(snap.order.id)
                if b is not None:
                    bracket_map[snap.order.id] = b.bracket_id
            session = self.fill_engine.stage_bar(
                bar,
                active_orders,
                ev.market_event_id,
                bracket_membership=bracket_map or None,
                run_id=self._run_id,
                availability_time=t_proc,
                expected_queue_reset_epoch=self.event_queue.reset_epoch,
            )
        reconcile_evt = StagedMatchingCompletedEvent(
            timestamp=t_proc,
            session_id=session.session_id,
            market_event_id=ev.market_event_id,
        )
        queued = self.event_queue.enqueue(
            reconcile_evt, priority=EventPriority.LEDGER_RECONCILIATION
        )
        self._staged_sessions[session.session_id] = replace(
            session, expected_reconciliation_seq_id=queued.sequence_id
        )
        self._awaiting_reconciliation = True

    def _execute_priority_7_transaction(
        self,
        *,
        session_id: str,
        seq_id: int,
        t_proc: datetime,
        pre_snap: CoordinatorPreDispatchSnapshot,
    ) -> None:
        session = self._staged_sessions.get(session_id)
        if session is None or session.status != SessionStatus.STAGED:
            raise InvalidModelConfigurationError(
                f"Invalid or missing staging session '{session_id}'"
            )
        if session.expected_queue_reset_epoch != self.event_queue.reset_epoch:
            raise InvalidModelConfigurationError("MatchingStagingSession reset epoch mismatch")
        if session.expected_reconciliation_seq_id != seq_id:
            raise InvalidModelConfigurationError("MatchingStagingSession sequence ID mismatch")

        comm_model = self.fill_engine._commission_model
        liq_model = self.fill_engine._liquidity_model
        if not isinstance(comm_model, TransactionalCommissionModel):
            raise InvalidModelConfigurationError(
                "CommissionModel must be TransactionalCommissionModel"
            )
        if not isinstance(liq_model, DefaultLiquidityModel):
            raise InvalidModelConfigurationError("LiquidityModel must be DefaultLiquidityModel")

        token: PublicationBatchToken | EmptyPublicationBatchToken | None = None
        try:
            self._staged_sessions[session_id] = replace(session, status=SessionStatus.COMMITTING)

            # Stage 1: Commission previews
            for prev in session.ordered_commission_previews:
                cand_match = next(c for c in session.candidates if c.fill_id == prev.fill_id)
                spec = self.instrument_specs.get(cand_match.symbol.upper())
                comm_model.commit_preview(prev, cand_match.order_snapshot, spec)

            # Stage 2: Liquidity usages
            for usage in session.staged_liquidity_usages:
                liq_model.commit_liquidity_usage(usage)

            # Stage 3: FillEngine registry commit
            self.fill_engine.commit_staged_session(session)

            # Stage 4, 5, 6: OrderManager -> Portfolio -> RiskTracker
            downstream: list[tuple[Any, EventPriority]] = []
            for cand in session.candidates:
                sym = cand.symbol.upper()
                spec = self.instrument_specs[sym]
                acct_type = self.accounting_map[sym]
                current_snap = self.order_manager.get_execution_state(cand.order_id)
                if current_snap.is_terminal:
                    continue
                self.order_manager.record_fill(cand.fill_record, processing_time=t_proc)
                pevt = cand.to_portfolio_event(processing_time=t_proc)
                pos_evt = self.portfolio.apply_fill(
                    event=pevt,
                    spec=spec,
                    accounting_type=acct_type,
                    commission_currency=cand.commission_currency,
                )
                self.risk_tracker.consume_fill(cand.fill_record, spec)
                self._total_fills += 1

                curr_realized = self.portfolio.positions.get_cumulative_realized_pnl(
                    spec.profit_currency
                )
                prev_realized = self._last_realized_by_curr.get(spec.profit_currency, Decimal(0))
                if curr_realized != prev_realized:
                    pnl = self.portfolio.currency_converter.convert(
                        curr_realized - prev_realized,
                        spec.profit_currency,
                        self.portfolio.account_currency,
                        as_of=t_proc,
                    )
                    self._trade_pnls.append(float(pnl.converted_amount))
                    self._last_realized_by_curr[spec.profit_currency] = curr_realized

                downstream.append((pevt, EventPriority.LEDGER_RECONCILIATION))
                downstream.append((pos_evt, EventPriority.LEDGER_RECONCILIATION))

            # Stage 7: Pre-construct & validate downstream events
            token = self.event_queue.prepare_publication_batch(downstream)

            # Stage 8: IRREVOCABLE POINT OF NO RETURN
            self.event_queue.commit_publication(token)
            self._staged_sessions[session_id] = replace(session, status=SessionStatus.COMMITTED)
        except Exception:
            if token is not None:
                try:
                    self.event_queue.discard_publication(token)
                except Exception as disc_exc:  # noqa: BLE001
                    logging.getLogger(__name__).debug("Failed to discard token: %s", disc_exc)
            try:
                self._restore_pre_dispatch_snapshot(pre_snap)
                self._state = CoordinatorState.READY
            except Exception as rb_exc:
                self._state = CoordinatorState.HALTED
                raise EngineHaltedError(f"Rollback failed: {rb_exc}") from rb_exc
            raise

    def reset(self) -> None:
        """Reset all run-specific state across all components."""
        if self._state == CoordinatorState.HALTED:
            raise EngineHaltedError("Cannot reset a HALTED EngineCoordinator")
        try:
            self.event_queue.reset()
            self.clock.reset()
            self.fill_engine.reset()
            self.order_manager.reset()
            self.portfolio.reset()
            self.risk_tracker.reset()
            self.strategy.reset()
            self.feature_pipeline.reset()
            self.market_source.reset()

            self._run_id = uuid.uuid4().hex
            self._staged_sessions.clear()
            self._awaiting_reconciliation = False
            self._deferred_matching.clear()
            self._opening_observations.clear()
            self._latest_bars.clear()
            self._latest_prices.clear()
            self._peak_equity = float(self.config.initial_cash)
            self._max_drawdown_pct = 0.0
            self._total_fills = 0
            self._events_processed = 0
            self._equity_curve.clear()
            self._trade_pnls.clear()
            self._last_realized_by_curr.clear()
            self._state = CoordinatorState.INITIALIZING
        except Exception as exc:
            self._state = CoordinatorState.HALTED
            raise EngineHaltedError(f"Reset failed: {exc}") from exc
