"""Local in-memory paper-trading broker backed by Portfolio and FillEngine."""

from datetime import UTC, datetime
from decimal import Decimal

from hybrid_agent.core.constants import OrderStatus
from hybrid_agent.core.models import (
    Bar,
    InstrumentSpecification,
    Order,
    Position,
    Timeframe,
)
from hybrid_agent.data.base import HistoricalMarketDataProvider
from hybrid_agent.execution.backtest.events import OrderSubmittedEvent
from hybrid_agent.execution.backtest.fill_engine import FillEngine
from hybrid_agent.execution.backtest.liquidity import (
    DefaultLiquidityModel,
    MissingBarVolumePolicy,
)
from hybrid_agent.execution.backtest.order_manager import OrderManager, OrderManagerError
from hybrid_agent.execution.backtest.portfolio import (
    AccountingClassification,
    Portfolio,
    TimestampedCurrencyConverter,
)
from hybrid_agent.execution.base import BaseBroker


class PaperBroker(BaseBroker):
    """Self-contained paper broker for multi-market simulation without live credentials."""

    def __init__(
        self,
        *,
        initial_cash: float = 10_000.0,
        account_currency: str = "USD",
        accounting_classification: AccountingClassification = AccountingClassification.LINEAR_CFD,
        specs: dict[str, InstrumentSpecification] | None = None,
        data_provider: HistoricalMarketDataProvider | None = None,
    ) -> None:
        self.account_currency = account_currency.upper()
        self.accounting_classification = accounting_classification
        self.specs: dict[str, InstrumentSpecification] = dict(specs or {})
        self.data_provider = data_provider

        self.converter = TimestampedCurrencyConverter(pivot_currency=self.account_currency)
        self.portfolio = Portfolio(
            account_currency=self.account_currency,
            currency_converter=self.converter,
        )
        self.portfolio.initialize_cash(
            currency=self.account_currency,
            amount=Decimal(str(initial_cash)),
            timestamp=datetime.now(UTC),
            reference_id="paper-init",
        )
        for sym, spec in self.specs.items():
            self.portfolio.register_instrument(
                symbol=sym,
                accounting_classification=accounting_classification,
                quote_currency=spec.quote_currency,
                profit_currency=spec.profit_currency,
                contract_size=spec.contract_size,
            )

        self.order_manager = OrderManager()
        self.fill_engine = FillEngine(
            liquidity_model=DefaultLiquidityModel(
                missing_bar_volume_policy=MissingBarVolumePolicy.UNLIMITED_WITH_DIAGNOSTIC
            ),
            instrument_specs=self.specs,
        )
        self._bar_counter = 0

    def get_equity(self) -> float:
        return float(self.portfolio.get_total_equity(as_of=datetime.now(UTC)))

    def get_positions(self) -> list[Position]:
        return self.portfolio.positions.get_open_positions()

    def get_latest_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        count: int = 120,
    ) -> list[Bar]:
        if self.data_provider is None:
            return []
        end = datetime.now(UTC)
        start = end - timeframe.timedelta * max(count + 10, 60)
        bars = self.data_provider.get_historical_bars(symbol, timeframe, start, end)
        return bars[-count:]

    def submit_order(self, order: Order) -> Order:
        spec = self.specs.get(order.symbol)
        sub_time = order.updated_at
        if order.status == OrderStatus.PENDING_RISK:
            order.transition_to(OrderStatus.APPROVED, timestamp=sub_time)
        evt = OrderSubmittedEvent(order=order, timestamp=sub_time, submission_time=sub_time)
        self.order_manager.register_order(evt, instrument_spec=spec)
        snap = self.order_manager.get_execution_state(order.id)
        return order.model_copy(update={"status": snap.order.status})

    def cancel_order(self, order_id: str) -> bool:
        try:
            self.order_manager.cancel_order(
                order_id,
                timestamp=datetime.now(UTC),
                reason="Cancelled via PaperBroker",
            )
            return True
        except OrderManagerError:
            return False

    def process_bar(self, bar: Bar) -> int:
        """Match active resting orders against an incoming bar and reconcile Portfolio."""
        self._bar_counter += 1
        active = self.order_manager.get_active_orders(symbol=bar.symbol)
        fills_applied = 0
        if active:
            bracket_map = {
                s.order.id: b.bracket_id
                for s in active
                if (b := self.order_manager.get_bracket_for_order(s.order.id)) is not None
            }
            candidates = self.fill_engine.match_bar(
                bar=bar,
                active_orders=active,
                market_event_id=f"paper-bar-{self._bar_counter}-{bar.start_time.isoformat()}",
                bracket_membership=bracket_map or None,
            )
            spec = self.specs[bar.symbol]
            for cand in candidates:
                snap = self.order_manager.get_execution_state(cand.order_id)
                if snap.is_terminal:
                    continue
                self.order_manager.record_fill(cand.fill_record)
                pevt, curr = cand.to_portfolio_event_and_currency()
                self.portfolio.apply_fill(
                    event=pevt,
                    spec=spec,
                    accounting_type=self.accounting_classification,
                    commission_currency=curr,
                )
                fills_applied += 1

        self.portfolio.update_market_price(bar.symbol, bar.close, bar.end_time)
        return fills_applied
