"""Local paper-trading broker backed by Portfolio, FillEngine, OrderManager, and PortfolioRiskTracker."""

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
from hybrid_agent.execution.backtest.commission import (
    PercentageCommissionModel,
    ZeroCommissionModel,
)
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
from hybrid_agent.execution.backtest.risk_tracker import PortfolioRiskTracker
from hybrid_agent.execution.backtest.slippage import FixedSlippageModel, ZeroSlippageModel
from hybrid_agent.execution.backtest.spread import SyntheticBarSpreadModel
from hybrid_agent.execution.base import BaseBroker


class PaperBroker(BaseBroker):
    """Self-contained paper broker with realistic fills, costs, and risk reservations."""

    def __init__(
        self,
        *,
        initial_cash: float = 10_000.0,
        account_currency: str = "USD",
        accounting_classification: AccountingClassification = AccountingClassification.LINEAR_CFD,
        specs: dict[str, InstrumentSpecification] | None = None,
        data_provider: HistoricalMarketDataProvider | None = None,
        commission_rate: float = 0.0,
        spread_bps: float = 2.0,
        fixed_slippage: float = 0.0,
        max_volume_participation: float = 1.0,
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

        comm_model = (
            PercentageCommissionModel(commission_rate, self.account_currency)
            if commission_rate > 0.0
            else ZeroCommissionModel()
        )
        spread_model = SyntheticBarSpreadModel(
            percentage_spread=Decimal(str(spread_bps)) / Decimal(10000)
        )
        slip_model = (
            FixedSlippageModel(fixed_slippage=Decimal(str(fixed_slippage)))
            if fixed_slippage > 0.0
            else ZeroSlippageModel()
        )
        liq_model = DefaultLiquidityModel(
            max_volume_participation=Decimal(str(max_volume_participation)),
            missing_bar_volume_policy=MissingBarVolumePolicy.UNLIMITED_WITH_DIAGNOSTIC,
        )

        self.order_manager = OrderManager()
        self.fill_engine = FillEngine(
            spread_model=spread_model,
            slippage_model=slip_model,
            commission_model=comm_model,
            liquidity_model=liq_model,
            instrument_specs=self.specs,
        )
        self.risk_tracker = PortfolioRiskTracker(
            commission_model=comm_model,
            aggregate_portfolio_risk_limit_pct=0.05,
            short_cfd_mandatory_protective_stop=(
                accounting_classification == AccountingClassification.LINEAR_CFD
            ),
            stop_loss_only_brackets_allowed=True,
            daily_loss_reset_boundary="UTC_MIDNIGHT",
        )
        self.risk_tracker.initialize_session(Decimal(str(initial_cash)), datetime.now(UTC))
        self._bar_counter = 0
        self._processed_bars: set[tuple[str, datetime]] = set()
        self._latest_prices: dict[str, Decimal] = {}

    def get_equity(self) -> float:
        return float(self.portfolio.get_total_equity(as_of=datetime.now(UTC)))

    def get_cash_balance(self, currency: str | None = None) -> float:
        curr = (currency or self.account_currency).upper()
        return float(self.portfolio.cashbook.get_balance(curr))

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
        sym = order.symbol.upper()
        spec = self.specs[sym]
        sub_time = order.updated_at
        ref_px = self._latest_prices.get(sym)
        if ref_px is None:
            ref_px = (
                Decimal(str(order.limit_price)) if order.limit_price is not None else Decimal(1)
            )

        self.risk_tracker.reserve_order(
            order=order,
            spec=spec,
            accounting_classification=self.accounting_classification,
            portfolio=self.portfolio,
            as_of=sub_time,
            reference_price=ref_px,
        )

        submitted_order = order.model_copy(deep=True)
        if submitted_order.status == OrderStatus.PENDING_RISK:
            submitted_order.transition_to(OrderStatus.APPROVED, timestamp=sub_time)
        evt = OrderSubmittedEvent(
            order=submitted_order, timestamp=sub_time, submission_time=sub_time
        )
        self.order_manager.register_order(evt, instrument_spec=spec)
        snap = self.order_manager.get_execution_state(order.id)
        return submitted_order.model_copy(update={"status": snap.order.status})

    def cancel_order(self, order_id: str) -> bool:
        try:
            self.order_manager.cancel_order(
                order_id,
                timestamp=datetime.now(UTC),
                reason="Cancelled via PaperBroker",
            )
            self.risk_tracker.release_order(order_id)
            return True
        except OrderManagerError:
            return False

    def process_bar(self, bar: Bar) -> int:
        """Match active resting orders against an incoming bar and reconcile Portfolio."""
        sym = bar.symbol.upper()
        self._latest_prices[sym] = Decimal(str(bar.close))
        bar_key = (sym, bar.end_time)
        if bar_key in self._processed_bars:
            return 0
        self._processed_bars.add(bar_key)

        self._bar_counter += 1
        active = self.order_manager.get_active_orders(symbol=sym)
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
                market_event_id=f"paper-bar-{sym}-{bar.start_time.isoformat()}",
                bracket_membership=bracket_map or None,
            )
            spec = self.specs[sym]
            for cand in candidates:
                snap = self.order_manager.get_execution_state(cand.order_id)
                if snap.is_terminal:
                    continue
                self.order_manager.record_fill(cand.fill_record, processing_time=bar.end_time)
                pevt, curr = cand.to_portfolio_event_and_currency()
                self.portfolio.apply_fill(
                    event=pevt,
                    spec=spec,
                    accounting_type=self.accounting_classification,
                    commission_currency=curr,
                )
                self.risk_tracker.consume_fill(cand.fill_record, spec)
                fills_applied += 1

        self.portfolio.update_market_price(sym, bar.close, bar.end_time)
        return fills_applied
