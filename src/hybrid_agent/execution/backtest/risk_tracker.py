"""Portfolio-level risk reservation and exposure tracker (Milestone 3B.5 Rev 3.9)."""

import uuid
from dataclasses import dataclass, replace
from datetime import date, datetime
from decimal import Decimal
from types import MappingProxyType

from hybrid_agent.core.constants import OrderSide, OrderType
from hybrid_agent.core.models import InstrumentSpecification, Order, validate_utc_timestamp
from hybrid_agent.execution.backtest.commission import (
    estimate_remaining_order_fee,
)
from hybrid_agent.execution.backtest.execution_models import (
    CommissionModel,
    InvalidModelConfigurationError,
)
from hybrid_agent.execution.backtest.portfolio import AccountingClassification, Portfolio
from hybrid_agent.execution.backtest.state import FillRecord, OrderSnapshot


class RiskReservationError(RuntimeError):
    """Raised when an order reservation or fill overrun violates portfolio risk/cash limits."""


@dataclass(frozen=True)
class OrderReservationRecord:
    """Immutable per-order cash/inventory/fee reservation record."""

    reservation_id: str
    order_id: str
    symbol: str
    side: OrderSide
    accounting_classification: AccountingClassification
    is_reduce_only: bool
    reserved_quantity: Decimal
    contract_size: Decimal
    max_price_cap: Decimal | None
    reserved_principal: Decimal
    reserved_fee: Decimal
    fee_currency: str | None
    bracket_id: str | None
    monetary_risk: Decimal = Decimal(0)
    already_charged_raw_fee: Decimal = Decimal(0)
    already_charged_fee: Decimal = Decimal(0)
    fixed_order_charged: bool = False


@dataclass(frozen=True)
class SharedBracketReservation:
    """Immutable OCO bracket reservation avoiding double-reserving SL and TP legs."""

    bracket_id: str
    parent_order_id: str
    symbol: str
    entry_side: OrderSide
    allocated_exposure: Decimal
    closed_exposure: Decimal
    active_sl_order_id: str | None
    active_tp_order_id: str | None
    reserved_fee_pool: Decimal
    fee_currency: str | None

    @property
    def residual_exposure(self) -> Decimal:
        return max(Decimal(0), self.allocated_exposure - self.closed_exposure)


@dataclass(frozen=True)
class RiskTrackerRollbackSnapshot:
    """Deeply immutable rollback snapshot of PortfolioRiskTracker state."""

    reservations: MappingProxyType[str, OrderReservationRecord]
    shared_brackets: MappingProxyType[str, SharedBracketReservation]
    reserved_sell_shares: MappingProxyType[str, Decimal]
    processed_fills: frozenset[str]
    session_open_equity: Decimal | None
    session_date: date | None
    daily_loss_pct: float


class PortfolioRiskTracker:
    """Tracks combined portfolio cash/margin/inventory reservations and aggregate risk."""

    def __init__(
        self,
        *,
        commission_model: CommissionModel,
        aggregate_portfolio_risk_limit_pct: float | None = 0.05,
        short_cfd_mandatory_protective_stop: bool = True,
        stop_loss_only_brackets_allowed: bool = True,
        daily_loss_reset_boundary: str = "UTC_MIDNIGHT",
    ) -> None:
        self._commission_model = commission_model
        self._aggregate_portfolio_risk_limit_pct = aggregate_portfolio_risk_limit_pct
        self._short_cfd_mandatory_protective_stop = short_cfd_mandatory_protective_stop
        self._stop_loss_only_brackets_allowed = stop_loss_only_brackets_allowed
        self._daily_loss_reset_boundary = daily_loss_reset_boundary

        self._reservations: dict[str, OrderReservationRecord] = {}
        self._shared_brackets: dict[str, SharedBracketReservation] = {}
        self._reserved_sell_shares: dict[str, Decimal] = {}
        self._processed_fills: set[str] = set()
        self._session_open_equity: Decimal | None = None
        self._session_date: date | None = None
        self._daily_loss_pct: float = 0.0

    @property
    def session_open_equity(self) -> Decimal | None:
        return self._session_open_equity

    @property
    def daily_loss_pct(self) -> float:
        return self._daily_loss_pct

    def initialize_session(self, equity: Decimal, as_of: datetime) -> None:
        utc_ts = validate_utc_timestamp(as_of)
        if equity <= Decimal(0):
            raise InvalidModelConfigurationError(f"session_open_equity must be > 0, got {equity}")
        self._session_open_equity = equity
        self._session_date = utc_ts.date()
        self._daily_loss_pct = 0.0

    def update_daily_loss(self, portfolio: Portfolio, as_of: datetime) -> float:
        utc_ts = validate_utc_timestamp(as_of)
        equity = portfolio.get_total_equity(as_of=utc_ts)
        if self._session_open_equity is None or (
            self._daily_loss_reset_boundary == "UTC_MIDNIGHT"
            and self._session_date is not None
            and utc_ts.date() != self._session_date
        ):
            self._session_date = utc_ts.date()
            self._session_open_equity = max(Decimal("1e-9"), equity)
            self._daily_loss_pct = 0.0
            return 0.0

        if self._session_open_equity <= Decimal(0):
            self._daily_loss_pct = 0.0
            return 0.0
        raw_loss = float((self._session_open_equity - equity) / self._session_open_equity)
        self._daily_loss_pct = max(0.0, min(1.0, raw_loss))
        return self._daily_loss_pct

    def total_reserved_cash(self, currency: str) -> Decimal:
        curr = currency.upper()
        total = Decimal(0)
        for rec in self._reservations.values():
            if (
                rec.accounting_classification == AccountingClassification.CASH_EQUITY
                and rec.side == OrderSide.BUY
            ):
                total += rec.reserved_principal
            if rec.fee_currency is not None and rec.fee_currency.upper() == curr:
                total += rec.reserved_fee
        return total

    def total_reserved_risk(self) -> Decimal:
        return sum((r.monetary_risk for r in self._reservations.values()), Decimal(0))

    def reserve_order(
        self,
        *,
        order: Order,
        spec: InstrumentSpecification,
        accounting_classification: AccountingClassification,
        portfolio: Portfolio,
        as_of: datetime,
        reference_price: Decimal,
        max_slippage_allowance_pct: Decimal | None = Decimal("0.02"),
        is_reduce_only: bool = False,
        bracket_id: str | None = None,
    ) -> OrderReservationRecord:
        """Reserve cash, shares, fees, and aggregate risk budget for an approved order."""
        utc_ts = validate_utc_timestamp(as_of)
        sym = order.symbol.upper()
        qty = Decimal(str(order.quantity))
        c_size = Decimal(str(spec.contract_size))
        order_snap = OrderSnapshot.from_order(order)

        if (
            not self._stop_loss_only_brackets_allowed
            and order.stop_loss_price is not None
            and order.take_profit_price is None
        ):
            raise RiskReservationError(
                f"Stop-loss-only brackets prohibited by policy for order '{order.id}'"
            )

        if (
            self._short_cfd_mandatory_protective_stop
            and accounting_classification == AccountingClassification.LINEAR_CFD
            and order.side == OrderSide.SELL
            and not is_reduce_only
            and order.stop_loss_price is None
        ):
            pos = portfolio.positions.get_position(sym)
            if pos is None or pos.side == OrderSide.SELL:
                raise RiskReservationError(
                    f"Short CFD entry '{order.id}' requires mandatory protective stop_loss_price"
                )

        price_cap: Decimal | None = None
        reserved_principal = Decimal(0)

        if accounting_classification == AccountingClassification.CASH_EQUITY:
            if order.side == OrderSide.BUY:
                if order.order_type == OrderType.LIMIT and order.limit_price is not None:
                    price_cap = Decimal(str(order.limit_price))
                elif order.order_type == OrderType.MARKET:
                    if max_slippage_allowance_pct is None or reference_price <= Decimal(0):
                        raise RiskReservationError(
                            f"Market BUY '{order.id}' requires reference_price and max_slippage_allowance_pct"
                        )
                    price_cap = reference_price * (Decimal(1) + max_slippage_allowance_pct)
                elif order.limit_price is not None:
                    price_cap = Decimal(str(order.limit_price))
                else:
                    price_cap = reference_price
                reserved_principal = qty * c_size * price_cap
            else:
                pos = portfolio.positions.get_position(sym)
                pos_qty = (
                    Decimal(str(pos.quantity))
                    if (pos is not None and pos.side == OrderSide.BUY)
                    else Decimal(0)
                )
                already_reserved = self._reserved_sell_shares.get(sym, Decimal(0))
                unencumbered = pos_qty - already_reserved
                if qty > unencumbered:
                    raise RiskReservationError(
                        f"Insufficient unencumbered shares for SELL '{order.id}': "
                        f"requested {qty}, available {unencumbered}"
                    )
                self._reserved_sell_shares[sym] = already_reserved + qty
                price_cap = (
                    Decimal(str(order.limit_price))
                    if order.limit_price is not None
                    else reference_price
                )
        else:
            price_cap = (
                Decimal(str(order.limit_price))
                if order.limit_price is not None
                else reference_price
            )
            if is_reduce_only:
                pos = portfolio.positions.get_position(sym)
                if pos is None or pos.side == order.side:
                    raise RiskReservationError(
                        f"Reduce-only CFD exit '{order.id}' has no opposing open position"
                    )
                other_exit_qty = sum(
                    (
                        r.reserved_quantity
                        for r in self._reservations.values()
                        if r.symbol == sym and r.is_reduce_only and r.side == order.side
                    ),
                    Decimal(0),
                )
                if qty > Decimal(str(pos.quantity)) - other_exit_qty:
                    raise RiskReservationError(
                        f"Reduce-only CFD exit '{order.id}' exceeds open quantity {pos.quantity}"
                    )

        est_fee, fee_curr = estimate_remaining_order_fee(
            self._commission_model,
            order_snap,
            qty,
            price_cap if price_cap is not None else reference_price,
            spec,
        )

        # Verify unencumbered cash for CASH_EQUITY BUY + fees
        acct_curr = portfolio.account_currency
        avail_cash = portfolio.cashbook.get_balance(acct_curr) - self.total_reserved_cash(acct_curr)
        needed_cash = reserved_principal + (
            est_fee if (fee_curr is None or fee_curr.upper() == acct_curr) else Decimal(0)
        )
        if needed_cash > avail_cash:
            if (
                accounting_classification == AccountingClassification.CASH_EQUITY
                and order.side == OrderSide.SELL
            ):
                self._reserved_sell_shares[sym] = max(
                    Decimal(0), self._reserved_sell_shares.get(sym, Decimal(0)) - qty
                )
            raise RiskReservationError(
                f"Insufficient unencumbered cash for '{order.id}': needed {needed_cash}, available {avail_cash}"
            )

        monetary_risk = Decimal(0)
        if not is_reduce_only and order.stop_loss_price is not None:
            sl_px = Decimal(str(order.stop_loss_price))
            entry_px = price_cap if price_cap is not None else reference_price
            monetary_risk = portfolio.currency_converter.convert(
                abs(entry_px - sl_px) * qty * c_size,
                spec.profit_currency,
                acct_curr,
                as_of=utc_ts,
            ).converted_amount

        if (
            self._aggregate_portfolio_risk_limit_pct is not None
            and not is_reduce_only
            and monetary_risk > Decimal(0)
        ):
            equity = portfolio.get_total_equity(as_of=utc_ts)
            max_risk_budget = equity * Decimal(str(self._aggregate_portfolio_risk_limit_pct))
            if self.total_reserved_risk() + monetary_risk > max_risk_budget:
                if (
                    accounting_classification == AccountingClassification.CASH_EQUITY
                    and order.side == OrderSide.SELL
                ):
                    self._reserved_sell_shares[sym] = max(
                        Decimal(0), self._reserved_sell_shares.get(sym, Decimal(0)) - qty
                    )
                raise RiskReservationError(
                    f"Aggregate portfolio risk limit exceeded for '{order.id}': "
                    f"{self.total_reserved_risk() + monetary_risk} > {max_risk_budget}"
                )

        rec = OrderReservationRecord(
            reservation_id=uuid.uuid4().hex,
            order_id=order.id,
            symbol=sym,
            side=order.side,
            accounting_classification=accounting_classification,
            is_reduce_only=is_reduce_only,
            reserved_quantity=qty,
            contract_size=c_size,
            max_price_cap=price_cap,
            reserved_principal=reserved_principal,
            reserved_fee=est_fee,
            fee_currency=fee_curr,
            bracket_id=bracket_id,
            monetary_risk=monetary_risk,
        )
        self._reservations[order.id] = rec
        return rec

    def consume_fill(
        self,
        fill: FillRecord,
        spec: InstrumentSpecification,
    ) -> None:
        """Consume reservation capacity for an executed fill; fail closed on overrun."""
        if fill.fill_id in self._processed_fills:
            return
        rec = self._reservations.get(fill.order_id)
        if rec is None:
            self._processed_fills.add(fill.fill_id)
            return

        qty = fill.fill_quantity
        if qty > rec.reserved_quantity:
            raise RiskReservationError(
                f"Fill quantity {qty} exceeds reserved quantity {rec.reserved_quantity} for '{fill.order_id}'"
            )

        if (
            rec.accounting_classification == AccountingClassification.CASH_EQUITY
            and rec.side == OrderSide.BUY
            and rec.max_price_cap is not None
        ):
            actual_notional = qty * rec.contract_size * fill.fill_price
            reserved_slice = qty * rec.contract_size * rec.max_price_cap
            if actual_notional + fill.fee > reserved_slice + rec.reserved_fee:
                raise RiskReservationError(
                    f"Fill cost overrun for '{fill.order_id}': actual {actual_notional + fill.fee} > "
                    f"reserved {reserved_slice + rec.reserved_fee}"
                )
            new_principal = max(Decimal(0), rec.reserved_principal - reserved_slice)
        else:
            new_principal = rec.reserved_principal

        if (
            rec.accounting_classification == AccountingClassification.CASH_EQUITY
            and rec.side == OrderSide.SELL
        ):
            sym = rec.symbol
            self._reserved_sell_shares[sym] = max(
                Decimal(0), self._reserved_sell_shares.get(sym, Decimal(0)) - qty
            )

        remaining_qty = rec.reserved_quantity - qty
        new_fee = max(Decimal(0), rec.reserved_fee - fill.fee)
        if remaining_qty <= Decimal(0):
            self._reservations.pop(fill.order_id, None)
        else:
            self._reservations[fill.order_id] = replace(
                rec,
                reserved_quantity=remaining_qty,
                reserved_principal=new_principal,
                reserved_fee=new_fee,
                already_charged_fee=rec.already_charged_fee + fill.fee,
                fixed_order_charged=rec.fixed_order_charged or (fill.fee > Decimal(0)),
            )
        self._processed_fills.add(fill.fill_id)

    def release_order(self, order_id: str) -> None:
        """Release remaining reservation when an order is cancelled or rejected."""
        rec = self._reservations.pop(order_id, None)
        if rec is None:
            return
        if (
            rec.accounting_classification == AccountingClassification.CASH_EQUITY
            and rec.side == OrderSide.SELL
        ):
            sym = rec.symbol
            self._reserved_sell_shares[sym] = max(
                Decimal(0), self._reserved_sell_shares.get(sym, Decimal(0)) - rec.reserved_quantity
            )

    def snapshot_state(self) -> RiskTrackerRollbackSnapshot:
        return RiskTrackerRollbackSnapshot(
            reservations=MappingProxyType(dict(self._reservations)),
            shared_brackets=MappingProxyType(dict(self._shared_brackets)),
            reserved_sell_shares=MappingProxyType(dict(self._reserved_sell_shares)),
            processed_fills=frozenset(self._processed_fills),
            session_open_equity=self._session_open_equity,
            session_date=self._session_date,
            daily_loss_pct=self._daily_loss_pct,
        )

    def restore_state(self, snapshot: RiskTrackerRollbackSnapshot) -> None:
        self._reservations = dict(snapshot.reservations)
        self._shared_brackets = dict(snapshot.shared_brackets)
        self._reserved_sell_shares = dict(snapshot.reserved_sell_shares)
        self._processed_fills = set(snapshot.processed_fills)
        self._session_open_equity = snapshot.session_open_equity
        self._session_date = snapshot.session_date
        self._daily_loss_pct = snapshot.daily_loss_pct

    def reset(self) -> None:
        self._reservations.clear()
        self._shared_brackets.clear()
        self._reserved_sell_shares.clear()
        self._processed_fills.clear()
        self._session_open_equity = None
        self._session_date = None
        self._daily_loss_pct = 0.0
