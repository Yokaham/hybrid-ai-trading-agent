"""Commission models for FillEngine with mandatory explicit commission currency.

Provides:
- ZeroCommissionModel: Zero commission fee.
- PerShareCommissionModel: Linear commission charged per share/contract with order-level min/max caps.
- PercentageCommissionModel: Percentage of trade notional value with order-level min/max caps.
- FixedPerOrderCommissionModel: Fixed once-per-order fee charged across partial fills.

All models support transactional preparation (calculate_commission) without state mutation
and explicit state commit (commit_commission) with fill-level idempotency.
"""

import math
from dataclasses import dataclass
from decimal import Decimal
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from hybrid_agent.core.models import InstrumentSpecification
from hybrid_agent.execution.backtest.exceptions import CommissionCommitMismatchError
from hybrid_agent.execution.backtest.execution_models import (
    CommissionConflictError,
    CommissionModel,
    InvalidModelConfigurationError,
)
from hybrid_agent.execution.backtest.state import OrderSnapshot


@dataclass(frozen=True)
class CommissionPreview:
    """Immutable multi-fill commission preview for Priority 6 -> Priority 7 transactions."""

    session_id: str
    order_id: str
    fill_id: str
    fill_price: Decimal
    fill_quantity: Decimal
    contract_size: Decimal
    commission_currency: str | None
    incremental_fee: Decimal
    incremental_raw_fee: Decimal
    prev_staged_raw_fee: Decimal
    prev_staged_charged_fee: Decimal
    staged_fill_count: int
    fixed_order_charged: bool
    base_model_generation: int
    commit_ordinal: int
    expected_model_generation: int
    preceding_fill_id: str | None


@dataclass(frozen=True)
class CommissionRollbackSnapshot:
    """Deeply immutable rollback snapshot of TransactionalCommissionModel state."""

    state_generation: int
    committed_fills: MappingProxyType[str, tuple[Any, ...]]
    charged_orders: frozenset[str]
    order_cumulative_raw: MappingProxyType[str, Decimal]
    order_cumulative_charged: MappingProxyType[str, Decimal]


@runtime_checkable
class TransactionalCommissionModel(CommissionModel, Protocol):
    """Protocol for commission models supporting multi-fill Priority 6 -> Priority 7 staging."""

    @property
    def state_generation(self) -> int: ...

    def begin_transaction(self, session_id: str) -> int: ...

    def preview_commission(
        self,
        session_id: str,
        order: OrderSnapshot,
        fill_price: Decimal,
        fill_quantity: Decimal,
        spec: InstrumentSpecification | None,
        fill_id: str,
        commit_ordinal: int,
        preceding_fill_id: str | None,
        staged_state: dict[str, Any] | None = None,
    ) -> CommissionPreview: ...

    def validate_preview(
        self,
        preview: CommissionPreview,
        order: OrderSnapshot,
        spec: InstrumentSpecification | None,
    ) -> None: ...

    def commit_preview(
        self,
        preview: CommissionPreview,
        order: OrderSnapshot,
        spec: InstrumentSpecification | None,
    ) -> tuple[Decimal, str | None]: ...

    def end_transaction(self, session_id: str) -> None: ...

    def snapshot_state(self) -> CommissionRollbackSnapshot: ...

    def restore_state(self, snapshot: CommissionRollbackSnapshot) -> None: ...


class _TransactionalCommissionMixin:
    """Shared transactional preview/validate/commit/snapshot mechanics for built-in commission models."""

    _state_generation: int
    _active_sessions: dict[str, tuple[int, int]]
    _committed_fills: dict[str, Any]

    def _init_tx_state(self) -> None:
        self._state_generation = 0
        self._active_sessions = {}

    @property
    def state_generation(self) -> int:
        return self._state_generation

    def begin_transaction(self, session_id: str) -> int:
        self._active_sessions[session_id] = (self._state_generation, 0)
        return self._state_generation

    def end_transaction(self, session_id: str) -> None:
        self._active_sessions.pop(session_id, None)

    def _effective_contract_size(self, spec: InstrumentSpecification | None) -> Decimal:
        return Decimal(str(spec.contract_size)) if spec is not None else Decimal(1)

    def preview_commission(
        self,
        session_id: str,
        order: OrderSnapshot,
        fill_price: Decimal,
        fill_quantity: Decimal,
        spec: InstrumentSpecification | None,
        fill_id: str,
        commit_ordinal: int,
        preceding_fill_id: str | None,
        staged_state: dict[str, Any] | None = None,
    ) -> CommissionPreview:
        px = _to_decimal(fill_price, "fill_price")
        qty = _to_decimal(fill_quantity, "fill_quantity")
        c_size = self._effective_contract_size(spec)
        base_gen = self._active_sessions.get(session_id, (self._state_generation, 0))[0]
        state = staged_state if staged_state is not None else {}
        prev_raw = Decimal(str(state.get(f"raw:{order.id}", Decimal(0))))
        prev_charged = Decimal(str(state.get(f"charged:{order.id}", Decimal(0))))
        staged_count = int(state.get(f"count:{order.id}", 0))
        fixed_charged = bool(state.get(f"fixed:{order.id}", False))

        # Compute incremental fee using existing non-mutating calculate_commission
        calc = self.calculate_commission  # type: ignore[attr-defined]
        if hasattr(self, "_fixed_fee"):
            fee, curr = calc(
                order,
                px,
                qty,
                spec,
                fill_id,
                staged_charged=fixed_charged,
            )
            inc_raw = fee
            new_fixed = fixed_charged or (fee > Decimal(0))
        elif hasattr(self, "_per_share_rate") or hasattr(self, "_percentage_rate"):
            fee, curr = calc(
                order,
                px,
                qty,
                spec,
                fill_id,
                staged_prev_raw=prev_raw,
                staged_prev_charged=prev_charged,
            )
            if hasattr(self, "_per_share_rate"):
                inc_raw = qty * self._per_share_rate
            else:
                inc_raw = qty * px * c_size * self._percentage_rate  # type: ignore[attr-defined]
            new_fixed = fixed_charged
        else:
            fee, curr = calc(order, px, qty, spec, fill_id)
            inc_raw = Decimal(0)
            new_fixed = fixed_charged

        if staged_state is not None:
            staged_state[f"raw:{order.id}"] = prev_raw + inc_raw
            staged_state[f"charged:{order.id}"] = prev_charged + fee
            staged_state[f"count:{order.id}"] = staged_count + 1
            staged_state[f"fixed:{order.id}"] = new_fixed

        return CommissionPreview(
            session_id=session_id,
            order_id=order.id,
            fill_id=fill_id,
            fill_price=px,
            fill_quantity=qty,
            contract_size=c_size,
            commission_currency=curr,
            incremental_fee=fee,
            incremental_raw_fee=inc_raw,
            prev_staged_raw_fee=prev_raw,
            prev_staged_charged_fee=prev_charged,
            staged_fill_count=staged_count,
            fixed_order_charged=fixed_charged,
            base_model_generation=base_gen,
            commit_ordinal=commit_ordinal,
            expected_model_generation=base_gen + commit_ordinal,
            preceding_fill_id=preceding_fill_id,
        )

    def validate_preview(
        self,
        preview: CommissionPreview,
        order: OrderSnapshot,
        spec: InstrumentSpecification | None,
    ) -> None:
        if preview.expected_model_generation != self._state_generation:
            raise CommissionCommitMismatchError(
                f"Commission state generation mismatch: expected {preview.expected_model_generation}, "
                f"actual {self._state_generation}"
            )
        if preview.order_id != order.id:
            raise CommissionCommitMismatchError(
                f"CommissionPreview order mismatch: {preview.order_id} != {order.id}"
            )
        c_size = self._effective_contract_size(spec)
        if preview.contract_size != c_size:
            raise CommissionCommitMismatchError(
                f"CommissionPreview contract_size mismatch: {preview.contract_size} != {c_size}"
            )
        if preview.fill_id in self._committed_fills:
            raise CommissionConflictError(
                f"Fill '{preview.fill_id}' already committed in TransactionalCommissionModel"
            )

    def commit_preview(
        self,
        preview: CommissionPreview,
        order: OrderSnapshot,
        spec: InstrumentSpecification | None,
    ) -> tuple[Decimal, str | None]:
        self.validate_preview(preview, order, spec)
        commit_fn = self.commit_commission  # type: ignore[attr-defined]
        fee, curr = commit_fn(
            order=order,
            fill_price=preview.fill_price,
            fill_quantity=preview.fill_quantity,
            spec=spec,
            fill_id=preview.fill_id,
        )
        if (fee, curr) != (preview.incremental_fee, preview.commission_currency):
            raise CommissionCommitMismatchError(
                f"Committed commission {(fee, curr)} != preview {(preview.incremental_fee, preview.commission_currency)}"
            )
        if preview.fill_id not in self._committed_fills:
            self._committed_fills[preview.fill_id] = (
                order.id,
                preview.fill_price,
                preview.fill_quantity,
                fee,
                curr,
            )
        self._state_generation += 1
        return fee, curr

    def snapshot_state(self) -> CommissionRollbackSnapshot:
        return CommissionRollbackSnapshot(
            state_generation=self._state_generation,
            committed_fills=MappingProxyType(dict(self._committed_fills)),
            charged_orders=frozenset(getattr(self, "_charged_orders", set())),
            order_cumulative_raw=MappingProxyType(dict(getattr(self, "_order_cumulative_raw", {}))),
            order_cumulative_charged=MappingProxyType(
                dict(getattr(self, "_order_cumulative_charged", {}))
            ),
        )

    def restore_state(self, snapshot: CommissionRollbackSnapshot) -> None:
        self._state_generation = snapshot.state_generation
        self._committed_fills = dict(snapshot.committed_fills)
        if hasattr(self, "_charged_orders"):
            self._charged_orders = set(snapshot.charged_orders)
        if hasattr(self, "_order_cumulative_raw"):
            self._order_cumulative_raw = dict(snapshot.order_cumulative_raw)
        if hasattr(self, "_order_cumulative_charged"):
            self._order_cumulative_charged = dict(snapshot.order_cumulative_charged)
        self._active_sessions.clear()


def estimate_remaining_order_fee(
    model: CommissionModel,
    order: OrderSnapshot,
    remaining_qty: Decimal,
    price_cap: Decimal,
    spec: InstrumentSpecification | None,
    *,
    already_charged_raw: Decimal = Decimal(0),
    already_charged_fee: Decimal = Decimal(0),
    fixed_order_already_charged: bool = False,
) -> tuple[Decimal, str | None]:
    """Estimate exact remaining commission for an order using non-linear cap/fixed-fee semantics."""
    if remaining_qty <= Decimal(0):
        return Decimal(0), None
    if isinstance(model, FixedPerOrderCommissionModel):
        return model.calculate_commission(
            order,
            price_cap,
            remaining_qty,
            spec,
            staged_charged=fixed_order_already_charged,
        )
    if isinstance(model, (PerShareCommissionModel, PercentageCommissionModel)):
        return model.calculate_commission(
            order,
            price_cap,
            remaining_qty,
            spec,
            staged_prev_raw=already_charged_raw,
            staged_prev_charged=already_charged_fee,
        )
    return model.calculate_commission(order, price_cap, remaining_qty, spec)


def _to_decimal(val: Decimal | float | str, name: str) -> Decimal:
    if val is None:
        raise InvalidModelConfigurationError(f"{name} cannot be None")
    if isinstance(val, Decimal):
        dec = val
    elif isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            raise InvalidModelConfigurationError(f"{name} must be a finite number, got {val}")
        dec = Decimal(str(val))
    elif isinstance(val, (int, str)):
        try:
            dec = Decimal(val)
        except Exception as e:
            raise InvalidModelConfigurationError(f"Invalid decimal value for {name}: {val}") from e
    else:
        raise TypeError(f"{name} must be Decimal, float, int, or str, got {type(val).__name__}")
    if not dec.is_finite():
        raise InvalidModelConfigurationError(f"{name} must be a finite Decimal, got {val}")
    return dec


def _normalize_currency(currency: str | None, name: str) -> str:
    if currency is None or not isinstance(currency, str) or not currency.strip():
        raise InvalidModelConfigurationError(f"{name} must be a non-empty string, got {currency!r}")
    return currency.strip().upper()


class ZeroCommissionModel(_TransactionalCommissionMixin, CommissionModel):
    """Zero commission model."""

    def __init__(self) -> None:
        # fill_id -> (order_id, fill_price, fill_quantity, fee, currency)
        self._committed_fills: dict[str, tuple[str, Decimal, Decimal, Decimal, str | None]] = {}
        self._init_tx_state()
        self._init_tx_state()

    def calculate_commission(
        self,
        order: OrderSnapshot,
        fill_price: Decimal,
        fill_quantity: Decimal,
        spec: InstrumentSpecification | None = None,
        fill_id: str | None = None,
        **kwargs: Any,
    ) -> tuple[Decimal, str | None]:
        """Returns (Decimal(0), None). Pure calculation."""
        px = _to_decimal(fill_price, "fill_price")
        qty = _to_decimal(fill_quantity, "fill_quantity")
        if fill_id is not None and fill_id in self._committed_fills:
            cached_order_id, cached_px, cached_qty, cached_fee, cached_curr = self._committed_fills[
                fill_id
            ]
            if cached_order_id != order.id or cached_px != px or cached_qty != qty:
                raise CommissionConflictError(
                    f"Conflicting fill details for committed fill_id '{fill_id}': "
                    f"existing=(order={cached_order_id}, px={cached_px}, qty={cached_qty}) vs "
                    f"incoming=(order={order.id}, px={px}, qty={qty})"
                )
            return cached_fee, cached_curr
        return Decimal(0), None

    def commit_commission(
        self,
        order: OrderSnapshot,
        fill_price: Decimal,
        fill_quantity: Decimal,
        spec: InstrumentSpecification | None = None,
        fill_id: str | None = None,
    ) -> tuple[Decimal, str | None]:
        """Returns (Decimal(0), None) and records fill details if fill_id is supplied."""
        px = _to_decimal(fill_price, "fill_price")
        qty = _to_decimal(fill_quantity, "fill_quantity")
        if fill_id is not None and fill_id in self._committed_fills:
            cached_order_id, cached_px, cached_qty, cached_fee, cached_curr = self._committed_fills[
                fill_id
            ]
            if cached_order_id != order.id or cached_px != px or cached_qty != qty:
                raise CommissionConflictError(
                    f"Conflicting fill details for committed fill_id '{fill_id}': "
                    f"existing=(order={cached_order_id}, px={cached_px}, qty={cached_qty}) vs "
                    f"incoming=(order={order.id}, px={px}, qty={qty})"
                )
            return cached_fee, cached_curr

        if fill_id is not None:
            self._committed_fills[fill_id] = (order.id, px, qty, Decimal(0), None)
        return Decimal(0), None

    def snapshot(self) -> dict[str, tuple[str, Decimal, Decimal, Decimal, str | None]]:
        """Returns an opaque snapshot of internal state for transactional rollback."""
        return dict(self._committed_fills)

    def restore(self, snapshot: Any) -> None:
        """Restores internal state from a previously captured snapshot."""
        if not isinstance(snapshot, dict):
            raise TypeError("Invalid ZeroCommissionModel snapshot format")
        self._committed_fills = dict(snapshot)

    def reset(self) -> None:
        """Clears all committed fills."""
        self._committed_fills.clear()
        self._state_generation = 0
        self._active_sessions.clear()


class PerShareCommissionModel(_TransactionalCommissionMixin, CommissionModel):
    """Linear commission model charging a fixed fee per unit of volume executed.

    Fee = fill_quantity * per_share_rate, bounded by order-level min_per_order and max_per_order.
    Requires an explicit currency.

    Order-Level Semantics across Partial Fills:
    - min_per_order is assessed on the first accepted fill.
    - Subsequent partial fills are charged incrementally based on cumulative raw vs effective fees.
    - The cumulative fee charged across all partial fills never exceeds max_per_order.
    - Idempotent: re-committing the same fill_id does not charge additional fees.
    - Reusing committed fill_id with conflicting details raises CommissionConflictError.
    """

    def __init__(
        self,
        per_share_rate: Decimal | float | str,
        currency: str,
        min_per_order: Decimal | float | str | None = None,
        max_per_order: Decimal | float | str | None = None,
    ) -> None:
        rate = _to_decimal(per_share_rate, "per_share_rate")
        if rate < Decimal(0):
            raise InvalidModelConfigurationError(f"per_share_rate cannot be negative, got {rate}")

        curr = _normalize_currency(currency, "currency")

        min_fee: Decimal | None = None
        if min_per_order is not None:
            min_fee = _to_decimal(min_per_order, "min_per_order")
            if min_fee < Decimal(0):
                raise InvalidModelConfigurationError(
                    f"min_per_order cannot be negative, got {min_fee}"
                )

        max_fee: Decimal | None = None
        if max_per_order is not None:
            max_fee = _to_decimal(max_per_order, "max_per_order")
            if max_fee < Decimal(0):
                raise InvalidModelConfigurationError(
                    f"max_per_order cannot be negative, got {max_fee}"
                )
            if min_fee is not None and max_fee < min_fee:
                raise InvalidModelConfigurationError(
                    f"max_per_order ({max_fee}) cannot be less than min_per_order ({min_fee})"
                )

        self._per_share_rate = rate
        self._currency = curr
        self._min_per_order = min_fee
        self._max_per_order = max_fee

        # Order tracking: order_id -> cumulative raw fee
        self._order_cumulative_raw: dict[str, Decimal] = {}
        # Order tracking: order_id -> cumulative fee charged
        self._order_cumulative_charged: dict[str, Decimal] = {}
        # Fill tracking: fill_id -> (order_id, fill_price, fill_quantity, fee, currency)
        self._committed_fills: dict[str, tuple[str, Decimal, Decimal, Decimal, str | None]] = {}
        self._init_tx_state()

    @property
    def per_share_rate(self) -> Decimal:
        return self._per_share_rate

    @property
    def currency(self) -> str:
        return self._currency

    @property
    def min_per_order(self) -> Decimal | None:
        return self._min_per_order

    @property
    def max_per_order(self) -> Decimal | None:
        return self._max_per_order

    def _calc_incremental(
        self,
        order_id: str,
        fill_quantity: Decimal,
        staged_prev_raw: Decimal | None = None,
        staged_prev_charged: Decimal | None = None,
    ) -> tuple[Decimal, Decimal, Decimal, Decimal]:
        """Calculates tentative incremental fee.

        Returns:
            (raw_fill_fee, incremental_fee, new_cumulative_raw, new_cumulative_charged)
        """
        raw_fill_fee = fill_quantity * self._per_share_rate
        prev_raw = (
            staged_prev_raw
            if staged_prev_raw is not None
            else self._order_cumulative_raw.get(order_id, Decimal(0))
        )
        new_raw = prev_raw + raw_fill_fee

        target_effective = new_raw
        if self._min_per_order is not None and target_effective < self._min_per_order:
            target_effective = self._min_per_order
        if self._max_per_order is not None and target_effective > self._max_per_order:
            target_effective = self._max_per_order

        prev_charged = (
            staged_prev_charged
            if staged_prev_charged is not None
            else self._order_cumulative_charged.get(order_id, Decimal(0))
        )
        incremental_fee = max(Decimal(0), target_effective - prev_charged)
        new_charged = prev_charged + incremental_fee
        return raw_fill_fee, incremental_fee, new_raw, new_charged

    def calculate_commission(
        self,
        order: OrderSnapshot,
        fill_price: Decimal,
        fill_quantity: Decimal,
        spec: InstrumentSpecification | None = None,
        fill_id: str | None = None,
        staged_prev_raw: Decimal | None = None,
        staged_prev_charged: Decimal | None = None,
        **kwargs: Any,
    ) -> tuple[Decimal, str | None]:
        """Calculates tentative commission without committing state."""
        px = _to_decimal(fill_price, "fill_price")
        qty = _to_decimal(fill_quantity, "fill_quantity")
        if qty <= Decimal(0):
            raise ValueError(f"fill_quantity must be strictly positive, got {qty}")

        if fill_id is not None and fill_id in self._committed_fills:
            cached_order_id, cached_px, cached_qty, cached_fee, cached_curr = self._committed_fills[
                fill_id
            ]
            if cached_order_id != order.id or cached_px != px or cached_qty != qty:
                raise CommissionConflictError(
                    f"Conflicting fill details for committed fill_id '{fill_id}': "
                    f"existing=(order={cached_order_id}, px={cached_px}, qty={cached_qty}) vs "
                    f"incoming=(order={order.id}, px={px}, qty={qty})"
                )
            return cached_fee, cached_curr

        _, incremental_fee, _, _ = self._calc_incremental(
            order.id, qty, staged_prev_raw, staged_prev_charged
        )
        if incremental_fee == Decimal(0):
            return Decimal(0), None
        return incremental_fee, self._currency

    def commit_commission(
        self,
        order: OrderSnapshot,
        fill_price: Decimal,
        fill_quantity: Decimal,
        spec: InstrumentSpecification | None = None,
        fill_id: str | None = None,
    ) -> tuple[Decimal, str | None]:
        """Commits commission state for an accepted fill. Idempotent across fill_id."""
        px = _to_decimal(fill_price, "fill_price")
        qty = _to_decimal(fill_quantity, "fill_quantity")
        if qty <= Decimal(0):
            raise ValueError(f"fill_quantity must be strictly positive, got {qty}")

        if fill_id is not None and fill_id in self._committed_fills:
            cached_order_id, cached_px, cached_qty, cached_fee, cached_curr = self._committed_fills[
                fill_id
            ]
            if cached_order_id != order.id or cached_px != px or cached_qty != qty:
                raise CommissionConflictError(
                    f"Conflicting fill details for committed fill_id '{fill_id}': "
                    f"existing=(order={cached_order_id}, px={cached_px}, qty={cached_qty}) vs "
                    f"incoming=(order={order.id}, px={px}, qty={qty})"
                )
            return cached_fee, cached_curr

        _, incremental_fee, new_raw, new_charged = self._calc_incremental(order.id, qty)
        self._order_cumulative_raw[order.id] = new_raw
        self._order_cumulative_charged[order.id] = new_charged

        result_curr = self._currency if incremental_fee > Decimal(0) else None
        if fill_id is not None:
            self._committed_fills[fill_id] = (order.id, px, qty, incremental_fee, result_curr)
        return incremental_fee, result_curr

    def snapshot(
        self,
    ) -> tuple[
        dict[str, Decimal],
        dict[str, Decimal],
        dict[str, tuple[str, Decimal, Decimal, Decimal, str | None]],
    ]:
        """Returns an opaque snapshot of internal state for transactional rollback."""
        return (
            dict(self._order_cumulative_raw),
            dict(self._order_cumulative_charged),
            dict(self._committed_fills),
        )

    def restore(self, snapshot: Any) -> None:
        """Restores internal state from a previously captured snapshot."""
        if not isinstance(snapshot, tuple) or len(snapshot) != 3:
            raise TypeError("Invalid PerShareCommissionModel snapshot format")
        self._order_cumulative_raw = dict(snapshot[0])
        self._order_cumulative_charged = dict(snapshot[1])
        self._committed_fills = dict(snapshot[2])

    def reset(self) -> None:
        """Clears all internal cross-fill and order-level cumulative fee state."""
        self._order_cumulative_raw.clear()
        self._order_cumulative_charged.clear()
        self._committed_fills.clear()
        self._state_generation = 0
        self._active_sessions.clear()


class PercentageCommissionModel(_TransactionalCommissionMixin, CommissionModel):
    """Percentage of notional value commission model with order-level min/max caps.

    Fee = fill_price * fill_quantity * contract_size * percentage_rate.
    Requires an explicit currency. With charge_in_quote_currency, a fill with an instrument spec is
    charged in that spec's quote currency instead, since that is what its notional is measured in.

    Order-Level Semantics across Partial Fills:
    - min_per_order is assessed on the first accepted fill.
    - Subsequent partial fills are charged incrementally based on cumulative raw vs effective fees.
    - The cumulative fee charged across all partial fills never exceeds max_per_order.
    - Idempotent: re-committing the same fill_id does not charge additional fees.
    - Reusing committed fill_id with conflicting details raises CommissionConflictError.
    """

    def __init__(
        self,
        percentage_rate: Decimal | float | str,
        currency: str,
        min_per_order: Decimal | float | str | None = None,
        max_per_order: Decimal | float | str | None = None,
        *,
        charge_in_quote_currency: bool = False,
    ) -> None:
        rate = _to_decimal(percentage_rate, "percentage_rate")
        if rate < Decimal(0):
            raise InvalidModelConfigurationError(f"percentage_rate cannot be negative, got {rate}")

        curr = _normalize_currency(currency, "currency")

        min_fee: Decimal | None = None
        if min_per_order is not None:
            min_fee = _to_decimal(min_per_order, "min_per_order")
            if min_fee < Decimal(0):
                raise InvalidModelConfigurationError(
                    f"min_per_order cannot be negative, got {min_fee}"
                )

        max_fee: Decimal | None = None
        if max_per_order is not None:
            max_fee = _to_decimal(max_per_order, "max_per_order")
            if max_fee < Decimal(0):
                raise InvalidModelConfigurationError(
                    f"max_per_order cannot be negative, got {max_fee}"
                )
            if min_fee is not None and max_fee < min_fee:
                raise InvalidModelConfigurationError(
                    f"max_per_order ({max_fee}) cannot be less than min_per_order ({min_fee})"
                )

        self._percentage_rate = rate
        self._currency = curr
        self._charge_in_quote_currency = charge_in_quote_currency
        self._min_per_order = min_fee
        self._max_per_order = max_fee

        # Order tracking: order_id -> cumulative raw fee
        self._order_cumulative_raw: dict[str, Decimal] = {}
        # Order tracking: order_id -> cumulative fee charged
        self._order_cumulative_charged: dict[str, Decimal] = {}
        # Fill tracking: fill_id -> (order_id, fill_price, fill_quantity, contract_size, fee, currency)
        self._committed_fills: dict[
            str, tuple[str, Decimal, Decimal, Decimal, Decimal, str | None]
        ] = {}
        self._init_tx_state()

    @property
    def percentage_rate(self) -> Decimal:
        return self._percentage_rate

    @property
    def currency(self) -> str:
        return self._currency

    @property
    def min_per_order(self) -> Decimal | None:
        return self._min_per_order

    @property
    def max_per_order(self) -> Decimal | None:
        return self._max_per_order

    @staticmethod
    def _resolve_contract_size(spec: InstrumentSpecification | None) -> Decimal:
        """Resolves the effective contract size for notional calculation."""
        return (
            Decimal(str(spec.contract_size))
            if (spec is not None and spec.contract_size > 0)
            else Decimal(1)
        )

    def _fee_currency(self, spec: InstrumentSpecification | None) -> str:
        if self._charge_in_quote_currency and spec is not None:
            return spec.quote_currency.upper()
        return self._currency

    def _calc_incremental(
        self,
        order_id: str,
        fill_price: Decimal,
        fill_quantity: Decimal,
        spec: InstrumentSpecification | None,
        staged_prev_raw: Decimal | None = None,
        staged_prev_charged: Decimal | None = None,
    ) -> tuple[Decimal, Decimal, Decimal, Decimal]:
        contract_size = self._resolve_contract_size(spec)
        notional = fill_price * fill_quantity * contract_size
        raw_fill_fee = notional * self._percentage_rate

        prev_raw = (
            staged_prev_raw
            if staged_prev_raw is not None
            else self._order_cumulative_raw.get(order_id, Decimal(0))
        )
        new_raw = prev_raw + raw_fill_fee

        target_effective = new_raw
        if self._min_per_order is not None and target_effective < self._min_per_order:
            target_effective = self._min_per_order
        if self._max_per_order is not None and target_effective > self._max_per_order:
            target_effective = self._max_per_order

        prev_charged = (
            staged_prev_charged
            if staged_prev_charged is not None
            else self._order_cumulative_charged.get(order_id, Decimal(0))
        )
        incremental_fee = max(Decimal(0), target_effective - prev_charged)
        new_charged = prev_charged + incremental_fee
        return raw_fill_fee, incremental_fee, new_raw, new_charged

    def calculate_commission(
        self,
        order: OrderSnapshot,
        fill_price: Decimal,
        fill_quantity: Decimal,
        spec: InstrumentSpecification | None = None,
        fill_id: str | None = None,
        staged_prev_raw: Decimal | None = None,
        staged_prev_charged: Decimal | None = None,
        **kwargs: Any,
    ) -> tuple[Decimal, str | None]:
        """Calculates tentative commission without committing state."""
        px = _to_decimal(fill_price, "fill_price")
        qty = _to_decimal(fill_quantity, "fill_quantity")
        if px <= Decimal(0) or qty <= Decimal(0):
            raise ValueError("fill_price and fill_quantity must be strictly positive")

        contract_size = self._resolve_contract_size(spec)

        if fill_id is not None and fill_id in self._committed_fills:
            (
                cached_order_id,
                cached_px,
                cached_qty,
                cached_contract_size,
                cached_fee,
                cached_curr,
            ) = self._committed_fills[fill_id]
            if (
                cached_order_id != order.id
                or cached_px != px
                or cached_qty != qty
                or cached_contract_size != contract_size
            ):
                raise CommissionConflictError(
                    f"Conflicting fill details for committed fill_id '{fill_id}': "
                    f"existing=(order={cached_order_id}, px={cached_px}, qty={cached_qty}, contract_size={cached_contract_size}) vs "
                    f"incoming=(order={order.id}, px={px}, qty={qty}, contract_size={contract_size})"
                )
            return cached_fee, cached_curr

        _, incremental_fee, _, _ = self._calc_incremental(
            order.id, px, qty, spec, staged_prev_raw, staged_prev_charged
        )
        if incremental_fee == Decimal(0):
            return Decimal(0), None
        return incremental_fee, self._fee_currency(spec)

    def commit_commission(
        self,
        order: OrderSnapshot,
        fill_price: Decimal,
        fill_quantity: Decimal,
        spec: InstrumentSpecification | None = None,
        fill_id: str | None = None,
    ) -> tuple[Decimal, str | None]:
        """Commits commission state for an accepted fill. Idempotent across fill_id."""
        px = _to_decimal(fill_price, "fill_price")
        qty = _to_decimal(fill_quantity, "fill_quantity")
        if px <= Decimal(0) or qty <= Decimal(0):
            raise ValueError("fill_price and fill_quantity must be strictly positive")

        contract_size = self._resolve_contract_size(spec)

        if fill_id is not None and fill_id in self._committed_fills:
            (
                cached_order_id,
                cached_px,
                cached_qty,
                cached_contract_size,
                cached_fee,
                cached_curr,
            ) = self._committed_fills[fill_id]
            if (
                cached_order_id != order.id
                or cached_px != px
                or cached_qty != qty
                or cached_contract_size != contract_size
            ):
                raise CommissionConflictError(
                    f"Conflicting fill details for committed fill_id '{fill_id}': "
                    f"existing=(order={cached_order_id}, px={cached_px}, qty={cached_qty}, contract_size={cached_contract_size}) vs "
                    f"incoming=(order={order.id}, px={px}, qty={qty}, contract_size={contract_size})"
                )
            return cached_fee, cached_curr

        _, incremental_fee, new_raw, new_charged = self._calc_incremental(order.id, px, qty, spec)
        self._order_cumulative_raw[order.id] = new_raw
        self._order_cumulative_charged[order.id] = new_charged

        result_curr = self._fee_currency(spec) if incremental_fee > Decimal(0) else None
        if fill_id is not None:
            self._committed_fills[fill_id] = (
                order.id,
                px,
                qty,
                contract_size,
                incremental_fee,
                result_curr,
            )
        return incremental_fee, result_curr

    def snapshot(
        self,
    ) -> tuple[
        dict[str, Decimal],
        dict[str, Decimal],
        dict[str, tuple[str, Decimal, Decimal, Decimal, Decimal, str | None]],
    ]:
        """Returns an opaque snapshot of internal state for transactional rollback."""
        return (
            dict(self._order_cumulative_raw),
            dict(self._order_cumulative_charged),
            dict(self._committed_fills),
        )

    def restore(self, snapshot: Any) -> None:
        """Restores internal state from a previously captured snapshot."""
        if not isinstance(snapshot, tuple) or len(snapshot) != 3:
            raise TypeError("Invalid PercentageCommissionModel snapshot format")
        self._order_cumulative_raw = dict(snapshot[0])
        self._order_cumulative_charged = dict(snapshot[1])
        self._committed_fills = dict(snapshot[2])

    def reset(self) -> None:
        """Clears all internal cross-fill and order-level cumulative fee state."""
        self._order_cumulative_raw.clear()
        self._order_cumulative_charged.clear()
        self._committed_fills.clear()
        self._state_generation = 0
        self._active_sessions.clear()


class FixedPerOrderCommissionModel(_TransactionalCommissionMixin, CommissionModel):
    """Fixed once-per-order commission model.

    Charges a fixed flat commission on the FIRST accepted fill of an order.
    Subsequent partial fills for the same order_id incur zero additional commission.

    Does not mark an order as charged merely because calculation was attempted.
    State is committed exclusively via commit_commission().
    """

    def __init__(
        self,
        fixed_fee: Decimal | float | str,
        currency: str,
    ) -> None:
        fee = _to_decimal(fixed_fee, "fixed_fee")
        if fee < Decimal(0):
            raise InvalidModelConfigurationError(f"fixed_fee cannot be negative, got {fee}")

        curr = _normalize_currency(currency, "currency")
        self._fixed_fee = fee
        self._currency = curr
        self._charged_orders: set[str] = set()
        # fill_id -> (order_id, fill_price, fill_quantity, fee, currency)
        self._committed_fills: dict[str, tuple[str, Decimal, Decimal, Decimal, str | None]] = {}
        self._init_tx_state()

    @property
    def fixed_fee(self) -> Decimal:
        return self._fixed_fee

    @property
    def currency(self) -> str:
        return self._currency

    def calculate_commission(
        self,
        order: OrderSnapshot,
        fill_price: Decimal,
        fill_quantity: Decimal,
        spec: InstrumentSpecification | None = None,
        fill_id: str | None = None,
        staged_charged: bool | None = None,
        **kwargs: Any,
    ) -> tuple[Decimal, str | None]:
        """Calculates tentative commission without mutating charged order state."""
        px = _to_decimal(fill_price, "fill_price")
        qty = _to_decimal(fill_quantity, "fill_quantity")

        if fill_id is not None and fill_id in self._committed_fills:
            cached_order_id, cached_px, cached_qty, cached_fee, cached_curr = self._committed_fills[
                fill_id
            ]
            if cached_order_id != order.id or cached_px != px or cached_qty != qty:
                raise CommissionConflictError(
                    f"Conflicting fill details for committed fill_id '{fill_id}': "
                    f"existing=(order={cached_order_id}, px={cached_px}, qty={cached_qty}) vs "
                    f"incoming=(order={order.id}, px={px}, qty={qty})"
                )
            return cached_fee, cached_curr

        if self._fixed_fee == Decimal(0):
            return Decimal(0), None

        if (staged_charged is True) or (order.id in self._charged_orders):
            return Decimal(0), None

        return self._fixed_fee, self._currency

    def commit_commission(
        self,
        order: OrderSnapshot,
        fill_price: Decimal,
        fill_quantity: Decimal,
        spec: InstrumentSpecification | None = None,
        fill_id: str | None = None,
    ) -> tuple[Decimal, str | None]:
        """Commits commission state for an accepted fill. Idempotent across fill_id."""
        px = _to_decimal(fill_price, "fill_price")
        qty = _to_decimal(fill_quantity, "fill_quantity")

        if fill_id is not None and fill_id in self._committed_fills:
            cached_order_id, cached_px, cached_qty, cached_fee, cached_curr = self._committed_fills[
                fill_id
            ]
            if cached_order_id != order.id or cached_px != px or cached_qty != qty:
                raise CommissionConflictError(
                    f"Conflicting fill details for committed fill_id '{fill_id}': "
                    f"existing=(order={cached_order_id}, px={cached_px}, qty={cached_qty}) vs "
                    f"incoming=(order={order.id}, px={px}, qty={qty})"
                )
            return cached_fee, cached_curr

        fee, curr = self.calculate_commission(order, px, qty, spec, fill_id)
        if fee > Decimal(0):
            self._charged_orders.add(order.id)

        if fill_id is not None:
            self._committed_fills[fill_id] = (order.id, px, qty, fee, curr)
        return fee, curr

    def snapshot(
        self,
    ) -> tuple[set[str], dict[str, tuple[str, Decimal, Decimal, Decimal, str | None]]]:
        """Returns an opaque snapshot of internal state for transactional rollback."""
        return (set(self._charged_orders), dict(self._committed_fills))

    def restore(self, snapshot: Any) -> None:
        """Restores internal state from a previously captured snapshot."""
        if not isinstance(snapshot, tuple) or len(snapshot) != 2:
            raise TypeError("Invalid FixedPerOrderCommissionModel snapshot format")
        self._charged_orders = set(snapshot[0])
        self._committed_fills = dict(snapshot[1])

    def reset(self) -> None:
        """Clears the set of charged orders and committed fills."""
        self._charged_orders.clear()
        self._committed_fills.clear()
        self._state_generation = 0
        self._active_sessions.clear()
