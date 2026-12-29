"""Local paper-trading broker backed by Portfolio, FillEngine, OrderManager, and PortfolioRiskTracker."""

from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from hybrid_agent.core.constants import OrderSide, OrderStatus, OrderType
from hybrid_agent.core.models import (
    Bar,
    InstrumentSpecification,
    Order,
    Position,
    Timeframe,
)
from hybrid_agent.data.base import HistoricalMarketDataProvider, lookback_start
from hybrid_agent.execution.backtest.bracket import Bracket, BracketOrderRole, BracketStatus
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
    FXRateObservation,
    LedgerEntry,
    LedgerEntryType,
    Portfolio,
)
from hybrid_agent.execution.backtest.portfolio.positions import _PositionRecord
from hybrid_agent.execution.backtest.risk_tracker import (
    OrderReservationRecord,
    PortfolioRiskTracker,
)
from hybrid_agent.execution.backtest.slippage import FixedSlippageModel, ZeroSlippageModel
from hybrid_agent.execution.backtest.spread import SyntheticBarSpreadModel
from hybrid_agent.execution.backtest.state import FillRecord
from hybrid_agent.execution.base import BaseBroker
from hybrid_agent.execution.fx import FX_MAX_AGE, MarketFXConverter, own_price_rates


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

        self.converter = MarketFXConverter(
            self.account_currency, self._fetch_fx_bars if data_provider is not None else None
        )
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
            PercentageCommissionModel(
                commission_rate, self.account_currency, charge_in_quote_currency=True
            )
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
        self._open_trade_meta: dict[str, dict[str, Any]] = {}
        self._closed_trades: list[dict[str, Any]] = []

    def get_equity(self) -> float:
        return float(self.portfolio.get_total_equity(as_of=datetime.now(UTC)))

    def _fetch_fx_bars(self, pair: str, as_of: datetime) -> Sequence[Bar]:
        assert self.data_provider is not None
        now = datetime.now(UTC)
        bars = self.data_provider.get_historical_bars(
            pair, Timeframe.H1, as_of - FX_MAX_AGE, max(as_of, now)
        )
        return [b for b in bars if b.end_time <= now]

    def to_account_currency(self, amount: Decimal, currency: str) -> Decimal:
        """Value an amount in the account currency at the current exchange rate."""
        return self.converter.convert(
            amount, currency, self.account_currency, datetime.now(UTC)
        ).converted_amount

    def get_cash_balance(self, currency: str | None = None) -> float:
        """Return one currency's balance, or all cash valued in the account currency."""
        if currency is not None:
            return float(self.portfolio.cashbook.get_balance(currency))
        balances = self.portfolio.cashbook.get_all_balances()
        return float(
            sum((self.to_account_currency(v, c) for c, v in balances.items() if v), Decimal(0))
        )

    def get_positions(self) -> list[Position]:
        """Return open positions with unrealized P&L in the account currency, as real brokers do."""
        positions = self.portfolio.positions.get_open_positions()
        currencies = {
            r.symbol: r.profit_currency for r in self.portfolio.positions.get_open_records()
        }
        return [
            p
            if currencies[p.symbol].upper() == self.account_currency
            else p.model_copy(
                update={
                    "unrealized_pnl": float(
                        self.to_account_currency(
                            Decimal(str(p.unrealized_pnl)), currencies[p.symbol]
                        )
                    )
                }
            )
            for p in positions
        ]

    def get_closed_trades(self) -> list[dict[str, Any]]:
        """Return individually completed trade records with symbol and realized PnL."""
        return list(self._closed_trades)

    def get_latest_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        count: int = 120,
    ) -> list[Bar]:
        if self.data_provider is None:
            return []
        end = datetime.now(UTC)
        start = lookback_start(end, timeframe, max(count + 10, 60))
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
        if sym in self.specs:
            self.converter.record(own_price_rates([bar], self.specs[sym], self.account_currency))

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
                prev_pos = self.portfolio.positions.get_position(sym)
                prev_cum_curr = self.portfolio.positions.get_cumulative_realized_pnl(
                    spec.profit_currency
                )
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

                # Trade-level attribution per symbol (entry, add, partial exit, close, reversal, fees)
                new_cum_curr = self.portfolio.positions.get_cumulative_realized_pnl(
                    spec.profit_currency
                )
                realized_delta_dec = new_cum_curr - prev_cum_curr
                if realized_delta_dec != Decimal(0):
                    if spec.profit_currency.upper() != self.account_currency:
                        conv = self.portfolio.currency_converter.convert(
                            amount=realized_delta_dec,
                            from_currency=spec.profit_currency,
                            to_currency=self.account_currency,
                            as_of=bar.end_time,
                        )
                        gross_delta = float(conv.converted_amount)
                    else:
                        gross_delta = float(realized_delta_dec)
                else:
                    gross_delta = 0.0

                fee_dec = cand.fill_record.fee
                if fee_dec > Decimal(0) and curr and curr.upper() != self.account_currency:
                    fee_conv = self.portfolio.currency_converter.convert(
                        amount=fee_dec,
                        from_currency=curr,
                        to_currency=self.account_currency,
                        as_of=bar.end_time,
                    )
                    fee_acct = float(fee_conv.converted_amount)
                else:
                    fee_acct = float(fee_dec)

                fill_qty = float(cand.fill_record.fill_quantity)
                fill_px = float(cand.fill_record.fill_price)
                new_pos = self.portfolio.positions.get_position(sym)

                if prev_pos is None or prev_pos.quantity == 0.0:
                    # Opening new position
                    if new_pos is not None and new_pos.quantity > 0.0:
                        self._open_trade_meta[sym] = {
                            "side": new_pos.side.value,
                            "entry_price": new_pos.average_entry_price,
                            "entry_time": bar.end_time.isoformat(),
                            "max_qty": new_pos.quantity,
                            "gross_pnl": 0.0,
                            "commission": fee_acct,
                        }
                elif new_pos is not None and new_pos.side == prev_pos.side:
                    meta = self._open_trade_meta.setdefault(
                        sym,
                        {
                            "side": prev_pos.side.value,
                            "entry_price": prev_pos.average_entry_price,
                            "entry_time": bar.end_time.isoformat(),
                            "max_qty": prev_pos.quantity,
                            "gross_pnl": 0.0,
                            "commission": 0.0,
                        },
                    )
                    if new_pos.quantity > prev_pos.quantity:
                        # Adding to existing position
                        meta["entry_price"] = new_pos.average_entry_price
                        meta["max_qty"] = float(meta["max_qty"]) + fill_qty
                        meta["commission"] = float(meta["commission"]) + fee_acct
                    else:
                        # Partial close
                        meta["gross_pnl"] = float(meta["gross_pnl"]) + gross_delta
                        meta["commission"] = float(meta["commission"]) + fee_acct
                elif new_pos is None or new_pos.quantity == 0.0:
                    # Full close
                    meta = self._open_trade_meta.pop(sym, {}) or {
                        "side": prev_pos.side.value,
                        "entry_price": prev_pos.average_entry_price,
                        "entry_time": bar.end_time.isoformat(),
                        "max_qty": prev_pos.quantity,
                        "gross_pnl": 0.0,
                        "commission": 0.0,
                    }
                    total_gross = float(meta["gross_pnl"]) + gross_delta
                    total_comm = float(meta["commission"]) + fee_acct
                    self._closed_trades.append(
                        {
                            "symbol": sym,
                            "side": meta["side"],
                            "quantity": float(meta["max_qty"]),
                            "entry_price": float(meta["entry_price"]),
                            "exit_price": fill_px,
                            "entry_time": meta["entry_time"],
                            "exit_time": bar.end_time.isoformat(),
                            "gross_pnl": total_gross,
                            "commission": total_comm,
                            "pnl": total_gross - total_comm,
                            "closed_at": bar.end_time.isoformat(),
                        }
                    )
                else:
                    # Reversal: prev_pos closed AND new_pos opened in opposite direction
                    close_frac = min(1.0, prev_pos.quantity / fill_qty) if fill_qty > 0 else 1.0
                    close_fee = fee_acct * close_frac
                    open_fee = fee_acct * (1.0 - close_frac)
                    meta = self._open_trade_meta.pop(sym, {}) or {
                        "side": prev_pos.side.value,
                        "entry_price": prev_pos.average_entry_price,
                        "entry_time": bar.end_time.isoformat(),
                        "max_qty": prev_pos.quantity,
                        "gross_pnl": 0.0,
                        "commission": 0.0,
                    }
                    total_gross = float(meta["gross_pnl"]) + gross_delta
                    total_comm = float(meta["commission"]) + close_fee
                    self._closed_trades.append(
                        {
                            "symbol": sym,
                            "side": meta["side"],
                            "quantity": float(meta["max_qty"]),
                            "entry_price": float(meta["entry_price"]),
                            "exit_price": fill_px,
                            "entry_time": meta["entry_time"],
                            "exit_time": bar.end_time.isoformat(),
                            "gross_pnl": total_gross,
                            "commission": total_comm,
                            "pnl": total_gross - total_comm,
                            "closed_at": bar.end_time.isoformat(),
                        }
                    )
                    self._open_trade_meta[sym] = {
                        "side": new_pos.side.value,
                        "entry_price": new_pos.average_entry_price,
                        "entry_time": bar.end_time.isoformat(),
                        "max_qty": new_pos.quantity,
                        "gross_pnl": 0.0,
                        "commission": open_fee,
                    }

        self.portfolio.update_market_price(sym, bar.close, bar.end_time)
        return fills_applied

    def snapshot_paper_state(self) -> dict[str, Any]:
        """Serialize full PaperBroker state for atomic crash recovery."""
        p_snap = self.portfolio.snapshot_state()
        om_snap = self.order_manager.snapshot_state()
        rt_snap = self.risk_tracker.snapshot_state()
        return {
            "bar_counter": self._bar_counter,
            "processed_bars": [[s, ts.isoformat()] for s, ts in sorted(self._processed_bars)],
            "latest_prices": {s: str(px) for s, px in self._latest_prices.items()},
            "open_trade_meta": dict(self._open_trade_meta),
            "closed_trades": list(self._closed_trades),
            "fill_engine_counts": dict(self.fill_engine._event_fill_counts),
            "om_seq_counter": om_snap.seq_counter,
            "om_fill_to_order_id": dict(om_snap.fill_to_order_id),
            "om_last_fill_time": (
                om_snap.last_fill_time.isoformat() if om_snap.last_fill_time else None
            ),
            "om_last_processing_time": (
                om_snap.last_processing_time.isoformat() if om_snap.last_processing_time else None
            ),
            "om_order_to_bracket_id": dict(om_snap.order_to_bracket_id),
            "om_order_roles": {k: v.value for k, v in om_snap.order_roles.items()},
            "om_brackets": [
                {
                    "bracket_id": b.bracket_id,
                    "parent_order_id": b.parent_order_id,
                    "symbol": b.symbol,
                    "entry_side": b.entry_side.value,
                    "allocated_quantity": str(b.allocated_quantity),
                    "closed_quantity": str(b.closed_quantity),
                    "stop_loss_price": b.stop_loss_price,
                    "take_profit_price": b.take_profit_price,
                    "active_stop_loss_order_id": b.active_stop_loss_order_id,
                    "active_take_profit_order_id": b.active_take_profit_order_id,
                    "stop_loss_order_ids": list(b.stop_loss_order_ids),
                    "take_profit_order_ids": list(b.take_profit_order_ids),
                    "status": b.status.value,
                    "has_exposure_breach": b.has_exposure_breach,
                    "breach_details": b.breach_details,
                    "created_at": b.created_at.isoformat(),
                    "updated_at": b.updated_at.isoformat(),
                }
                for b in om_snap.brackets.values()
            ],
            "fx_rates": [
                {
                    "base": o.base_currency,
                    "quote": o.quote_currency,
                    "rate": str(o.rate),
                    "timestamp": o.timestamp.isoformat(),
                }
                for o in self.converter.latest_rates()
            ],
            "cashbook_balances": {c: str(v) for c, v in p_snap.cashbook_balances.items()},
            "cumulative_realized_pnl": {
                c: str(v) for c, v in p_snap.cumulative_realized_pnl.items()
            },
            "positions": {
                sym: {
                    "symbol": ps.symbol,
                    "side": ps.side.value,
                    "quantity": str(ps.quantity),
                    "average_entry_price": str(ps.average_entry_price),
                    "current_price": str(ps.current_price),
                    "accounting_classification": ps.accounting_classification.value,
                    "contract_size": str(ps.contract_size),
                    "quote_currency": ps.quote_currency,
                    "profit_currency": ps.profit_currency,
                    "last_updated": ps.last_updated.isoformat() if ps.last_updated else None,
                    "realized_pnl": str(ps.realized_pnl),
                }
                for sym, ps in p_snap.positions.items()
            },
            "ledger_entries": [
                {
                    "sequence_id": e.sequence_id,
                    "timestamp": e.timestamp.isoformat(),
                    "entry_type": e.entry_type.value,
                    "currency": e.currency,
                    "amount": str(e.amount),
                    "reference_id": e.reference_id,
                    "affects_cash": e.affects_cash,
                    "description": e.description,
                }
                for e in self.portfolio.ledger.get_entries()
            ],
            "active_orders": [
                {
                    "id": osnap.order.id,
                    "symbol": osnap.order.symbol,
                    "side": osnap.order.side.value,
                    "order_type": osnap.order.order_type.value,
                    "quantity": osnap.order.quantity,
                    "limit_price": osnap.order.limit_price,
                    "stop_loss_price": osnap.order.stop_loss_price,
                    "take_profit_price": osnap.order.take_profit_price,
                    "status": osnap.order.status.value,
                    "created_at": osnap.order.created_at.isoformat(),
                    "updated_at": osnap.order.updated_at.isoformat(),
                    "submission_time": osnap.submission_time.isoformat(),
                    "fills": [
                        {
                            "fill_id": f.fill_id,
                            "order_id": f.order_id,
                            "symbol": f.symbol,
                            "side": f.side.value,
                            "fill_price": str(f.fill_price),
                            "fill_quantity": str(f.fill_quantity),
                            "timestamp": f.timestamp.isoformat(),
                            "fee": str(f.fee),
                            "commission_currency": f.commission_currency,
                            "slippage": str(f.slippage),
                        }
                        for f in osnap.fills
                    ],
                }
                for osnap in om_snap.orders.values()
                if not osnap.is_terminal
            ],
            "risk_reservations": [
                {
                    "reservation_id": r.reservation_id,
                    "order_id": r.order_id,
                    "symbol": r.symbol,
                    "side": r.side.value,
                    "accounting_classification": r.accounting_classification.value,
                    "is_reduce_only": r.is_reduce_only,
                    "reserved_quantity": str(r.reserved_quantity),
                    "contract_size": str(r.contract_size),
                    "max_price_cap": str(r.max_price_cap) if r.max_price_cap is not None else None,
                    "reserved_principal": str(r.reserved_principal),
                    "reserved_fee": str(r.reserved_fee),
                    "fee_currency": r.fee_currency,
                    "bracket_id": r.bracket_id,
                    "monetary_risk": str(r.monetary_risk),
                }
                for r in rt_snap.reservations.values()
            ],
        }

    def restore_paper_state(self, state: dict[str, Any]) -> None:
        """Restore PaperBroker cash, positions, ledger, orders, and risk reservations."""
        self._bar_counter = int(state.get("bar_counter", 0))
        self._processed_bars = {
            (str(s), datetime.fromisoformat(str(ts)))
            for s, ts in (state.get("processed_bars") or [])
        }
        self._latest_prices = {
            str(s): Decimal(str(px)) for s, px in (state.get("latest_prices") or {}).items()
        }
        self._open_trade_meta = {
            str(s): dict(v) for s, v in (state.get("open_trade_meta") or {}).items()
        }
        self._closed_trades = list(state.get("closed_trades") or [])
        self.fill_engine.reset()
        self.fill_engine._event_fill_counts = {
            str(k): int(v) for k, v in (state.get("fill_engine_counts") or {}).items()
        }

        self.converter.record(
            [
                FXRateObservation(
                    r["base"],
                    r["quote"],
                    Decimal(r["rate"]),
                    datetime.fromisoformat(r["timestamp"]),
                )
                for r in state.get("fx_rates") or []
            ]
        )

        # Restore Portfolio
        self.portfolio.cashbook._balances = {
            str(c): Decimal(str(v)) for c, v in (state.get("cashbook_balances") or {}).items()
        }
        self.portfolio.positions._cumulative_realized_pnl = {
            str(c): Decimal(str(v)) for c, v in (state.get("cumulative_realized_pnl") or {}).items()
        }
        self.portfolio.positions._positions = {
            sym: _PositionRecord(
                symbol=p["symbol"],
                side=OrderSide(p["side"]),
                quantity=Decimal(p["quantity"]),
                average_entry_price=Decimal(p["average_entry_price"]),
                current_price=Decimal(p["current_price"]),
                accounting_classification=AccountingClassification(p["accounting_classification"]),
                contract_size=Decimal(p["contract_size"]),
                quote_currency=p["quote_currency"],
                profit_currency=p["profit_currency"],
                last_updated=(
                    datetime.fromisoformat(p["last_updated"]) if p["last_updated"] else None
                ),
                realized_pnl=Decimal(p["realized_pnl"]),
            )
            for sym, p in (state.get("positions") or {}).items()
        }
        restored_entries = [
            LedgerEntry(
                sequence_id=int(e["sequence_id"]),
                timestamp=datetime.fromisoformat(e["timestamp"]),
                entry_type=LedgerEntryType(e["entry_type"]),
                currency=e["currency"],
                amount=Decimal(e["amount"]),
                reference_id=e.get("reference_id"),
                affects_cash=bool(e.get("affects_cash", True)),
                description=e.get("description"),
            )
            for e in (state.get("ledger_entries") or [])
        ]
        self.portfolio.ledger._entries = restored_entries
        self.portfolio.ledger._next_sequence_id = (
            (restored_entries[-1].sequence_id + 1) if restored_entries else 1
        )

        # Restore active orders & risk reservations
        self.order_manager.reset()
        for o in state.get("active_orders") or []:
            ord_obj = Order(
                id=o["id"],
                symbol=o["symbol"],
                side=OrderSide(o["side"]),
                order_type=OrderType(o["order_type"]),
                quantity=float(o["quantity"]),
                limit_price=o.get("limit_price"),
                stop_loss_price=o.get("stop_loss_price"),
                take_profit_price=o.get("take_profit_price"),
                status=OrderStatus(o["status"]),
                created_at=datetime.fromisoformat(o["created_at"]),
                updated_at=datetime.fromisoformat(o["updated_at"]),
            )
            sub_ts = datetime.fromisoformat(o["submission_time"])
            spec = self.specs.get(ord_obj.symbol.upper())
            if spec is not None:
                self.order_manager.register_instrument(spec)
            self.order_manager.register_order(
                OrderSubmittedEvent(timestamp=sub_ts, order=ord_obj, submission_time=sub_ts),
                instrument_spec=spec,
            )
            for f in o.get("fills") or []:
                self.order_manager.record_fill(
                    FillRecord(
                        fill_id=f["fill_id"],
                        order_id=f["order_id"],
                        symbol=f["symbol"],
                        side=OrderSide(f["side"]),
                        fill_price=Decimal(f["fill_price"]),
                        fill_quantity=Decimal(f["fill_quantity"]),
                        timestamp=datetime.fromisoformat(f["timestamp"]),
                        fee=Decimal(f["fee"]),
                        commission_currency=f.get("commission_currency"),
                        slippage=Decimal(f["slippage"]),
                    )
                )

        if "om_seq_counter" in state:
            self.order_manager._seq_counter = int(state["om_seq_counter"])
        if state.get("om_last_fill_time"):
            self.order_manager._last_fill_time = datetime.fromisoformat(
                str(state["om_last_fill_time"])
            )
        if state.get("om_last_processing_time"):
            self.order_manager._last_processing_time = datetime.fromisoformat(
                str(state["om_last_processing_time"])
            )
        for fid, oid in (state.get("om_fill_to_order_id") or {}).items():
            self.order_manager._fill_to_order_id[str(fid)] = str(oid)
        for oid, bid in (state.get("om_order_to_bracket_id") or {}).items():
            self.order_manager._order_to_bracket_id[str(oid)] = str(bid)
        for oid, role in (state.get("om_order_roles") or {}).items():
            self.order_manager._order_roles[str(oid)] = BracketOrderRole(str(role))
        for b in state.get("om_brackets") or []:
            br = Bracket(
                bracket_id=b["bracket_id"],
                parent_order_id=b["parent_order_id"],
                symbol=b["symbol"],
                entry_side=OrderSide(b["entry_side"]),
                stop_loss_price=float(b["stop_loss_price"]),
                take_profit_price=float(b["take_profit_price"]),
                created_at=datetime.fromisoformat(b["created_at"]),
            )
            br.allocated_quantity = Decimal(b["allocated_quantity"])
            br.closed_quantity = Decimal(b["closed_quantity"])
            br.active_stop_loss_order_id = b.get("active_stop_loss_order_id")
            br.active_take_profit_order_id = b.get("active_take_profit_order_id")
            br.stop_loss_order_ids = list(b.get("stop_loss_order_ids") or [])
            br.take_profit_order_ids = list(b.get("take_profit_order_ids") or [])
            br.status = BracketStatus(b["status"])
            br.has_exposure_breach = bool(b.get("has_exposure_breach", False))
            br.breach_details = b.get("breach_details")
            br.updated_at = datetime.fromisoformat(b["updated_at"])
            self.order_manager._brackets[br.bracket_id] = br
            if br.bracket_id not in self.order_manager._bracket_sequence:
                self.order_manager._bracket_sequence.append(br.bracket_id)

        self.risk_tracker.reset()
        for r in state.get("risk_reservations") or []:
            self.risk_tracker._reservations[r["order_id"]] = OrderReservationRecord(
                reservation_id=r["reservation_id"],
                order_id=r["order_id"],
                symbol=r["symbol"],
                side=OrderSide(r["side"]),
                accounting_classification=AccountingClassification(r["accounting_classification"]),
                is_reduce_only=bool(r["is_reduce_only"]),
                reserved_quantity=Decimal(r["reserved_quantity"]),
                contract_size=Decimal(r["contract_size"]),
                max_price_cap=(
                    Decimal(r["max_price_cap"]) if r["max_price_cap"] is not None else None
                ),
                reserved_principal=Decimal(r["reserved_principal"]),
                reserved_fee=Decimal(r["reserved_fee"]),
                fee_currency=r.get("fee_currency"),
                bracket_id=r.get("bracket_id"),
                monetary_risk=Decimal(r.get("monetary_risk", "0")),
            )
