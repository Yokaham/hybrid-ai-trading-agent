"""CCXT multi-exchange crypto broker adapter (sandbox/testnet by default)."""

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from hybrid_agent.core.constants import OrderSide, OrderStatus, OrderType
from hybrid_agent.core.models import (
    Bar,
    DataProvenance,
    DataSourceType,
    Order,
    Position,
    Timeframe,
    VolumeType,
)
from hybrid_agent.execution.base import BaseBroker


@dataclass(frozen=True)
class CCXTConfig:
    """Configuration for CCXT crypto exchange connections."""

    exchange_id: str = "bybit"  # must support attached SL/TP; Binance does not via CCXT
    api_key: str = ""
    secret: str = ""
    sandbox: bool = True
    quote_currency: str = "USDT"


def _client_order_id(order_id: str) -> str:
    """Make an ID exchanges accept (Bybit: letters, digits, - and _, max 36), keeping its suffix."""
    return re.sub(r"[^A-Za-z0-9_-]", "-", order_id)[-36:]


class CCXTBroker(BaseBroker):
    """Unified CCXT broker adapter for spot/perp crypto exchanges."""

    def __init__(self, config: CCXTConfig | None = None, *, client: Any | None = None) -> None:
        self.config = config or CCXTConfig()
        if not self.config.sandbox:
            raise RuntimeError(
                "SAFETY BLOCK: Live trading is disabled by policy. CCXTConfig.sandbox must be True."
            )
        self._exchange = client
        self._broker_order_ids: dict[str, str] = {}

    def _get_exchange(self) -> Any:
        if self._exchange is None:
            try:
                import ccxt
            except ImportError as exc:
                raise ImportError(
                    "ccxt package is required for CCXTBroker. Install with: pip install ccxt"
                ) from exc
            exchange_cls = getattr(ccxt, self.config.exchange_id)
            ex = exchange_cls(
                {
                    "apiKey": self.config.api_key,
                    "secret": self.config.secret,
                    "enableRateLimit": True,
                }
            )
            if self.config.sandbox and hasattr(ex, "set_sandbox_mode"):
                ex.set_sandbox_mode(True)
            self._exchange = ex
        return self._exchange

    def get_equity(self) -> float:
        ex = self._get_exchange()
        balance = ex.fetch_balance()
        total = balance.get("total", {})
        return float(total.get(self.config.quote_currency, 0.0))

    def get_positions(self) -> list[Position]:
        ex = self._get_exchange()
        if not hasattr(ex, "fetch_positions"):
            return []
        raw = ex.fetch_positions() or []
        positions: list[Position] = []
        for p in raw:
            contracts = float(p.get("contracts") or 0.0)
            if contracts <= 0.0:
                continue
            side = OrderSide.BUY if str(p.get("side", "long")).lower() == "long" else OrderSide.SELL
            positions.append(
                Position(
                    symbol=str(p["symbol"]),
                    side=side,
                    quantity=contracts,
                    average_entry_price=float(p.get("entryPrice") or 1.0),
                    current_price=float(p.get("markPrice") or p.get("entryPrice") or 1.0),
                    unrealized_pnl=float(p.get("unrealizedPnl") or 0.0),
                )
            )
        return positions

    def get_latest_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        count: int = 120,
    ) -> list[Bar]:
        ex = self._get_exchange()
        ohlcv = ex.fetch_ohlcv(symbol, timeframe=timeframe.value, limit=count)
        now = datetime.now(UTC)
        prov = DataProvenance(
            source_name=f"ccxt:{self.config.exchange_id}",
            source_type=DataSourceType.REAL_LIVE,
            retrieved_at=now,
            is_synthetic=False,
        )
        bars: list[Bar] = []
        for ts_ms, o, h, low_p, c, vol in ohlcv:
            start_dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC)
            bars.append(
                Bar(
                    symbol=symbol,
                    start_time=start_dt,
                    end_time=start_dt + timeframe.timedelta,
                    open=float(o),
                    high=float(max(h, o, c)),
                    low=float(min(low_p, o, c)),
                    close=float(c),
                    volume=max(0.0, float(vol)),
                    volume_type=VolumeType.REAL_TRADED,
                    timeframe=timeframe,
                    provenance=prov,
                )
            )
        return bars

    def _protective_params(self, ex: Any, order: Order) -> dict[str, Any]:
        """Build attached stop-loss/take-profit params, refusing if the exchange can't hold them."""
        params: dict[str, Any] = {}
        if order.stop_loss_price is not None:
            params["stopLoss"] = {"triggerPrice": float(order.stop_loss_price)}
        if order.take_profit_price is not None:
            params["takeProfit"] = {"triggerPrice": float(order.take_profit_price)}
        if not params:
            return params

        ex.load_markets()
        if not ex.feature_value(order.symbol, "createOrder", "attachedStopLossTakeProfit"):
            raise RuntimeError(
                f"SAFETY BLOCK: '{self.config.exchange_id}' cannot attach a stop-loss/take-profit "
                f"to {order.symbol} orders, so the position would be unprotected. Order not sent."
            )
        return params

    def submit_order(self, order: Order) -> Order:
        if order.id in self._broker_order_ids:
            return order.model_copy(deep=True)
        ex = self._get_exchange()
        side_str = "buy" if order.side == OrderSide.BUY else "sell"
        type_str = "limit" if order.order_type == OrderType.LIMIT else "market"
        resp = ex.create_order(
            symbol=order.symbol,
            type=type_str,
            side=side_str,
            amount=float(order.quantity),
            price=float(order.limit_price) if order.limit_price is not None else None,
            params={
                "clientOrderId": _client_order_id(order.id),
                **self._protective_params(ex, order),
            },
        )
        if isinstance(resp, dict) and resp.get("id"):
            self._broker_order_ids[order.id] = str(resp["id"])
        updated = order.model_copy(deep=True)
        now = datetime.now(UTC)
        if updated.status == OrderStatus.PENDING_RISK:
            updated.transition_to(OrderStatus.APPROVED, timestamp=now)
        updated.transition_to(OrderStatus.SUBMITTED, timestamp=now)
        if isinstance(resp, dict) and str(resp.get("status", "")).lower() == "closed":
            updated.transition_to(OrderStatus.FILLED, timestamp=now)
        return updated

    def cancel_order(self, order_id: str) -> bool:
        ex = self._get_exchange()
        broker_oid = self._broker_order_ids.get(order_id, order_id)
        ex.cancel_order(broker_oid)
        return True
