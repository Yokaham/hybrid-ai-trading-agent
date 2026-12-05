"""Alpaca Markets REST broker adapter (Paper trading by default, cross-platform)."""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, ClassVar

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
class AlpacaConfig:
    """Configuration for Alpaca Markets REST API (paper-api by default)."""

    api_key: str = ""
    api_secret: str = ""
    paper: bool = True
    data_url: str = "https://data.alpaca.markets"

    @property
    def trading_url(self) -> str:
        return "https://paper-api.alpaca.markets" if self.paper else "https://api.alpaca.markets"


class AlpacaBroker(BaseBroker):
    """Cross-platform Alpaca broker for US Stocks & Crypto (zero external SDK required)."""

    _TF_MAP: ClassVar[dict[Timeframe, str]] = {
        Timeframe.M1: "1Min",
        Timeframe.M5: "5Min",
        Timeframe.M15: "15Min",
        Timeframe.H1: "1Hour",
        Timeframe.H4: "4Hour",
        Timeframe.D1: "1Day",
        Timeframe.W1: "1Week",
    }

    def __init__(self, config: AlpacaConfig) -> None:
        if not config.api_key or not config.api_secret:
            raise ValueError("AlpacaBroker requires both api_key and api_secret")
        if not config.paper:
            raise RuntimeError(
                "SAFETY BLOCK: Live trading is disabled by policy. AlpacaConfig.paper must be True."
            )
        self.config = config
        self._broker_order_ids: dict[str, str] = {}

    def _request(
        self,
        base_url: str,
        path: str,
        *,
        method: str = "GET",
        payload: dict[str, Any] | None = None,
        retries: int = 2,
    ) -> Any:
        url = f"{base_url.rstrip('/')}{path}"
        headers = {
            "APCA-API-KEY-ID": self.config.api_key,
            "APCA-API-SECRET-KEY": self.config.api_secret,
            "Content-Type": "application/json",
        }
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            try:
                req = urllib.request.Request(url, data=data, headers=headers, method=method)
                with urllib.request.urlopen(req, timeout=15.0) as resp:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw) if raw else {}
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt < retries:
                    time.sleep(0.1 * (2**attempt))
        raise ConnectionError(f"Alpaca request failed after {retries + 1} attempts: {last_exc}")

    def get_equity(self) -> float:
        acct = self._request(self.config.trading_url, "/v2/account")
        return float(acct["equity"])

    def get_positions(self) -> list[Position]:
        raw_positions = self._request(self.config.trading_url, "/v2/positions") or []
        positions: list[Position] = []
        for p in raw_positions:
            qty = abs(float(p.get("qty") or 0.0))
            if qty <= 0.0:
                continue
            side = OrderSide.BUY if str(p.get("side", "long")).lower() == "long" else OrderSide.SELL
            positions.append(
                Position(
                    symbol=str(p["symbol"]),
                    side=side,
                    quantity=qty,
                    average_entry_price=float(p.get("avg_entry_price") or 1.0),
                    current_price=float(p.get("current_price") or p.get("avg_entry_price") or 1.0),
                    unrealized_pnl=float(p.get("unrealized_pl") or 0.0),
                )
            )
        return positions

    def get_latest_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        count: int = 120,
    ) -> list[Bar]:
        tf_str = self._TF_MAP.get(timeframe)
        if tf_str is None:
            raise ValueError(f"Unsupported timeframe for Alpaca: {timeframe}")
        end = datetime.now(UTC)
        start = end - timeframe.timedelta * max(count + 20, 80)
        qs = urllib.parse.urlencode(
            {
                "timeframe": tf_str,
                "start": start.isoformat(),
                "end": end.isoformat(),
                "limit": count,
            }
        )
        res = self._request(self.config.data_url, f"/v2/stocks/{symbol.upper()}/bars?{qs}")
        raw_bars = res.get("bars") or []
        prov = DataProvenance(
            source_name="alpaca",
            source_type=DataSourceType.REAL_LIVE,
            retrieved_at=end,
            is_synthetic=False,
        )
        bars: list[Bar] = []
        for row in raw_bars[-count:]:
            start_dt = datetime.fromisoformat(str(row["t"]))
            o, h, low_p, c = float(row["o"]), float(row["h"]), float(row["l"]), float(row["c"])
            bars.append(
                Bar(
                    symbol=symbol.upper(),
                    start_time=start_dt,
                    end_time=start_dt + timeframe.timedelta,
                    open=o,
                    high=max(h, o, c),
                    low=min(low_p, o, c),
                    close=c,
                    volume=max(0.0, float(row.get("v") or 0.0)),
                    volume_type=VolumeType.REAL_TRADED,
                    timeframe=timeframe,
                    provenance=prov,
                )
            )
        return bars

    def submit_order(self, order: Order) -> Order:
        if order.id in self._broker_order_ids:
            return order.model_copy(deep=True)
        payload: dict[str, Any] = {
            "symbol": order.symbol.upper(),
            "qty": str(order.quantity),
            "side": "buy" if order.side == OrderSide.BUY else "sell",
            "type": "limit" if order.order_type == OrderType.LIMIT else "market",
            "time_in_force": "gtc",
            "client_order_id": order.id,
        }
        if order.limit_price is not None:
            payload["limit_price"] = str(order.limit_price)
        if order.stop_loss_price is not None and order.take_profit_price is not None:
            payload["order_class"] = "bracket"
            payload["take_profit"] = {"limit_price": str(order.take_profit_price)}
            payload["stop_loss"] = {"stop_price": str(order.stop_loss_price)}

        resp = self._request(self.config.trading_url, "/v2/orders", method="POST", payload=payload)
        if isinstance(resp, dict) and resp.get("id"):
            self._broker_order_ids[order.id] = str(resp["id"])
        updated = order.model_copy(deep=True)
        now = datetime.now(UTC)
        if updated.status == OrderStatus.PENDING_RISK:
            updated.transition_to(OrderStatus.APPROVED, timestamp=now)
        updated.transition_to(OrderStatus.SUBMITTED, timestamp=now)
        if isinstance(resp, dict) and str(resp.get("status", "")).lower() == "filled":
            updated.transition_to(OrderStatus.FILLED, timestamp=now)
        return updated

    def sync_order_status(self, order_id: str) -> dict[str, Any]:
        broker_oid = self._broker_order_ids.get(order_id, order_id)
        res = self._request(self.config.trading_url, f"/v2/orders/{broker_oid}")
        return dict(res) if isinstance(res, dict) else {}

    def cancel_order(self, order_id: str) -> bool:
        broker_oid = self._broker_order_ids.get(order_id, order_id)
        self._request(self.config.trading_url, f"/v2/orders/{broker_oid}", method="DELETE")
        return True
