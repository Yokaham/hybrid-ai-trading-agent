"""MetaTrader 5 broker adapter for XM demo/competition accounts and CFD markets."""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, ClassVar

from hybrid_agent.core.constants import OrderSide, OrderStatus, OrderType
from hybrid_agent.core.models import (
    Bar,
    DataProvenance,
    DataSourceType,
    InstrumentSpecification,
    Order,
    Position,
    Timeframe,
    VolumeType,
)
from hybrid_agent.execution.base import BaseBroker


@dataclass(frozen=True)
class MT5Config:
    """Connection and safety configuration for MetaTrader 5 (e.g. XM Demo/Competition)."""

    login: int | None = None
    password: str | None = None
    server: str | None = None
    terminal_path: str | None = None
    magic_number: int = 35001
    deviation_points: int = 20
    require_demo_account: bool = True


class MT5Broker(BaseBroker):
    """MetaTrader 5 adapter supporting Forex, Gold, Indices, and Stock/Crypto CFDs on XM."""

    _TIMEFRAME_ATTRS: ClassVar[dict[Timeframe, str]] = {
        Timeframe.M1: "TIMEFRAME_M1",
        Timeframe.M5: "TIMEFRAME_M5",
        Timeframe.M15: "TIMEFRAME_M15",
        Timeframe.H1: "TIMEFRAME_H1",
        Timeframe.H4: "TIMEFRAME_H4",
        Timeframe.D1: "TIMEFRAME_D1",
        Timeframe.W1: "TIMEFRAME_W1",
    }

    def __init__(self, config: MT5Config | None = None, *, client: Any | None = None) -> None:
        self.config = config or MT5Config()
        self._mt5 = client
        self._connected = False
        self._broker_order_ids: dict[str, str] = {}
        self._last_fill_details: dict[str, tuple[float, float]] = {}

    def _get_client(self) -> Any:
        if self._mt5 is None:
            try:
                import MetaTrader5 as mt5
            except ImportError as exc:
                raise ImportError(
                    "MetaTrader5 package is required for MT5Broker. "
                    "Install on Windows with: pip install MetaTrader5"
                ) from exc
            self._mt5 = mt5
        return self._mt5

    def connect(self) -> None:
        """Initialize connection to the local MT5 terminal and enforce demo safety check."""
        mt5 = self._get_client()
        init_kwargs: dict[str, Any] = {}
        if self.config.terminal_path:
            init_kwargs["path"] = self.config.terminal_path
        if self.config.login is not None:
            init_kwargs["login"] = self.config.login
        if self.config.password is not None:
            init_kwargs["password"] = self.config.password
        if self.config.server is not None:
            init_kwargs["server"] = self.config.server

        if not mt5.initialize(**init_kwargs):
            raise ConnectionError(f"MT5 initialize failed: {mt5.last_error()}")

        info = mt5.account_info()
        if info is None:
            mt5.shutdown()
            raise ConnectionError(f"Unable to read MT5 account_info: {mt5.last_error()}")

        # Safety guard: MT5 ACCOUNT_TRADE_MODE_DEMO == 0
        demo_mode = getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0)
        if self.config.require_demo_account and info.trade_mode != demo_mode:
            mt5.shutdown()
            raise RuntimeError(
                f"SAFETY BLOCK: MT5 account {info.login} is not a DEMO/competition account "
                f"(trade_mode={info.trade_mode}). Set require_demo_account=False only if intentional."
            )

        self._connected = True

    def disconnect(self) -> None:
        """Cleanly shut down MT5 terminal connection."""
        if self._mt5 is not None and self._connected:
            self._mt5.shutdown()
            self._connected = False

    def get_equity(self) -> float:
        mt5 = self._get_client()
        info = mt5.account_info()
        if info is None:
            raise ConnectionError(f"MT5 account_info failed: {mt5.last_error()}")
        return float(info.equity)

    def get_positions(self) -> list[Position]:
        mt5 = self._get_client()
        raw_positions = mt5.positions_get() or []
        buy_type = getattr(mt5, "POSITION_TYPE_BUY", 0)
        positions: list[Position] = []
        for p in raw_positions:
            side = OrderSide.BUY if p.type == buy_type else OrderSide.SELL
            sl = float(p.sl) if getattr(p, "sl", 0.0) > 0.0 else None
            positions.append(
                Position(
                    symbol=str(p.symbol),
                    side=side,
                    quantity=float(p.volume),
                    average_entry_price=float(p.price_open),
                    current_price=float(p.price_current),
                    contract_size=1.0,
                    stop_loss_price=sl,
                    unrealized_pnl=float(p.profit),
                )
            )
        return positions

    def get_instrument_spec(self, symbol: str) -> InstrumentSpecification:
        """Fetch live contract specification directly from XM/MT5 symbol metadata."""
        mt5 = self._get_client()
        mt5.symbol_select(symbol, True)
        s = mt5.symbol_info(symbol)
        if s is None:
            raise ValueError(f"MT5 symbol_info unavailable for '{symbol}': {mt5.last_error()}")

        tick_size = float(getattr(s, "trade_tick_size", 0.0) or getattr(s, "point", 0.0001))
        contract_size = float(getattr(s, "trade_contract_size", 1.0) or 1.0)
        min_vol = float(getattr(s, "volume_min", 0.01) or 0.01)
        vol_step = float(getattr(s, "volume_step", 0.01) or 0.01)
        digits = int(getattr(s, "digits", 2))
        profit_ccy = str(getattr(s, "currency_profit", "USD") or "USD")[:5]
        base_ccy = str(getattr(s, "currency_base", "USD") or "USD")[:5]

        return InstrumentSpecification(
            symbol=symbol,
            tick_size=tick_size,
            contract_size=contract_size,
            min_volume=min_vol,
            volume_step=vol_step,
            price_precision=digits,
            profit_currency=profit_ccy,
            quote_currency=profit_ccy,
            base_currency=base_ccy,
        )

    def get_latest_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        count: int = 120,
    ) -> list[Bar]:
        mt5 = self._get_client()
        tf_attr = self._TIMEFRAME_ATTRS.get(timeframe)
        if tf_attr is None:
            raise ValueError(f"Unsupported timeframe for MT5: {timeframe}")
        mt5_tf = getattr(mt5, tf_attr)
        mt5.symbol_select(symbol, True)
        rates = mt5.copy_rates_from_pos(symbol, mt5_tf, 0, count)
        if rates is None:
            return []

        bars: list[Bar] = []
        now_utc = datetime.now(UTC)
        prov = DataProvenance(
            source_name="mt5",
            source_type=DataSourceType.REAL_LIVE,
            retrieved_at=now_utc,
            is_synthetic=False,
        )
        for row in rates:
            ts = int(row["time"]) if isinstance(row, dict) else int(row[0])
            o = float(row["open"] if isinstance(row, dict) else row[1])
            h = float(row["high"] if isinstance(row, dict) else row[2])
            low_p = float(row["low"] if isinstance(row, dict) else row[3])
            c = float(row["close"] if isinstance(row, dict) else row[4])
            vol = float(row["tick_volume"] if isinstance(row, dict) else row[5])
            start_dt = datetime.fromtimestamp(ts, tz=UTC)
            end_dt = start_dt + timeframe.timedelta
            bars.append(
                Bar(
                    symbol=symbol,
                    start_time=start_dt,
                    end_time=end_dt,
                    open=o,
                    high=max(h, o, c),
                    low=min(low_p, o, c),
                    close=c,
                    volume=max(0.0, vol),
                    volume_type=VolumeType.TICK_COUNT,
                    timeframe=timeframe,
                    provenance=prov,
                )
            )
        return bars

    def submit_order(self, order: Order) -> Order:
        if order.id in self._broker_order_ids:
            return order.model_copy(deep=True)

        mt5 = self._get_client()
        mt5.symbol_select(order.symbol, True)
        tick = mt5.symbol_info_tick(order.symbol)
        if tick is None:
            raise ConnectionError(f"MT5 tick unavailable for '{order.symbol}': {mt5.last_error()}")

        is_buy = order.side == OrderSide.BUY
        is_limit = order.order_type == OrderType.LIMIT and order.limit_price is not None
        is_stop = order.order_type == OrderType.STOP_LOSS and order.limit_price is not None

        if is_limit:
            action = getattr(mt5, "TRADE_ACTION_PENDING", 5)
            order_type_val = (
                getattr(mt5, "ORDER_TYPE_BUY_LIMIT", 2)
                if is_buy
                else getattr(mt5, "ORDER_TYPE_SELL_LIMIT", 3)
            )
            price = float(order.limit_price)  # type: ignore[arg-type]
        elif is_stop:
            action = getattr(mt5, "TRADE_ACTION_PENDING", 5)
            order_type_val = (
                getattr(mt5, "ORDER_TYPE_BUY_STOP", 4)
                if is_buy
                else getattr(mt5, "ORDER_TYPE_SELL_STOP", 5)
            )
            price = float(order.limit_price)  # type: ignore[arg-type]
        else:
            action = getattr(mt5, "TRADE_ACTION_DEAL", 1)
            order_type_val = (
                getattr(mt5, "ORDER_TYPE_BUY", 0) if is_buy else getattr(mt5, "ORDER_TYPE_SELL", 1)
            )
            price = float(tick.ask if is_buy else tick.bid)

        filling = getattr(mt5, "ORDER_FILLING_IOC", 1)
        time_gtc = getattr(mt5, "ORDER_TIME_GTC", 0)

        request: dict[str, Any] = {
            "action": action,
            "symbol": order.symbol,
            "volume": float(order.quantity),
            "type": order_type_val,
            "price": price,
            "deviation": self.config.deviation_points,
            "magic": self.config.magic_number,
            "comment": f"hybrid-{order.id[:16]}",
            "type_time": time_gtc,
            "type_filling": filling,
        }
        if order.stop_loss_price is not None:
            request["sl"] = float(order.stop_loss_price)
        if order.take_profit_price is not None:
            request["tp"] = float(order.take_profit_price)

        result = mt5.order_send(request)
        done_code = getattr(mt5, "TRADE_RETCODE_DONE", 10009)
        placed_code = getattr(mt5, "TRADE_RETCODE_PLACED", 10008)
        retcode = getattr(result, "retcode", None)
        if result is None or retcode not in (done_code, placed_code):
            err = getattr(result, "comment", None) or mt5.last_error()
            raise RuntimeError(f"MT5 order_send rejected for '{order.symbol}': {err}")

        broker_oid = str(getattr(result, "order", "") or order.id)
        self._broker_order_ids[order.id] = broker_oid
        raw_vol = getattr(result, "volume", None)
        exec_vol = float(raw_vol) if raw_vol is not None else float(order.quantity)
        exec_px = float(getattr(result, "price", price) or price)
        if exec_vol > 0.0:
            self._last_fill_details[order.id] = (exec_vol, exec_px)

        updated = order.model_copy(deep=True)
        now = datetime.now(UTC)
        if updated.status == OrderStatus.PENDING_RISK:
            updated.transition_to(OrderStatus.APPROVED, timestamp=now)
        if updated.status == OrderStatus.APPROVED:
            updated.transition_to(OrderStatus.SUBMITTED, timestamp=now)
        if (
            action == getattr(mt5, "TRADE_ACTION_DEAL", 1)
            and retcode == done_code
            and exec_vol >= float(order.quantity) - 1e-9
        ):
            updated.transition_to(OrderStatus.FILLED, timestamp=now)
        return updated

    def cancel_order(self, order_id: str) -> bool:
        mt5 = self._get_client()
        broker_oid = self._broker_order_ids.get(order_id, order_id)
        remove_action = getattr(mt5, "TRADE_ACTION_REMOVE", 8)
        result = mt5.order_send({"action": remove_action, "order": int(broker_oid)})
        done_code = getattr(mt5, "TRADE_RETCODE_DONE", 10009)
        return bool(result is not None and getattr(result, "retcode", None) == done_code)
