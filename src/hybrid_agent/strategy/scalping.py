"""Intraday Scalping strategy & Higher-Timeframe (HTF) trend alignment helper."""

import math
import uuid
from collections.abc import Sequence

from hybrid_agent.core.constants import OrderSide, OrderStatus, OrderType
from hybrid_agent.core.models import Bar, InstrumentSpecification, Order
from hybrid_agent.strategy.base import (
    BaseStrategy,
    SignalDirection,
    StrategyContext,
    StrategySignal,
)
from hybrid_agent.strategy.trend_momentum import _round_to_tick, _round_volume

# Bars of history the live bot looks at; backtests use the same window to get the same trend
DEFAULT_BAR_LOOKBACK = 120


def compute_htf_trend(bars: Sequence[Bar], factor: int = 4) -> int:
    """Compute Higher-Timeframe trend (+1 up, -1 down, 0 neutral) by aggregating `factor` bars."""
    if len(bars) < factor * 25:
        return 0
    htf_closes: list[float] = []
    for i in range(0, len(bars) - factor + 1, factor):
        htf_closes.append(float(bars[i + factor - 1].close))
    if len(htf_closes) < 25:
        return 0

    ema_fast = htf_closes[0]
    ema_slow = htf_closes[0]
    a_fast = 2.0 / (10.0 + 1.0)
    a_slow = 2.0 / (25.0 + 1.0)
    for c in htf_closes[1:]:
        ema_fast = a_fast * c + (1.0 - a_fast) * ema_fast
        ema_slow = a_slow * c + (1.0 - a_slow) * ema_slow

    last_close = htf_closes[-1]
    if last_close > ema_fast > ema_slow:
        return 1
    if last_close < ema_fast < ema_slow:
        return -1
    return 0


class ScalpingStrategy(BaseStrategy):
    """Fast intraday scalping strategy using EMA-20 pullbacks, RSI momentum, and tight ATR brackets."""

    def __init__(
        self,
        *,
        atr_sl_mult: float = 1.0,
        atr_tp_mult: float = 1.5,
        risk_per_trade_pct: float = 0.005,
        max_position_size_pct: float = 0.08,
        rsi_long_band: tuple[float, float] = (45.0, 68.0),
        rsi_short_band: tuple[float, float] = (32.0, 55.0),
    ) -> None:
        self.atr_sl_mult = atr_sl_mult
        self.atr_tp_mult = atr_tp_mult
        self.risk_per_trade_pct = risk_per_trade_pct
        self.max_position_size_pct = max_position_size_pct
        self.rsi_long_band = rsi_long_band
        self.rsi_short_band = rsi_short_band
        self._order_counter = 0

    @property
    def name(self) -> str:
        return "ScalpingStrategy"

    def reset(self) -> None:
        self._order_counter = 0

    def evaluate(
        self,
        ctx: StrategyContext,
        spec: InstrumentSpecification,
    ) -> StrategySignal | None:
        if ctx.position is not None and ctx.position.quantity > 0:
            return None

        f = ctx.features
        if not all(k in f for k in ("ema_20", "rsi_14", "atr_14", "macd_hist")):
            return None

        close = float(ctx.bar.close)
        ema_20 = f["ema_20"]
        rsi_14 = f["rsi_14"]
        atr_14 = f["atr_14"]
        macd_hist = f["macd_hist"]
        if atr_14 <= 0.0:
            return None

        side: OrderSide | None = None
        direction: SignalDirection | None = None
        # Scalp LONG on pullback near/above EMA20 with positive momentum
        if (
            close > ema_20
            and abs(close - ema_20) <= 1.5 * atr_14
            and macd_hist > 0.0
            and self.rsi_long_band[0] <= rsi_14 <= self.rsi_long_band[1]
        ):
            side = OrderSide.BUY
            direction = SignalDirection.LONG
        elif (
            ctx.allow_short
            and close < ema_20
            and abs(close - ema_20) <= 1.5 * atr_14
            and macd_hist < 0.0
            and self.rsi_short_band[0] <= rsi_14 <= self.rsi_short_band[1]
        ):
            side = OrderSide.SELL
            direction = SignalDirection.SHORT

        if side is None or direction is None:
            return None

        sl_dist = self.atr_sl_mult * atr_14
        tp_dist = self.atr_tp_mult * atr_14
        raw_sl = close - sl_dist if side == OrderSide.BUY else close + sl_dist
        raw_tp = close + tp_dist if side == OrderSide.BUY else close - tp_dist
        if raw_sl <= 0.0 or raw_tp <= 0.0:
            return None

        sl_px = _round_to_tick(raw_sl, spec.tick_size, spec.price_precision)
        tp_px = _round_to_tick(raw_tp, spec.tick_size, spec.price_precision)
        if side == OrderSide.BUY and (sl_px >= close or tp_px <= close):
            return None
        if side == OrderSide.SELL and (sl_px <= close or tp_px >= close):
            return None

        return StrategySignal(
            symbol=ctx.symbol,
            timestamp=ctx.bar.end_time,
            direction=direction,
            confidence=0.65,
            side=side,
            entry_price=close,
            stop_loss_price=sl_px,
            take_profit_price=tp_px,
            reason=f"Scalp {direction.value} near EMA20={ema_20:.4f}, RSI={rsi_14:.1f}",
        )

    def on_bar(
        self,
        ctx: StrategyContext,
        spec: InstrumentSpecification,
    ) -> Order | None:
        sig = self.evaluate(ctx, spec)
        if sig is None or sig.side is None or sig.stop_loss_price is None or ctx.equity <= 0.0:
            return None

        entry = float(ctx.bar.close)
        stop_dist = abs(entry - sig.stop_loss_price)
        if stop_dist <= 0.0 or math.isnan(stop_dist):
            return None

        unit_value = spec.contract_size * ctx.fx_rate  # account currency per 1.0 of price
        risk_qty = (ctx.equity * self.risk_per_trade_pct) / (stop_dist * unit_value)
        notional_qty = (ctx.equity * self.max_position_size_pct) / (entry * unit_value)
        qty = _round_volume(min(risk_qty, notional_qty), spec.min_volume, spec.volume_step)
        if qty <= 0.0:
            return None

        self._order_counter += 1
        return Order(
            id=f"scalp-{ctx.symbol}-{self._order_counter}-{uuid.uuid4().hex[:6]}",
            symbol=ctx.symbol,
            side=sig.side,
            order_type=OrderType.MARKET,
            quantity=qty,
            stop_loss_price=sig.stop_loss_price,
            take_profit_price=sig.take_profit_price,
            status=OrderStatus.PENDING_RISK,
            created_at=ctx.bar.end_time,
            updated_at=ctx.bar.end_time,
        )
