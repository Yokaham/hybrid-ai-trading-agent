"""Multi-indicator Trend + Momentum strategy with dynamic ATR brackets."""

import math
import uuid

from hybrid_agent.core.constants import OrderSide, OrderStatus, OrderType
from hybrid_agent.core.models import InstrumentSpecification, Order
from hybrid_agent.strategy.base import (
    BaseStrategy,
    SignalDirection,
    StrategyContext,
    StrategySignal,
)


def _round_to_tick(price: float, tick_size: float, precision: int) -> float:
    """Round a price to the nearest valid tick and precision."""
    ticks = round(price / tick_size)
    return round(ticks * tick_size, precision)


def _round_volume(qty: float, min_vol: float, step: float) -> float:
    """Floor quantity to a valid multiple of volume_step, returning 0.0 if below min_vol."""
    if qty < min_vol:
        return 0.0
    steps = math.floor(qty / step)
    rounded = round(steps * step, 8)
    return rounded if rounded >= min_vol else 0.0


class TrendMomentumStrategy(BaseStrategy):
    """Trend-following & momentum strategy using EMA/SMA, ADX, MACD, RSI, and ATR stops.

    Entry Logic:
    - LONG: close > ema_20 > sma_50 (or close > ema_20 when sma_50 warming up),
      adx_14 >= adx_min, macd_hist > 0, rsi_14 in [rsi_long_min, rsi_long_max],
      and sentiment_score >= -sentiment_veto_threshold.
    - SHORT (when allow_short=True): close < ema_20 < sma_50,
      adx_14 >= adx_min, macd_hist < 0, rsi_14 in [rsi_short_min, rsi_short_max],
      and sentiment_score <= sentiment_veto_threshold.

    Risk & Bracket Sizing:
    - Dynamic Stop-Loss = entry +/- atr_sl_mult * atr_14
    - Dynamic Take-Profit = entry +/- atr_tp_mult * atr_14
    - Position size derived from risk_per_trade_pct / stop_distance, capped by max_position_size_pct.
    """

    def __init__(
        self,
        *,
        adx_min: float = 18.0,
        rsi_long_min: float = 40.0,
        rsi_long_max: float = 72.0,
        rsi_short_min: float = 28.0,
        rsi_short_max: float = 60.0,
        atr_sl_mult: float = 1.5,
        atr_tp_mult: float = 3.0,
        risk_per_trade_pct: float = 0.008,
        max_position_size_pct: float = 0.08,
        sentiment_veto_threshold: float = 0.4,
    ) -> None:
        if atr_sl_mult <= 0 or atr_tp_mult <= 0:
            raise ValueError("ATR multipliers must be strictly positive")
        self.adx_min = adx_min
        self.rsi_long_min = rsi_long_min
        self.rsi_long_max = rsi_long_max
        self.rsi_short_min = rsi_short_min
        self.rsi_short_max = rsi_short_max
        self.atr_sl_mult = atr_sl_mult
        self.atr_tp_mult = atr_tp_mult
        self.risk_per_trade_pct = risk_per_trade_pct
        self.max_position_size_pct = max_position_size_pct
        self.sentiment_veto_threshold = sentiment_veto_threshold
        self._order_counter = 0

    @property
    def name(self) -> str:
        return "TrendMomentumStrategy"

    def reset(self) -> None:
        self._order_counter = 0

    def evaluate(
        self,
        ctx: StrategyContext,
        spec: InstrumentSpecification,
    ) -> StrategySignal | None:
        """Evaluate technical, trend, and sentiment features for a directional setup."""
        if ctx.position is not None and ctx.position.quantity > 0:
            return None

        f = ctx.features
        required = ("ema_20", "sma_50", "macd_hist", "rsi_14", "atr_14", "adx_14")
        if not all(k in f for k in required):
            return None

        close = float(ctx.bar.close)
        ema_20 = f["ema_20"]
        sma_50 = f["sma_50"]
        macd_hist = f["macd_hist"]
        rsi_14 = f["rsi_14"]
        atr_14 = f["atr_14"]
        adx_14 = f["adx_14"]

        if atr_14 <= 0.0 or adx_14 < self.adx_min:
            return None

        direction: SignalDirection | None = None
        side: OrderSide | None = None
        reason = ""

        is_uptrend = close > ema_20 > sma_50
        is_downtrend = close < ema_20 < sma_50

        if (
            is_uptrend
            and macd_hist > 0.0
            and self.rsi_long_min <= rsi_14 <= self.rsi_long_max
            and ctx.sentiment_score >= -self.sentiment_veto_threshold
        ):
            direction = SignalDirection.LONG
            side = OrderSide.BUY
            reason = (
                f"Uptrend (close={close:.4f} > ema20={ema_20:.4f} > sma50={sma_50:.4f}), "
                f"ADX={adx_14:.1f}, MACD_hist={macd_hist:.5f}, RSI={rsi_14:.1f}"
            )
        elif (
            ctx.allow_short
            and is_downtrend
            and macd_hist < 0.0
            and self.rsi_short_min <= rsi_14 <= self.rsi_short_max
            and ctx.sentiment_score <= self.sentiment_veto_threshold
        ):
            direction = SignalDirection.SHORT
            side = OrderSide.SELL
            reason = (
                f"Downtrend (close={close:.4f} < ema20={ema_20:.4f} < sma50={sma_50:.4f}), "
                f"ADX={adx_14:.1f}, MACD_hist={macd_hist:.5f}, RSI={rsi_14:.1f}"
            )

        if direction is None or side is None:
            return None

        sl_dist = self.atr_sl_mult * atr_14
        tp_dist = self.atr_tp_mult * atr_14

        if side == OrderSide.BUY:
            raw_sl = close - sl_dist
            raw_tp = close + tp_dist
        else:
            raw_sl = close + sl_dist
            raw_tp = close - tp_dist

        if raw_sl <= 0.0 or raw_tp <= 0.0:
            return None

        sl_price = _round_to_tick(raw_sl, spec.tick_size, spec.price_precision)
        tp_price = _round_to_tick(raw_tp, spec.tick_size, spec.price_precision)

        if side == OrderSide.BUY and (sl_price >= close or tp_price <= close):
            return None
        if side == OrderSide.SELL and (sl_price <= close or tp_price >= close):
            return None

        confidence = min(1.0, max(0.1, (adx_14 / 50.0) + max(0.0, ctx.sentiment_score * 0.2)))
        return StrategySignal(
            symbol=ctx.symbol,
            timestamp=ctx.bar.end_time,
            direction=direction,
            confidence=confidence,
            side=side,
            entry_price=close,
            stop_loss_price=sl_price,
            take_profit_price=tp_price,
            reason=reason,
            metadata={"atr_14": atr_14, "adx_14": adx_14, "rsi_14": rsi_14},
        )

    def on_bar(
        self,
        ctx: StrategyContext,
        spec: InstrumentSpecification,
    ) -> Order | None:
        """Generate a risk-sized MARKET order with ATR stop-loss and take-profit brackets."""
        signal = self.evaluate(ctx, spec)
        if signal is None or signal.side is None or signal.stop_loss_price is None:
            return None
        if ctx.equity <= 0.0:
            return None

        entry = float(ctx.bar.close)
        stop_dist = abs(entry - signal.stop_loss_price)
        if stop_dist <= 0.0:
            return None

        # Size by risk budget and cap by max notional ceiling
        risk_budget = ctx.equity * self.risk_per_trade_pct
        unit_value = spec.contract_size * ctx.fx_rate  # account currency per 1.0 of price
        risk_qty = risk_budget / (stop_dist * unit_value)

        max_notional = ctx.equity * self.max_position_size_pct
        notional_qty = max_notional / (entry * unit_value)

        raw_qty = min(risk_qty, notional_qty)
        qty = _round_volume(raw_qty, spec.min_volume, spec.volume_step)
        if qty <= 0.0:
            return None

        self._order_counter += 1
        order_id = f"tm-{ctx.symbol}-{self._order_counter}-{uuid.uuid4().hex[:6]}"
        return Order(
            id=order_id,
            symbol=ctx.symbol,
            side=signal.side,
            order_type=OrderType.MARKET,
            quantity=qty,
            stop_loss_price=signal.stop_loss_price,
            take_profit_price=signal.take_profit_price,
            status=OrderStatus.PENDING_RISK,
            created_at=ctx.bar.end_time,
            updated_at=ctx.bar.end_time,
        )
