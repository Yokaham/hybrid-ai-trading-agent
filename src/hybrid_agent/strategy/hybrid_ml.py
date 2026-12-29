"""Hybrid AI strategy requiring unanimous positive affirmation across all decision engines."""

from collections.abc import Mapping
from typing import TYPE_CHECKING

from hybrid_agent.core.constants import OrderSide
from hybrid_agent.core.models import InstrumentSpecification, Order
from hybrid_agent.strategy.base import (
    BaseStrategy,
    SignalDirection,
    StrategyContext,
    StrategySignal,
)
from hybrid_agent.strategy.trend_momentum import TrendMomentumStrategy

if TYPE_CHECKING:
    from hybrid_agent.models.signal_model import LightGBMSignalModel


class HybridAIStrategy(BaseStrategy):
    """Unanimous-consensus hybrid strategy across Technical, HTF Trend, News, and ML engines.

    A trade is emitted ONLY when ALL active decision engines agree:
    1. Hard-coded Technical/Trend/Scalping rules (`base_strategy`) return a valid setup.
    2. Higher-Timeframe Trend (`ctx.htf_trend`), if provided (!= 0), matches trade direction.
    3. News/Sentiment Engine (`ctx.sentiment_score`) positively affirms direction
       (or is non-opposing when `require_unanimous_consensus=False`).
    4. Trained GPU+CPU ML Model, if attached, positively affirms direction. Pass `ml_models`
       (keyed by symbol) when trading several symbols; a symbol missing from it uses no model.
    """

    def __init__(
        self,
        *,
        base_strategy: BaseStrategy | None = None,
        ml_model: "LightGBMSignalModel | None" = None,
        ml_models: "Mapping[str, LightGBMSignalModel] | None" = None,
        min_ml_long_prob: float = 0.52,
        max_ml_short_prob: float = 0.48,
        min_sentiment_for_long: float = 0.05,
        max_sentiment_for_short: float = -0.05,
        require_unanimous_consensus: bool = True,
        allow_neutral_when_no_news: bool = True,
    ) -> None:
        self.base_strategy = base_strategy or TrendMomentumStrategy()
        self.ml_model = ml_model
        self.ml_models = (
            {s.upper(): m for s, m in ml_models.items()} if ml_models is not None else None
        )
        self.min_ml_long_prob = min_ml_long_prob
        self.max_ml_short_prob = max_ml_short_prob
        self.min_sentiment_for_long = min_sentiment_for_long
        self.max_sentiment_for_short = max_sentiment_for_short
        self.require_unanimous_consensus = require_unanimous_consensus
        self.allow_neutral_when_no_news = allow_neutral_when_no_news

    @property
    def name(self) -> str:
        return "HybridAIStrategy"

    def reset(self) -> None:
        self.base_strategy.reset()

    def evaluate(
        self,
        ctx: StrategyContext,
        spec: InstrumentSpecification,
    ) -> StrategySignal | None:
        # Engine 1: Hard-coded Technical / Trend / Scalping rules
        sig = self.base_strategy.evaluate(ctx, spec)
        if sig is None or sig.side is None:
            return None

        # Engine 2: Higher-Timeframe (HTF) trend alignment
        if ctx.htf_trend != 0:
            if sig.side == OrderSide.BUY and ctx.htf_trend < 0:
                return None
            if sig.side == OrderSide.SELL and ctx.htf_trend > 0:
                return None

        # Engine 3: News / Qwen3:8B Sentiment affirmation
        if self.require_unanimous_consensus:
            no_news = ctx.news_article_count == 0 and ctx.sentiment_score == 0.0
            if not (no_news and self.allow_neutral_when_no_news):
                if sig.side == OrderSide.BUY and ctx.sentiment_score < self.min_sentiment_for_long:
                    return None
                if (
                    sig.side == OrderSide.SELL
                    and ctx.sentiment_score > self.max_sentiment_for_short
                ):
                    return None
        else:
            if sig.side == OrderSide.BUY and ctx.sentiment_score < -0.35:
                return None
            if sig.side == OrderSide.SELL and ctx.sentiment_score > 0.35:
                return None

        # Engine 4: Trained GPU+CPU ML Model affirmation
        ml_prob: float | None = None
        model = (
            self.ml_models.get(ctx.symbol.upper()) if self.ml_models is not None else self.ml_model
        )
        if model is not None and model.is_fitted:
            ml_prob = model.predict_up_probability(
                ctx.features,
                sentiment_score=ctx.sentiment_score,
                news_confidence=ctx.news_confidence,
                news_article_count=ctx.news_article_count,
            )
            if ml_prob is None:
                if self.require_unanimous_consensus:
                    return None
            else:
                if sig.side == OrderSide.BUY and ml_prob < self.min_ml_long_prob:
                    return None
                if sig.side == OrderSide.SELL and ml_prob > self.max_ml_short_prob:
                    return None

        meta = dict(sig.metadata)
        meta["sentiment_score"] = ctx.sentiment_score
        meta["htf_trend"] = ctx.htf_trend
        if ml_prob is not None:
            meta["ml_up_prob"] = ml_prob

        return StrategySignal(
            symbol=sig.symbol,
            timestamp=sig.timestamp,
            direction=sig.direction
            if sig.direction != SignalDirection.FLAT
            else SignalDirection.FLAT,
            confidence=min(1.0, sig.confidence + (0.15 if ml_prob is not None else 0.0)),
            side=sig.side,
            entry_price=sig.entry_price,
            stop_loss_price=sig.stop_loss_price,
            take_profit_price=sig.take_profit_price,
            reason=f"{sig.reason} | sentiment={ctx.sentiment_score:+.2f} | htf={ctx.htf_trend:+d}",
            metadata=meta,
        )

    def on_bar(
        self,
        ctx: StrategyContext,
        spec: InstrumentSpecification,
    ) -> Order | None:
        sig = self.evaluate(ctx, spec)
        if sig is None:
            return None
        return self.base_strategy.on_bar(ctx, spec)
