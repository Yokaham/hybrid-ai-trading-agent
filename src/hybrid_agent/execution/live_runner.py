"""Autonomous live/paper trading loop connecting Broker, Features, News/Sentiment, Risk, and Strategy."""

import logging
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

from hybrid_agent.core.constants import OrderStatus
from hybrid_agent.core.models import Bar, InstrumentSpecification, Order, Timeframe
from hybrid_agent.data.news import BaseNewsProvider
from hybrid_agent.execution.base import BaseBroker
from hybrid_agent.features.chart_features import ChartFeatureExtractor
from hybrid_agent.features.sentiment import (
    BaseSentimentScorer,
    LLMNewsImpactScorer,
)
from hybrid_agent.models.experience import ExperienceStore
from hybrid_agent.risk.policy import RiskEngine
from hybrid_agent.strategy.base import BaseStrategy, StrategyContext
from hybrid_agent.strategy.scalping import compute_htf_trend

logger = logging.getLogger(__name__)


@runtime_checkable
class BarFetchingBroker(Protocol):
    """Protocol for brokers capable of providing recent OHLCV bars."""

    def get_latest_bars(self, symbol: str, timeframe: Timeframe, count: int = 120) -> list[Bar]: ...


class LiveTradingAgent:
    """Autonomous multi-market trading agent for paper trading and XM MT5 competitions."""

    def __init__(
        self,
        *,
        broker: BaseBroker,
        strategy: BaseStrategy,
        risk_engine: RiskEngine,
        specs: Mapping[str, InstrumentSpecification],
        news_provider: BaseNewsProvider | None = None,
        sentiment_scorer: BaseSentimentScorer | None = None,
        experience_store: ExperienceStore | None = None,
        timeframe: Timeframe = Timeframe.H1,
        bar_lookback: int = 120,
        allow_short: bool = True,
    ) -> None:
        self.broker = broker
        self.strategy = strategy
        self.risk_engine = risk_engine
        self.specs = dict(specs)
        self.news_provider = news_provider
        self.sentiment_scorer = sentiment_scorer or LLMNewsImpactScorer()
        self.experience_store = experience_store
        self.timeframe = timeframe
        self.bar_lookback = bar_lookback
        self.allow_short = allow_short

        self._peak_equity: float | None = None
        self._day_open_equity: float | None = None
        self._current_day = datetime.now(UTC).date()
        self._last_processed_bar_end: dict[str, datetime] = {}

    def run_once(self, symbols: Sequence[str]) -> list[Order]:
        """Run one full analysis, risk-check, and order-submission cycle across symbols."""
        equity = self.broker.get_equity()
        if equity <= 0.0:
            return []

        now_utc = datetime.now(UTC)
        if self._peak_equity is None or equity > self._peak_equity:
            self._peak_equity = equity
        if self._day_open_equity is None or now_utc.date() != self._current_day:
            self._current_day = now_utc.date()
            self._day_open_equity = equity

        drawdown_pct = max(0.0, (self._peak_equity - equity) / self._peak_equity)
        daily_loss_pct = max(0.0, (self._day_open_equity - equity) / self._day_open_equity)
        open_positions = {p.symbol: p for p in self.broker.get_positions()}
        submitted_orders: list[Order] = []

        for symbol in symbols:
            spec = self.specs.get(symbol)
            if spec is None:
                logger.warning("Skipping %s: no InstrumentSpecification registered", symbol)
                continue

            if not isinstance(self.broker, BarFetchingBroker):
                logger.warning("Broker does not implement get_latest_bars; skipping %s", symbol)
                continue

            bars: list[Bar] = self.broker.get_latest_bars(
                symbol, self.timeframe, count=self.bar_lookback
            )
            if len(bars) < 55:
                continue

            # Exclude still-forming bar if its end_time is in the future
            closed_bars = [b for b in bars if b.end_time <= now_utc] or bars[:-1]
            if not closed_bars:
                continue

            latest_bar = closed_bars[-1]
            if self._last_processed_bar_end.get(symbol) == latest_bar.end_time:
                continue

            fe = ChartFeatureExtractor()
            features: dict[str, float] = {}
            for bar in closed_bars:
                features = fe.update(bar)

            sentiment_score = 0.0
            news_conf = 0.0
            news_count = 0
            if self.news_provider is not None:
                try:
                    articles = self.news_provider.fetch_news(symbol, limit=15)
                    res = self.sentiment_scorer.score_articles(symbol, articles, as_of=now_utc)
                    sentiment_score = res.score
                    news_conf = res.confidence
                    news_count = res.article_count
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "News fetch failed for %s (%s); defaulting sentiment=0.0", symbol, exc
                    )

            if self.experience_store is not None:
                exp_feats = dict(features)
                exp_feats["news_favorability"] = sentiment_score
                exp_feats["news_confidence"] = news_conf
                exp_feats["news_article_count"] = float(news_count)
                self.experience_store.append(
                    symbol=symbol,
                    timestamp=latest_bar.end_time,
                    close_price=float(latest_bar.close),
                    features=exp_feats,
                )

            ctx = StrategyContext(
                symbol=symbol,
                bar=latest_bar,
                features=features,
                position=open_positions.get(symbol),
                equity=equity,
                sentiment_score=sentiment_score,
                news_confidence=news_conf,
                news_article_count=news_count,
                htf_trend=compute_htf_trend(closed_bars),
                allow_short=self.allow_short,
            )
            proposed = self.strategy.on_bar(ctx, spec)
            self._last_processed_bar_end[symbol] = latest_bar.end_time
            if proposed is None:
                continue

            check = self.risk_engine.evaluate_order(
                order=proposed,
                portfolio_equity=equity,
                current_drawdown_pct=drawdown_pct,
                daily_loss_pct=daily_loss_pct,
                instrument_spec=spec,
                reference_price=float(latest_bar.close),
            )
            if not check.approved:
                logger.info("Risk rejected %s %s: %s", symbol, proposed.side.value, check.reason)
                continue

            proposed.transition_to(OrderStatus.APPROVED, timestamp=now_utc)
            executed = self.broker.submit_order(proposed)
            submitted_orders.append(executed)
            logger.info(
                "Submitted %s %s qty=%.4f SL=%s TP=%s",
                symbol,
                executed.side.value,
                executed.quantity,
                executed.stop_loss_price,
                executed.take_profit_price,
            )

        return submitted_orders

    def run_loop(
        self,
        symbols: Sequence[str],
        *,
        poll_seconds: float = 60.0,
        max_iterations: int | None = None,
    ) -> None:
        """Continuously poll markets, run analysis, and submit risk-approved paper orders."""
        iteration = 0
        while max_iterations is None or iteration < max_iterations:
            self.run_once(symbols)
            iteration += 1
            if max_iterations is None or iteration < max_iterations:
                time.sleep(poll_seconds)
