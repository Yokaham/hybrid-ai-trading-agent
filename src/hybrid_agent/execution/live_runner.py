"""Autonomous live/paper trading loop connecting Broker, Features, News/Sentiment, Risk, and Strategy."""

import json
import logging
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from hybrid_agent.core.constants import CurrencyConversionError, OrderStatus
from hybrid_agent.core.models import Bar, InstrumentSpecification, Order, Timeframe
from hybrid_agent.data.feed import MarketDataFeed
from hybrid_agent.data.news import BaseNewsProvider
from hybrid_agent.execution.base import BaseBroker
from hybrid_agent.features.chart_features import ChartFeatureExtractor
from hybrid_agent.features.sentiment import (
    BaseSentimentScorer,
    LLMNewsImpactScorer,
)
from hybrid_agent.models.experience import ExperienceStore
from hybrid_agent.models.profit_allocator import ProfitAllocator
from hybrid_agent.risk.policy import RiskEngine
from hybrid_agent.strategy.base import BaseStrategy, StrategyContext
from hybrid_agent.strategy.scalping import DEFAULT_BAR_LOOKBACK, compute_htf_trend

logger = logging.getLogger(__name__)


@runtime_checkable
class BarFetchingBroker(Protocol):
    """Protocol for brokers capable of providing recent OHLCV bars."""

    def get_latest_bars(self, symbol: str, timeframe: Timeframe, count: int = 120) -> list[Bar]: ...


@runtime_checkable
class BarProcessingBroker(Protocol):
    """Protocol for simulated/paper brokers that match resting orders on closed bars."""

    def process_bar(self, bar: Bar) -> int: ...


class LiveTradingAgent:
    """Autonomous multi-market trading agent for paper trading and demo accounts."""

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
        bar_lookback: int = DEFAULT_BAR_LOOKBACK,
        allow_short: bool = True,
        state_path: str | Path | None = None,
        audit_log_path: str | Path | None = None,
        market_feed: MarketDataFeed | None = None,
        profit_allocator: ProfitAllocator | None = None,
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
        self.state_path = Path(state_path) if state_path is not None else None
        self.audit_log_path = Path(audit_log_path) if audit_log_path is not None else None
        self.market_feed = market_feed
        self.profit_allocator = profit_allocator

        self._peak_equity: float | None = None
        self._day_open_equity: float | None = None
        self._current_day: date = datetime.now(UTC).date()
        self._last_processed_bar_end: dict[str, datetime] = {}
        self._pending_orders: dict[str, dict[str, Any]] = {}
        self._load_state()

    def _load_state(self) -> None:
        if self.state_path is None or not self.state_path.exists():
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            self._peak_equity = raw.get("peak_equity")
            self._day_open_equity = raw.get("day_open_equity")
            if raw.get("current_day"):
                self._current_day = date.fromisoformat(str(raw["current_day"]))
            self._last_processed_bar_end = {
                sym: datetime.fromisoformat(ts)
                for sym, ts in (raw.get("last_processed_bar_end") or {}).items()
            }
            self._pending_orders = dict(raw.get("pending_orders") or {})
            broker_ids = getattr(self.broker, "_broker_order_ids", None)
            if isinstance(broker_ids, dict) and isinstance(raw.get("broker_order_ids"), dict):
                broker_ids.update({str(k): str(v) for k, v in raw["broker_order_ids"].items()})
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to restore LiveTradingAgent state from %s: %s", self.state_path, exc
            )

    def _save_state(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "peak_equity": self._peak_equity,
            "day_open_equity": self._day_open_equity,
            "current_day": self._current_day.isoformat(),
            "last_processed_bar_end": {
                sym: ts.isoformat() for sym, ts in self._last_processed_bar_end.items()
            },
            "pending_orders": self._pending_orders,
            "broker_order_ids": dict(getattr(self.broker, "_broker_order_ids", {}) or {}),
        }
        self.state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _audit(self, event_type: str, data: dict[str, Any]) -> None:
        if self.audit_log_path is None:
            return
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"ts": datetime.now(UTC).isoformat(), "event": event_type, **data}
        with self.audit_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def run_once(self, symbols: Sequence[str]) -> list[Order]:
        """Run one full analysis, bar-matching, risk-check, and order-submission cycle."""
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

            closed_bars = [b for b in bars if b.end_time <= now_utc] or bars[:-1]
            if not closed_bars:
                continue

            latest_bar = closed_bars[-1]
            if self.market_feed is not None:
                for b in closed_bars:
                    self.market_feed.append_bar(b)
            last_seen = self._last_processed_bar_end.get(symbol)
            if last_seen is not None and latest_bar.end_time <= last_seen:
                continue

            self.risk_engine.converter.observe_bar(latest_bar, spec)

            # 1. Process any newly closed bars on simulated brokers BEFORE evaluating new signals
            #    so orders submitted on bar t cannot fill on bar t (zero lookahead).
            if isinstance(self.broker, BarProcessingBroker):
                unseen_bars = (
                    [b for b in closed_bars if b.end_time > last_seen]
                    if last_seen is not None
                    else [latest_bar]
                )
                for b in unseen_bars:
                    fills = self.broker.process_bar(b)
                    if fills > 0:
                        self._audit(
                            "paper_fills",
                            {"symbol": symbol, "bar_end": b.end_time.isoformat(), "fills": fills},
                        )

            # Refresh equity and positions after bar matching
            equity = self.broker.get_equity()
            if equity > (self._peak_equity or 0.0):
                self._peak_equity = equity
            drawdown_pct = max(0.0, (self._peak_equity - equity) / self._peak_equity)
            daily_loss_pct = max(0.0, (self._day_open_equity - equity) / self._day_open_equity)
            open_positions = {p.symbol: p for p in self.broker.get_positions()}

            try:
                fx_rate = self.risk_engine.converter.convert(
                    1.0, spec.profit_currency, self.risk_engine.settings.account_currency
                )
            except CurrencyConversionError as exc:
                self._audit("fx_rate_missing", {"symbol": symbol, "reason": str(exc)})
                logger.warning("Skipping %s: no usable exchange rate (%s)", symbol, exc)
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
                fx_rate=fx_rate,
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
                self._audit(
                    "risk_rejected",
                    {"symbol": symbol, "order_id": proposed.id, "reason": check.reason},
                )
                logger.info("Risk rejected %s %s: %s", symbol, proposed.side.value, check.reason)
                continue

            proposed.transition_to(OrderStatus.APPROVED, timestamp=latest_bar.end_time)
            try:
                executed = self.broker.submit_order(proposed)
            except Exception as exc:  # noqa: BLE001
                self._audit(
                    "submission_rejected",
                    {"symbol": symbol, "order_id": proposed.id, "reason": str(exc)},
                )
                logger.warning("Order submission failed for %s: %s", symbol, exc)
                continue

            submitted_orders.append(executed)
            if executed.status in (OrderStatus.APPROVED, OrderStatus.SUBMITTED):
                self._pending_orders[executed.id] = {
                    "symbol": executed.symbol,
                    "side": executed.side.value,
                    "qty": executed.quantity,
                    "status": executed.status.value,
                }
            else:
                self._pending_orders.pop(executed.id, None)
            self._audit(
                "order_submitted",
                {
                    "symbol": symbol,
                    "order_id": executed.id,
                    "side": executed.side.value,
                    "qty": executed.quantity,
                },
            )
            logger.info(
                "Submitted %s %s qty=%.4f SL=%s TP=%s",
                symbol,
                executed.side.value,
                executed.quantity,
                executed.stop_loss_price,
                executed.take_profit_price,
            )

        if self.profit_allocator is not None:
            alloc = self.profit_allocator.evaluate(self.broker.get_equity())
            if alloc.sweep_amount > 0:
                self._audit(
                    "profit_sweep",
                    {
                        "sweep_amount": alloc.sweep_amount,
                        "recommended_mode": alloc.recommended_mode,
                    },
                )
        self._save_state()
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
