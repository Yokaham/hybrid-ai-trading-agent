"""Per-symbol model registry that auto-trains on full history and caches models on disk."""

import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from hybrid_agent.core.models import Bar, Timeframe
from hybrid_agent.data.news import NewsArticle, strip_broker_suffix
from hybrid_agent.data.providers.yahoo import YahooFinanceHistoricalProvider
from hybrid_agent.features.sentiment import (
    FinancialLexiconSentimentScorer,
    SentimentTimelineBuilder,
)
from hybrid_agent.models.experience import ExperienceStore
from hybrid_agent.models.signal_model import LightGBMSignalModel, ModelTrainingReport

logger = logging.getLogger(__name__)


class SymbolModelManager:
    """Manages dedicated GPU+CPU ensemble models per symbol with disk caching."""

    def __init__(
        self,
        model_dir: str | Path = "data/models",
        *,
        max_age_days: int = 7,
        history_years: int = 10,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.max_age_days = max_age_days
        self.history_years = history_years

    def model_path(self, symbol: str) -> Path:
        clean = strip_broker_suffix(symbol)
        return self.model_dir / f"{clean}.pkl"

    def is_fresh(self, symbol: str) -> bool:
        path = self.model_path(symbol)
        if not path.exists():
            return False
        mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
        return (datetime.now(UTC) - mtime) < timedelta(days=self.max_age_days)

    def get_or_train(
        self,
        symbol: str,
        *,
        bars: Sequence[Bar] | None = None,
        news_articles: Sequence[NewsArticle] | None = None,
        force_retrain: bool = False,
        horizon_bars: int = 10,
    ) -> tuple[LightGBMSignalModel, ModelTrainingReport | None]:
        """Load a fresh cached model for `symbol`, or train a new one on its full history."""
        clean = strip_broker_suffix(symbol)
        path = self.model_path(clean)
        if not force_retrain and self.is_fresh(clean):
            logger.info("Loaded cached model for %s from %s", clean, path)
            return LightGBMSignalModel.load(path), None

        train_bars = list(bars) if bars is not None else self._fetch_full_history(clean)
        if len(train_bars) <= horizon_bars + 50:
            raise ValueError(
                f"Insufficient historical bars for '{clean}' to train model ({len(train_bars)} bars)"
            )

        news_tl = None
        if news_articles:
            builder = SentimentTimelineBuilder(scorer=FinancialLexiconSentimentScorer())
            news_tl = builder.build_rich_timeline(clean, train_bars, news_articles)

        X, y = LightGBMSignalModel.build_dataset(
            train_bars,
            news_timeline=news_tl,
            horizon_bars=horizon_bars,
            triple_barrier=True,
        )
        # Merge accumulated live [Chart + Qwen News] experience if available
        exp_records = ExperienceStore().load(clean)
        if len(exp_records) > horizon_bars + 10:
            import numpy as np

            X_exp, y_exp = LightGBMSignalModel.build_dataset_from_experience(
                exp_records, horizon_bars=min(3, horizon_bars)
            )
            X = np.vstack([X, X_exp])
            y = np.concatenate([y, y_exp])

        model = LightGBMSignalModel()
        report = model.fit(X, y)
        model.save(path)
        logger.info(
            "Trained dedicated %s model (%s): samples=%d train_acc=%.2f%% val_acc=%.2f%%",
            clean,
            report.device_used,
            report.samples,
            report.train_accuracy * 100.0,
            report.val_accuracy * 100.0,
        )
        return model, report

    def _fetch_full_history(self, symbol: str) -> list[Bar]:
        end = datetime.now(UTC)
        start = end - timedelta(days=365 * self.history_years)
        provider = YahooFinanceHistoricalProvider()
        return provider.get_historical_bars(symbol, Timeframe.D1, start, end)
