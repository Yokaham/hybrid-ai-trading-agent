"""Per-symbol, per-timeframe model registry with versioned metadata and champion/challenger gate."""

import hashlib
import logging
import shutil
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
    """Manages dedicated GPU+CPU ensemble models keyed by (symbol, timeframe)."""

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

    def model_path(self, symbol: str, timeframe: Timeframe = Timeframe.D1) -> Path:
        clean = strip_broker_suffix(symbol)
        return self.model_dir / f"{clean}_{timeframe.value}.pkl"

    def is_fresh(self, symbol: str, timeframe: Timeframe = Timeframe.D1) -> bool:
        path = self.model_path(symbol, timeframe=timeframe)
        if not path.exists():
            return False
        mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
        return (datetime.now(UTC) - mtime) < timedelta(days=self.max_age_days)

    def get_or_train(
        self,
        symbol: str,
        *,
        timeframe: Timeframe = Timeframe.D1,
        bars: Sequence[Bar] | None = None,
        news_articles: Sequence[NewsArticle] | None = None,
        force_retrain: bool = False,
        horizon_bars: int = 10,
        promote_min_val_acc_delta: float = -0.01,
    ) -> tuple[LightGBMSignalModel, ModelTrainingReport | None]:
        """Load fresh (symbol, timeframe) champion model, or train & gate a challenger."""
        clean = strip_broker_suffix(symbol)
        path = self.model_path(clean, timeframe=timeframe)
        if not force_retrain and self.is_fresh(clean, timeframe=timeframe):
            logger.info("Loaded cached model for %s (%s) from %s", clean, timeframe.value, path)
            return LightGBMSignalModel.load(path, expected_timeframe=timeframe.value), None

        train_bars = list(bars) if bars is not None else self._fetch_history(clean, timeframe)
        if len(train_bars) <= horizon_bars + 50:
            raise ValueError(
                f"Insufficient historical bars for '{clean}' ({timeframe.value}) to train model ({len(train_bars)} bars)"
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
        exp_records = ExperienceStore().load(clean)
        if len(exp_records) > horizon_bars + 10:
            import numpy as np

            X_exp, y_exp = LightGBMSignalModel.build_dataset_from_experience(
                exp_records, horizon_bars=min(3, horizon_bars)
            )
            X = np.vstack([X, X_exp])
            y = np.concatenate([y, y_exp])

        challenger = LightGBMSignalModel()
        report = challenger.fit(
            X, y, purge_bars=horizon_bars, embargo_bars=max(1, horizon_bars // 2)
        )

        # Champion vs Challenger promotion gate: never overwrite a strictly better champion
        if path.exists():
            champion = LightGBMSignalModel.load(path, expected_timeframe=timeframe.value)
            if (
                champion.metadata is not None
                and report.val_accuracy < champion.metadata.val_accuracy + promote_min_val_acc_delta
            ):
                logger.warning(
                    "Rejected inferior challenger for %s (%s): val_acc=%.2f%% < champion=%.2f%%",
                    clean,
                    timeframe.value,
                    report.val_accuracy * 100.0,
                    champion.metadata.val_accuracy * 100.0,
                )
                return champion, report
            backup = path.with_suffix(".champion_backup.pkl")
            shutil.copy2(path, backup)

        ds_hash = hashlib.sha256(X.tobytes()).hexdigest()[:16]
        challenger.save(
            path,
            symbol=clean,
            timeframe=timeframe.value,
            train_start=train_bars[0].start_time.isoformat(),
            train_end=train_bars[-1].end_time.isoformat(),
            dataset_hash=ds_hash,
            val_accuracy=report.val_accuracy,
            val_logloss=report.val_logloss,
        )
        return challenger, report

    def _fetch_history(self, symbol: str, timeframe: Timeframe) -> list[Bar]:
        end = datetime.now(UTC)
        days = 365 * self.history_years if timeframe == Timeframe.D1 else 59
        start = end - timedelta(days=days)
        provider = YahooFinanceHistoricalProvider()
        return provider.get_historical_bars(symbol, timeframe, start, end)
