"""Tests for the 3-strategy isolated forward paper-trading experiment runner."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from hybrid_agent.core.models import (
    Bar,
    DataProvenance,
    DataSourceType,
    InstrumentSpecification,
    Timeframe,
    VolumeType,
)
from hybrid_agent.data.news import NewsArticle
from hybrid_agent.execution.experiment import ExperimentConfig, ForwardExperimentRunner
from hybrid_agent.models.signal_model import DEFAULT_FEATURE_COLUMNS, LightGBMSignalModel


def _spec(symbol: str = "AAPL") -> InstrumentSpecification:
    return InstrumentSpecification(
        symbol=symbol,
        tick_size=0.01,
        contract_size=1.0,
        min_volume=1.0,
        volume_step=1.0,
        price_precision=2,
        profit_currency="USD",
        quote_currency="USD",
        base_currency=symbol,
    )


def _trending_bars(count: int = 80) -> list[Bar]:
    t0 = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - timedelta(hours=count + 2)
    prov = DataProvenance(
        source_name="exp_test",
        source_type=DataSourceType.HISTORICAL,
        retrieved_at=t0,
        is_synthetic=False,
    )
    out: list[Bar] = []
    px = 100.0
    for i in range(count):
        s = t0 + timedelta(hours=i)
        e = s + timedelta(hours=1)
        delta = -1.2 if (i % 4 == 3) else 0.9
        o = px
        c = px + delta
        out.append(
            Bar(
                symbol="AAPL",
                start_time=s,
                end_time=e,
                open=o,
                high=max(o, c) + 0.4,
                low=min(o, c) - 0.3,
                close=c,
                volume=1000.0,
                volume_type=VolumeType.REAL_TRADED,
                timeframe=Timeframe.H1,
                provenance=prov,
            )
        )
        px = c
    return out


def test_forward_experiment_isolates_strategies_and_logs_all_decisions(tmp_path: Path) -> None:
    bars = _trending_bars(80)

    class _Provider:
        def __init__(self) -> None:
            self.data = bars[:70]

        def get_historical_bars(
            self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime
        ) -> list[Bar]:
            return list(self.data)

    # Strong negative news: Strategy B and C should veto LONG, while Strategy A ignores news
    bad_news = MagicMock()
    bad_news.fetch_news.return_value = [
        NewsArticle(
            article_id="n1",
            symbol="AAPL",
            title="AAPL faces severe regulatory ban, lawsuit, and earnings crash",
            summary="Severe plunge expected",
            publisher="TestWire",
            published_at=bars[69].end_time - timedelta(minutes=10),
        )
    ]

    rng = np.random.default_rng(7)
    X = rng.normal(size=(80, len(DEFAULT_FEATURE_COLUMNS)))
    y = (X[:, 0] > 0.0).astype(np.int32)
    ml = LightGBMSignalModel(use_gpu=False)
    ml.fit(X, y)

    prov = _Provider()
    runner = ForwardExperimentRunner(
        ExperimentConfig(
            experiment_id="test_exp",
            symbols=("AAPL",),
            timeframe=Timeframe.H1,
            initial_cash=10_000.0,
            commission_rate=0.0002,
            spread_bps=2.0,
            output_dir=tmp_path,
        ),
        specs={"AAPL": _spec("AAPL")},
        data_provider=prov,
        news_provider=bad_news,
        ml_model=ml,
    )

    snaps1 = runner.run_once()
    assert set(snaps1.keys()) == {
        "strategy_a_technical",
        "strategy_b_intel",
        "strategy_c_hybrid",
    }

    # Step across bars 71..75 so Strategy A enters on an uptrend bar and fills on the next bar
    snaps2 = snaps1
    for k in range(71, 76):
        prov.data = bars[:k]
        snaps2 = runner.run_once()

    # Strategy A entered and filled; B & C vetoed due to negative news
    assert snaps2["strategy_a_technical"].total_fills >= 1
    assert snaps2["strategy_b_intel"].total_fills == 0
    assert snaps2["strategy_c_hybrid"].total_fills == 0

    # Verify decisions.jsonl & report artifacts exist for all 3 strategies
    for sid in ("strategy_a_technical", "strategy_b_intel", "strategy_c_hybrid"):
        dec_path = tmp_path / "test_exp" / sid / "decisions.jsonl"
        assert dec_path.exists()
        lines = dec_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 6

    report_json = tmp_path / "test_exp" / "report.json"
    report_md = tmp_path / "test_exp" / "report.md"
    assert report_json.exists()
    assert report_md.exists()
    parsed = json.loads(report_json.read_text(encoding="utf-8"))
    assert "strategy_a_technical" in parsed["strategies"]
