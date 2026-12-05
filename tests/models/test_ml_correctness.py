"""Tests for Milestone F ML correctness: purged CV, timeframe keys, metadata, and drift."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from hybrid_agent.core.models import (
    Bar,
    DataProvenance,
    DataSourceType,
    Timeframe,
    VolumeType,
)
from hybrid_agent.models.experience import ExperienceStore
from hybrid_agent.models.model_manager import SymbolModelManager
from hybrid_agent.models.signal_model import DEFAULT_FEATURE_COLUMNS, LightGBMSignalModel


def _bars(symbol: str, tf: Timeframe, count: int) -> list[Bar]:
    t0 = datetime(2025, 1, 1, tzinfo=UTC)
    prov = DataProvenance(
        source_name="ml_test",
        source_type=DataSourceType.HISTORICAL,
        retrieved_at=t0,
        is_synthetic=False,
    )
    out: list[Bar] = []
    px = 100.0
    for i in range(count):
        s = t0 + tf.timedelta * i
        e = s + tf.timedelta
        delta = 0.5 if (i % 7 < 4) else -0.4
        o = px
        c = max(10.0, px + delta)
        out.append(
            Bar(
                symbol=symbol,
                start_time=s,
                end_time=e,
                open=o,
                high=max(o, c) + 0.3,
                low=min(o, c) - 0.3,
                close=c,
                volume=1000.0,
                volume_type=VolumeType.REAL_TRADED,
                timeframe=tf,
                provenance=prov,
            )
        )
        px = c
    return out


def test_purged_embargoed_fit_and_versioned_metadata(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, len(DEFAULT_FEATURE_COLUMNS)))
    y = (X[:, 0] > 0.0).astype(np.int32)
    model = LightGBMSignalModel(use_gpu=False)
    rep = model.fit(X, y, purge_bars=10, embargo_bars=5)
    assert rep.purge_bars == 10
    assert rep.embargo_bars == 5

    out = tmp_path / "m.pkl"
    model.save(out, symbol="AAPL", timeframe="1h", val_accuracy=rep.val_accuracy)
    loaded = LightGBMSignalModel.load(out, expected_timeframe="1h")
    assert loaded.metadata is not None
    assert loaded.metadata.timeframe == "1h"
    with pytest.raises(ValueError, match="timeframe mismatch"):
        LightGBMSignalModel.load(out, expected_timeframe="1d")


def test_symbol_model_manager_timeframe_isolation_and_champion_gate(tmp_path: Path) -> None:
    mgr = SymbolModelManager(model_dir=tmp_path)
    assert mgr.model_path("AAPL", Timeframe.D1) != mgr.model_path("AAPL", Timeframe.H1)

    bars_1h = _bars("AAPL", Timeframe.H1, 140)
    m1, rep1 = mgr.get_or_train("AAPL", timeframe=Timeframe.H1, bars=bars_1h, horizon_bars=5)
    assert rep1 is not None
    assert m1.metadata is not None
    assert m1.metadata.timeframe == "1h"

    # Loading fresh returns cached model without retraining
    m2, rep2 = mgr.get_or_train("AAPL", timeframe=Timeframe.H1)
    assert rep2 is None
    assert m2.metadata is not None


def test_experience_store_outcome_attribution_and_drift(tmp_path: Path) -> None:
    store = ExperienceStore(path=tmp_path / "exp.jsonl")
    t0 = datetime(2025, 1, 1, tzinfo=UTC)
    for i in range(10):
        store.record_outcome(
            symbol="NVDA",
            timestamp=t0 + timedelta(hours=i),
            realized_pnl=-10.0 if i < 8 else 15.0,
            win=i >= 8,
            regime="CHOP",
        )
    wr = store.compute_rolling_win_rate("NVDA", window=10)
    assert wr == pytest.approx(0.2)
    assert store.detect_drift("NVDA", window=10, min_win_rate=0.35) is True
