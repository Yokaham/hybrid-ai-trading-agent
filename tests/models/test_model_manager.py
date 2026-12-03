"""Unit tests for per-symbol SymbolModelManager auto-training and caching."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

from hybrid_agent.core.models import Bar
from hybrid_agent.models import SymbolModelManager


def _make_bars(symbol: str = "AAPL", n: int = 160) -> list[Bar]:
    t0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    bars: list[Bar] = []
    price = 150.0
    for i in range(n):
        drift = -0.4 if (i % 4 == 3) else 0.7
        o = price
        c = max(10.0, o + drift)
        bars.append(
            Bar(
                symbol=symbol,
                start_time=t0 + timedelta(days=i),
                end_time=t0 + timedelta(days=i + 1),
                open=round(o, 2),
                high=round(max(o, c) + 0.5, 2),
                low=round(min(o, c) - 0.5, 2),
                close=round(c, 2),
                volume=10_000.0,
            )
        )
        price = c
    return bars


def test_symbol_model_manager_trains_caches_and_reloads(tmp_path: Path) -> None:
    mgr = SymbolModelManager(model_dir=tmp_path, max_age_days=7)
    bars = _make_bars("AAPL", 160)

    # First call trains and saves AAPL.pkl
    model1, rep1 = mgr.get_or_train("AAPL", bars=bars, horizon_bars=5)
    assert rep1 is not None
    assert model1.is_fitted
    assert mgr.model_path("AAPL").exists()
    assert mgr.is_fresh("AAPL")

    # Second call loads cached model without retraining
    model2, rep2 = mgr.get_or_train("AAPL", bars=bars, horizon_bars=5)
    assert rep2 is None
    assert model2.is_fitted
