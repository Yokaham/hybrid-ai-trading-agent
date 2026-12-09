"""Tests for Milestone H: runtime reliability (H1) and read-only observability API (H2/H3)."""

import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from hybrid_agent.app.web import WebBotRuntime, make_handler
from hybrid_agent.config.settings import AppSettings
from hybrid_agent.core.models import (
    Bar,
    DataProvenance,
    DataSourceType,
    InstrumentSpecification,
    Timeframe,
    VolumeType,
)
from hybrid_agent.data.base import ProviderConnectionError
from hybrid_agent.execution.experiment import (
    ExperimentConfig,
    ExperimentLockError,
    ForwardExperimentRunner,
)


def _bar(symbol: str, idx: int, px: float, t0: datetime) -> Bar:
    s = t0 + timedelta(hours=idx)
    e = s + timedelta(hours=1)
    return Bar(
        symbol=symbol,
        start_time=s,
        end_time=e,
        open=px,
        high=px + 1.0,
        low=px - 1.0,
        close=px,
        volume=10_000.0,
        volume_type=VolumeType.REAL_TRADED,
        timeframe=Timeframe.H1,
        provenance=DataProvenance(
            source_name="test_hist",
            source_type=DataSourceType.HISTORICAL,
            retrieved_at=e,
            is_synthetic=False,
        ),
    )


def _aapl_spec() -> InstrumentSpecification:
    return InstrumentSpecification(
        symbol="AAPL",
        tick_size=0.01,
        contract_size=1.0,
        min_volume=1.0,
        volume_step=1.0,
        price_precision=2,
        profit_currency="USD",
        quote_currency="USD",
        base_currency="AAPL",
    )


class _ListData:
    def __init__(self, bars: list[Bar]) -> None:
        self._bars = bars

    def get_historical_bars(
        self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime
    ) -> list[Bar]:
        return [b for b in self._bars if b.end_time <= end]


def test_single_instance_lock_rejection_release_and_stale_recovery(tmp_path: Path) -> None:
    now_utc = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    bars = [_bar("AAPL", i, 100.0 + i * 0.2, now_utc - timedelta(hours=65)) for i in range(65)]
    cfg = ExperimentConfig(experiment_id="lock-exp", symbols=("AAPL",), output_dir=tmp_path)
    settings = AppSettings(enable_live_trading=False)

    r1 = ForwardExperimentRunner(
        cfg,
        specs={"AAPL": _aapl_spec()},
        data_provider=_ListData(bars),
        settings=settings,  # type: ignore[arg-type]
    )
    # Simulate another running PID owning the lock
    with (
        patch("hybrid_agent.execution.experiment._is_pid_running", return_value=True),
        pytest.raises(ExperimentLockError, match="already locked"),
    ):
        (tmp_path / "lock-exp" / ".experiment.lock").write_text(
            json.dumps({"pid": 99999999, "acquired_at": now_utc.isoformat()}),
            encoding="utf-8",
        )
        ForwardExperimentRunner(
            cfg,
            specs={"AAPL": _aapl_spec()},
            data_provider=_ListData(bars),
            settings=settings,  # type: ignore[arg-type]
        )

    # Dead PID stale lock is automatically recovered
    (tmp_path / "lock-exp" / ".experiment.lock").write_text(
        json.dumps({"pid": 99999999, "acquired_at": now_utc.isoformat()}),
        encoding="utf-8",
    )
    r1.close()
    r2 = ForwardExperimentRunner(
        cfg,
        specs={"AAPL": _aapl_spec()},
        data_provider=_ListData(bars),
        settings=settings,  # type: ignore[arg-type]
    )
    assert (tmp_path / "lock-exp" / ".experiment.lock").exists()
    r2.close()
    assert not (tmp_path / "lock-exp" / ".experiment.lock").exists()


def test_transient_retry_and_permanent_provider_failure(tmp_path: Path) -> None:
    now_utc = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    bars = [_bar("AAPL", i, 100.0 + i * 0.2, now_utc - timedelta(hours=65)) for i in range(65)]

    class _FlakyProvider:
        def __init__(self) -> None:
            self.calls = 0

        def get_historical_bars(
            self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime
        ) -> list[Bar]:
            self.calls += 1
            if self.calls < 3:
                raise ProviderConnectionError("transient timeout")
            return bars

    cfg = ExperimentConfig(
        experiment_id="retry-exp",
        symbols=("AAPL",),
        output_dir=tmp_path,
        provider_max_retries=3,
        provider_backoff_seconds=0.0,
    )
    settings = AppSettings(enable_live_trading=False)
    flaky = _FlakyProvider()
    with ForwardExperimentRunner(
        cfg,
        specs={"AAPL": _aapl_spec()},
        data_provider=flaky,
        settings=settings,  # type: ignore[arg-type]
    ) as runner:
        runner.run_once()
        assert flaky.calls == 3
        assert runner.symbol_status["AAPL"]["status"] in ("HEALTHY", "NO_NEW_BAR")

    class _PermanentFailProvider:
        def __init__(self) -> None:
            self.calls = 0

        def get_historical_bars(
            self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime
        ) -> list[Bar]:
            self.calls += 1
            raise ValueError("invalid symbol config")

    perm = _PermanentFailProvider()
    cfg2 = ExperimentConfig(
        experiment_id="perm-exp",
        symbols=("AAPL",),
        output_dir=tmp_path,
        provider_max_retries=3,
        provider_backoff_seconds=0.0,
    )
    with ForwardExperimentRunner(
        cfg2,
        specs={"AAPL": _aapl_spec()},
        data_provider=perm,
        settings=settings,  # type: ignore[arg-type]
    ) as runner2:
        runner2.run_once()
        assert perm.calls == 1
        assert runner2.symbol_status["AAPL"]["status"] == "PROVIDER_ERROR"


def test_stale_data_and_no_new_bar_and_graceful_shutdown(tmp_path: Path) -> None:
    now_utc = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    stale_bars = [
        _bar("AAPL", i, 100.0 + i * 0.2, now_utc - timedelta(hours=80)) for i in range(65)
    ]
    cfg = ExperimentConfig(
        experiment_id="stale-exp",
        symbols=("AAPL",),
        output_dir=tmp_path,
        halt_on_stale_data=True,
        stale_data_multiplier=2.5,
    )
    settings = AppSettings(enable_live_trading=False)
    with ForwardExperimentRunner(
        cfg,
        specs={"AAPL": _aapl_spec()},
        data_provider=_ListData(stale_bars),
        settings=settings,  # type: ignore[arg-type]
    ) as runner:
        snaps = runner.run_once()
        assert runner.symbol_status["AAPL"]["status"] == "STALE_DATA"
        assert snaps["strategy_a_technical"].stale_skips == 1
        assert snaps["strategy_a_technical"].total_fills == 0

    fresh_bars = [
        _bar("AAPL", i, 100.0 + i * 0.2, now_utc - timedelta(hours=65)) for i in range(65)
    ]
    cfg2 = ExperimentConfig(experiment_id="shutdown-exp", symbols=("AAPL",), output_dir=tmp_path)
    with ForwardExperimentRunner(
        cfg2,
        specs={"AAPL": _aapl_spec()},
        data_provider=_ListData(fresh_bars),
        settings=settings,  # type: ignore[arg-type]
    ) as r2:
        r2.run_loop(iterations=1, poll_seconds=0.05)
        assert r2.symbol_status["AAPL"]["status"] == "HEALTHY"
        r2.run_once()
        assert r2.symbol_status["AAPL"]["status"] == "NO_NEW_BAR"
        r2.request_shutdown("test_shutdown")
        r2.run_loop(iterations=5, poll_seconds=0.05)
        assert r2.runtime_status == "STOPPED"


def test_observability_http_endpoints_and_incomplete_jsonl(tmp_path: Path) -> None:
    now_utc = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    bars = [_bar("AAPL", i, 100.0 + i * 0.2, now_utc - timedelta(hours=65)) for i in range(65)]
    cfg = ExperimentConfig(experiment_id="obs-exp", symbols=("AAPL",), output_dir=tmp_path)
    settings = AppSettings(enable_live_trading=False)
    with ForwardExperimentRunner(
        cfg,
        specs={"AAPL": _aapl_spec()},
        data_provider=_ListData(bars),
        settings=settings,  # type: ignore[arg-type]
    ) as runner:
        runner.run_once()

    # Append a truncated/incomplete final line to Strategy A's decisions.jsonl
    dec_path = tmp_path / "obs-exp" / "strategy_a_technical" / "decisions.jsonl"
    with dec_path.open("a", encoding="utf-8") as f:
        f.write('{"ts": "2026-12-09T00:00:00+00:00", "broken": ')

    runtime = WebBotRuntime(api_token="test-token", experiments_dir=tmp_path)
    handler_cls = make_handler(runtime)

    def _call_get(path: str) -> tuple[int, str, str]:
        raw_req = f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode()
        rfile = io.BytesIO(raw_req)
        wfile = io.BytesIO()

        class _DummySock:
            def makefile(self, mode: str, *_args: Any, **_kwargs: Any) -> io.BytesIO:
                return rfile if "r" in mode else wfile

            def sendall(self, data: bytes) -> None:
                wfile.write(data)

        handler_cls(_DummySock(), ("127.0.0.1", 12345), None)  # type: ignore[arg-type]
        raw_resp = wfile.getvalue().decode("utf-8")
        head, _, body = raw_resp.partition("\r\n\r\n")
        status_code = int(head.splitlines()[0].split()[1])
        return status_code, head, body

    def _get(path: str) -> tuple[int, dict[str, Any]]:
        status_code, _head, body = _call_get(path)
        return status_code, json.loads(body)

    st, health = _get("/health")
    assert st == 200
    assert health["status"] == "ok"
    assert health["paper_only"] is True
    assert health["enable_live_trading"] is False

    st, exps = _get("/api/v1/experiments")
    assert st == 200
    assert len(exps["experiments"]) == 1

    st, ov = _get("/api/v1/experiments/obs-exp")
    assert st == 200
    assert ov["experiment_id"] == "obs-exp"

    st, strats = _get("/api/v1/experiments/obs-exp/strategies")
    assert st == 200
    assert "strategy_a_technical" in strats["strategies"]
    assert "strategy_b_intel" in strats["strategies"]
    assert "strategy_c_hybrid" in strats["strategies"]

    st, decs = _get(
        "/api/v1/experiments/obs-exp/strategies/strategy_a_technical/decisions?limit=1&offset=0"
    )
    assert st == 200
    assert decs["truncated_tail_ignored"] is True
    assert len(decs["decisions"]) == 1

    st, missing_exp = _get("/api/v1/experiments/does-not-exist")
    assert st == 404
    assert "not found" in str(missing_exp["error"]).lower()

    st, bad_strat = _get("/api/v1/experiments/obs-exp/strategies/bad_strat/decisions")
    assert st == 404
    assert "invalid strategy" in str(bad_strat["error"]).lower()

    st, _head, html = _call_get("/")
    assert st == 200
    assert "PAPER TRADING ONLY" in html
    assert "Strategy A vs B vs C" in html
