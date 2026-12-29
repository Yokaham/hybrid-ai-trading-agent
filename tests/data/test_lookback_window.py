"""Tests that live lookback windows yield enough bars for markets that close overnight."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from hybrid_agent.cli import default_spec
from hybrid_agent.config.settings import AppSettings
from hybrid_agent.core.models import Bar, Timeframe, VolumeType
from hybrid_agent.data.base import HistoricalMarketDataProvider, lookback_start
from hybrid_agent.execution.brokers.paper import PaperBroker
from hybrid_agent.execution.experiment import ExperimentConfig, ForwardExperimentRunner


class _StockHoursProvider(HistoricalMarketDataProvider):
    """Synthetic provider with bars only on weekdays, 14:30-21:00 UTC (US equity session)."""

    @property
    def name(self) -> str:
        return "stock_hours"

    def is_available(self) -> bool:
        return True

    def get_historical_bars(
        self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime
    ) -> list[Bar]:
        bars: list[Bar] = []
        day = start.replace(hour=0, minute=0, second=0, microsecond=0)
        while day < end:
            ts = day + timedelta(hours=14, minutes=30)
            close = day + timedelta(hours=21)
            while day.weekday() < 5 and ts < close:
                if ts >= start and ts + timeframe.timedelta <= end:
                    bars.append(
                        Bar(
                            symbol=symbol,
                            start_time=ts,
                            end_time=ts + timeframe.timedelta,
                            open=100.0,
                            high=101.0,
                            low=99.0,
                            close=100.0,
                            volume=1_000.0,
                            volume_type=VolumeType.REAL_TRADED,
                            timeframe=timeframe,
                        )
                    )
                ts += timeframe.timedelta
            day += timedelta(days=1)
        return bars


@pytest.mark.parametrize(
    "timeframe", [Timeframe.M1, Timeframe.M5, Timeframe.M15, Timeframe.H1, Timeframe.D1]
)
@pytest.mark.parametrize("day_offset", range(7))
def test_lookback_covers_requested_bars_on_every_weekday(
    timeframe: Timeframe, day_offset: int
) -> None:
    end = datetime(2026, 3, 2, 3, 0, tzinfo=UTC) + timedelta(days=day_offset)
    start = lookback_start(end, timeframe, 130)
    bars = _StockHoursProvider().get_historical_bars("AAPL", timeframe, start, end)
    assert len(bars) >= 130


def test_one_minute_lookback_stays_within_yahoo_limit() -> None:
    end = datetime(2026, 3, 2, tzinfo=UTC)
    assert end - lookback_start(end, Timeframe.M1, 130) <= timedelta(days=7)


def test_lookback_rejects_non_positive_count() -> None:
    with pytest.raises(ValueError, match="bar_count must be positive"):
        lookback_start(datetime(2026, 3, 2, tzinfo=UTC), Timeframe.H1, 0)


def test_paper_broker_returns_full_hourly_history_for_stocks() -> None:
    broker = PaperBroker(specs={"AAPL": default_spec("AAPL")}, data_provider=_StockHoursProvider())
    assert len(broker.get_latest_bars("AAPL", Timeframe.H1, count=120)) == 120


def test_experiment_has_enough_hourly_history_for_stocks(tmp_path: Path) -> None:
    config = ExperimentConfig(experiment_id="stock-hours", symbols=("AAPL",), output_dir=tmp_path)
    with ForwardExperimentRunner(
        config,
        specs={"AAPL": default_spec("AAPL")},
        data_provider=_StockHoursProvider(),
        settings=AppSettings(enable_live_trading=False),
    ) as runner:
        runner.run_once()
        assert runner.symbol_status["AAPL"]["status"] != "INSUFFICIENT_HISTORY"
