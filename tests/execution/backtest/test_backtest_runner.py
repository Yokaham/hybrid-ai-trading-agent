"""End-to-end integration tests for BacktestRunner."""

from datetime import UTC, datetime, timedelta

from hybrid_agent.core.models import Bar, InstrumentSpecification
from hybrid_agent.execution.backtest import (
    AccountingClassification,
    BacktestConfig,
    BacktestRunner,
)
from hybrid_agent.strategy import TrendMomentumStrategy


def _generate_trending_bars(n: int = 120) -> list[Bar]:
    """Generate a synthetic series with realistic wave pullbacks in an uptrend then downtrend."""
    t0 = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    bars: list[Bar] = []
    price = 100.0
    for i in range(n):
        if i < 75:
            # Uptrend with periodic pullbacks every 4th bar so RSI stays in healthy trend zone
            drift = -0.35 if (i % 4 == 3) else 0.55
        else:
            # Downtrend with periodic bounces
            drift = 0.35 if (i % 4 == 3) else -0.65
        open_p = price
        close_p = max(10.0, price + drift)
        high_p = max(open_p, close_p) + 0.4
        low_p = min(open_p, close_p) - 0.4
        bars.append(
            Bar(
                symbol="XAUUSD",
                start_time=t0 + timedelta(hours=i),
                end_time=t0 + timedelta(hours=i + 1),
                open=round(open_p, 2),
                high=round(high_p, 2),
                low=round(low_p, 2),
                close=round(close_p, 2),
                volume=1000.0,
            )
        )
        price = close_p
    return bars


def test_backtest_runner_executes_trades_and_tracks_metrics() -> None:
    spec = InstrumentSpecification(
        symbol="XAUUSD",
        tick_size=0.01,
        contract_size=1.0,
        min_volume=1.0,
        volume_step=1.0,
        price_precision=2,
        profit_currency="USD",
        quote_currency="USD",
        base_currency="XAU",
    )
    config = BacktestConfig(
        initial_cash=10_000.0,
        account_currency="USD",
        accounting_classification=AccountingClassification.LINEAR_CFD,
        commission_rate=0.0002,
        spread_bps=2.0,
        allow_short=True,
    )
    strategy = TrendMomentumStrategy(adx_min=15.0)
    runner = BacktestRunner(config=config, strategy=strategy, spec=spec)

    bars = _generate_trending_bars(120)
    metrics = runner.run(bars)

    assert metrics.symbol == "XAUUSD"
    assert metrics.total_bars == 120
    assert len(metrics.equity_curve) == 120
    assert metrics.total_fills >= 2
    assert metrics.closed_trades >= 1
    assert metrics.final_equity > 0.0
    assert 0.0 <= metrics.win_rate <= 1.0
    assert metrics.max_drawdown_pct >= 0.0
