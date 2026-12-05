"""Statistical validation tests for BacktestMetrics annualization, Monte Carlo, and rolling walk-forward."""

from datetime import UTC, datetime

from hybrid_agent.core.models import (
    Bar,
    DataProvenance,
    DataSourceType,
    InstrumentSpecification,
    Timeframe,
    VolumeType,
)
from hybrid_agent.execution.backtest.runner import (
    BacktestConfig,
    BacktestRunner,
    compute_annualization_factor,
)
from hybrid_agent.models.optimizer import WalkForwardOptimizer
from hybrid_agent.strategy.trend_momentum import TrendMomentumStrategy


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


def _bars(symbol: str, tf: Timeframe, count: int) -> list[Bar]:
    t0 = datetime(2025, 1, 1, tzinfo=UTC)
    prov = DataProvenance(
        source_name="stat_test",
        source_type=DataSourceType.HISTORICAL,
        retrieved_at=t0,
        is_synthetic=False,
    )
    out: list[Bar] = []
    px = 100.0
    for i in range(count):
        s = t0 + tf.timedelta * i
        e = s + tf.timedelta
        delta = 0.6 if (i % 12 < 8) else -0.35
        o = px
        c = max(10.0, px + delta)
        h = max(o, c) + 0.4
        low_p = min(o, c) - 0.4
        px = c
        out.append(
            Bar(
                symbol=symbol,
                start_time=s,
                end_time=e,
                open=o,
                high=h,
                low=low_p,
                close=c,
                volume=1000.0,
                volume_type=VolumeType.REAL_TRADED,
                timeframe=tf,
                provenance=prov,
            )
        )
    return out


def test_annualization_factor_varies_by_timeframe_and_asset() -> None:
    d1_eq = _bars("AAPL", Timeframe.D1, 10)
    d1_btc = _bars("BTC-USD", Timeframe.D1, 10)
    h1_eq = _bars("AAPL", Timeframe.H1, 10)
    h1_btc = _bars("BTC-USD", Timeframe.H1, 10)

    assert compute_annualization_factor(d1_eq, "AAPL") == 252.0
    assert compute_annualization_factor(d1_btc, "BTC-USD") == 365.0
    assert compute_annualization_factor(h1_eq, "AAPL") > 252.0
    assert compute_annualization_factor(h1_btc, "BTC-USD") == 365.0 * 24.0


def test_backtest_metrics_includes_sortino_calmar_bh_and_monte_carlo() -> None:
    bars = _bars("AAPL", Timeframe.D1, 140)
    runner = BacktestRunner(
        config=BacktestConfig(initial_cash=10_000.0, commission_rate=0.0002, spread_bps=2.0),
        strategy=TrendMomentumStrategy(adx_min=10.0),
        spec=_spec("AAPL"),
    )
    m = runner.run(bars)
    assert m.buy_and_hold_return_pct > 0.0
    assert isinstance(m.sortino_ratio, float)
    assert isinstance(m.calmar_ratio, float)
    assert isinstance(m.profit_factor, float)
    assert isinstance(m.expectancy, float)
    if m.closed_trades >= 2:
        assert m.monte_carlo is not None
        assert m.monte_carlo.simulations == 200


def test_rolling_walk_forward_optimizer() -> None:
    bars = _bars("AAPL", Timeframe.D1, 160)
    opt = WalkForwardOptimizer(
        config=BacktestConfig(initial_cash=10_000.0),
        spec=_spec("AAPL"),
        strategy_type="trend_momentum",
    )
    res = opt.optimize_rolling(bars, n_folds=2, n_trials=3)
    assert len(res.folds) == 2
    assert isinstance(res.mean_oos_return_pct, float)
    assert isinstance(res.mean_oos_sharpe, float)
    assert res.worst_oos_drawdown_pct >= 0.0
