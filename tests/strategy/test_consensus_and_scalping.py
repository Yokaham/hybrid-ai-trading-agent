"""Unit tests for strict unanimous consensus, HTF trend, ScalpingStrategy, MonteCarlo, and ProfitAllocator."""

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

from hybrid_agent.core.constants import OrderSide
from hybrid_agent.core.models import Bar, InstrumentSpecification
from hybrid_agent.execution.backtest.monte_carlo import MonteCarloValidator
from hybrid_agent.models.profit_allocator import ProfitAllocationConfig, ProfitAllocator
from hybrid_agent.strategy import (
    HybridAIStrategy,
    ScalpingStrategy,
    StrategyContext,
    TrendMomentumStrategy,
    compute_htf_trend,
)


def _spec() -> InstrumentSpecification:
    return InstrumentSpecification(
        symbol="BTCUSD",
        tick_size=0.01,
        contract_size=1.0,
        min_volume=0.01,
        volume_step=0.01,
        price_precision=2,
        profit_currency="USD",
        quote_currency="USD",
        base_currency="BTC",
    )


def _ctx(sentiment: float, news_count: int = 2, htf: int = 1) -> StrategyContext:
    t0 = datetime(2025, 1, 10, 12, 0, tzinfo=UTC)
    bar = Bar(
        symbol="BTCUSD",
        start_time=t0,
        end_time=t0 + timedelta(minutes=15),
        open=50_000.0,
        high=50_200.0,
        low=49_900.0,
        close=50_100.0,
        volume=500.0,
    )
    return StrategyContext(
        symbol="BTCUSD",
        bar=bar,
        features={
            "ema_20": 50_000.0,
            "sma_50": 49_500.0,
            "macd_hist": 25.0,
            "rsi_14": 58.0,
            "atr_14": 150.0,
            "adx_14": 25.0,
        },
        position=None,
        equity=10_000.0,
        sentiment_score=sentiment,
        news_confidence=0.8,
        news_article_count=news_count,
        htf_trend=htf,
    )


def test_unanimous_consensus_requires_all_engines_to_affirm() -> None:
    mock_ml = MagicMock()
    mock_ml.is_fitted = True
    mock_ml.predict_up_probability.return_value = 0.72

    strat = HybridAIStrategy(
        base_strategy=TrendMomentumStrategy(adx_min=15.0),
        ml_model=mock_ml,
        require_unanimous_consensus=True,
    )
    spec = _spec()

    # 1. All 4 engines agree (Tech=LONG, HTF=+1, News=+0.3, ML=0.72) -> APPROVED
    order = strat.on_bar(_ctx(sentiment=0.3, htf=1), spec)
    assert order is not None and order.side == OrderSide.BUY

    # 2. HTF disagrees (-1) -> BLOCKED
    assert strat.on_bar(_ctx(sentiment=0.3, htf=-1), spec) is None

    # 3. News is negative (-0.2) even when ML=0.72 -> BLOCKED
    assert strat.on_bar(_ctx(sentiment=-0.2, htf=1), spec) is None

    # 4. ML disagrees (0.40 < 0.52) -> BLOCKED
    mock_ml.predict_up_probability.return_value = 0.40
    assert strat.on_bar(_ctx(sentiment=0.3, htf=1), spec) is None


def test_scalping_htf_monte_carlo_and_profit_allocator() -> None:
    scalper = ScalpingStrategy()
    order = scalper.on_bar(_ctx(sentiment=0.2, htf=1), _spec())
    assert order is not None and order.side == OrderSide.BUY

    # HTF trend calculation
    t0 = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    up_bars = [
        Bar(
            symbol="BTCUSD",
            start_time=t0 + timedelta(hours=i),
            end_time=t0 + timedelta(hours=i + 1),
            open=100.0 + i,
            high=101.0 + i,
            low=99.5 + i,
            close=100.5 + i,
            volume=100.0,
        )
        for i in range(120)
    ]
    assert compute_htf_trend(up_bars, factor=4) == 1

    # Monte Carlo stress test
    mc = MonteCarloValidator(simulations=200, seed=42).run([120.0, -60.0, 150.0, -50.0, 90.0])
    assert mc.simulations == 200
    assert mc.prob_of_profit > 0.5

    # Profit allocator sweeps crypto gains to stock assets and switches to SCALPING at threshold
    alloc = ProfitAllocator(
        ProfitAllocationConfig(
            sweep_ratio=0.4, min_sweep_amount=100.0, scalping_asset_threshold=15_000.0
        ),
        initial_equity=10_000.0,
    )
    d1 = alloc.evaluate(12_000.0)
    assert d1.sweep_amount == 800.0
    assert d1.stock_asset_reserve == 800.0
    assert d1.recommended_mode == "GROWTH"

    d2 = alloc.evaluate(16_000.0)
    assert d2.recommended_mode == "SCALPING"
