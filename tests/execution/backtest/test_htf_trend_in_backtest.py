"""Tests that backtests apply the same higher-timeframe trend check as the live bot."""

from datetime import UTC, datetime, timedelta

from hybrid_agent.config.settings import AppSettings
from hybrid_agent.core.constants import OrderSide
from hybrid_agent.core.models import Bar, InstrumentSpecification, Order, Timeframe
from hybrid_agent.execution.backtest import BacktestConfig, BacktestRunner
from hybrid_agent.execution.brokers.paper import PaperBroker
from hybrid_agent.execution.live_runner import LiveTradingAgent
from hybrid_agent.risk.policy import RiskEngine
from hybrid_agent.strategy import HybridAIStrategy
from hybrid_agent.strategy.base import (
    BaseStrategy,
    SignalDirection,
    StrategyContext,
    StrategySignal,
)

_SPEC = InstrumentSpecification(
    symbol="XAUUSD", tick_size=0.01, min_volume=1.0, volume_step=1.0, base_currency="XAU"
)
_START = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - timedelta(hours=300)


def _bars() -> list[Bar]:
    """200 falling bars followed by 100 rising ones."""
    prices = [1000.0 - i for i in range(200)] + [800.0 + 3 * i for i in range(100)]
    return [
        Bar(
            symbol="XAUUSD",
            start_time=_START + timedelta(hours=i),
            end_time=_START + timedelta(hours=i + 1),
            open=px,
            high=px + 1,
            low=px - 1,
            close=px,
            volume=1000.0,
        )
        for i, px in enumerate(prices)
    ]


class _Recorder(BaseStrategy):
    def __init__(self) -> None:
        self.trends: dict[datetime, int] = {}

    @property
    def name(self) -> str:
        return "recorder"

    def evaluate(
        self, ctx: StrategyContext, spec: InstrumentSpecification
    ) -> StrategySignal | None:
        return None

    def on_bar(self, ctx: StrategyContext, spec: InstrumentSpecification) -> Order | None:
        self.trends[ctx.bar.end_time] = ctx.htf_trend
        return None


def test_backtest_sees_the_same_trend_as_the_live_bot() -> None:
    bars = _bars()
    backtest = _Recorder()
    BacktestRunner(BacktestConfig(), backtest, _SPEC).run(bars)
    seen = set(backtest.trends.values())
    assert seen == {-1, 0, 1}

    for end in (150, 200, 215, 230, 260, 300):
        history = bars[:end]

        class _Broker(PaperBroker):
            def get_latest_bars(
                self, symbol: str, timeframe: Timeframe, count: int = 120
            ) -> list[Bar]:
                return history[-count:]  # noqa: B023

        live = _Recorder()
        LiveTradingAgent(
            broker=_Broker(specs={"XAUUSD": _SPEC}),
            strategy=live,
            risk_engine=RiskEngine(AppSettings()),
            specs={"XAUUSD": _SPEC},
        ).run_once(["XAUUSD"])
        at = history[-1].end_time
        assert live.trends == {at: backtest.trends[at]}


class _AlwaysBuy(_Recorder):
    """Wants to buy on every bar; records the trend whenever it is allowed to."""

    def evaluate(
        self, ctx: StrategyContext, spec: InstrumentSpecification
    ) -> StrategySignal | None:
        return StrategySignal(
            symbol=ctx.symbol,
            timestamp=ctx.bar.end_time,
            direction=SignalDirection.LONG,
            confidence=0.5,
            side=OrderSide.BUY,
        )


def test_backtest_blocks_trades_against_the_trend() -> None:
    base = _AlwaysBuy()
    BacktestRunner(BacktestConfig(), HybridAIStrategy(base_strategy=base), _SPEC).run(_bars())
    assert set(base.trends.values()) == {0, 1}
    assert len(base.trends) < 300
