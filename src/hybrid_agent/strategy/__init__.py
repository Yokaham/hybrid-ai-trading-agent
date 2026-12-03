"""Strategy orchestration and alpha composition package."""

from hybrid_agent.strategy.base import (
    BaseStrategy,
    SignalDirection,
    StrategyContext,
    StrategySignal,
)
from hybrid_agent.strategy.hybrid_ml import HybridAIStrategy
from hybrid_agent.strategy.scalping import ScalpingStrategy, compute_htf_trend
from hybrid_agent.strategy.trend_momentum import TrendMomentumStrategy

__all__ = [
    "BaseStrategy",
    "HybridAIStrategy",
    "ScalpingStrategy",
    "SignalDirection",
    "StrategyContext",
    "StrategySignal",
    "TrendMomentumStrategy",
    "compute_htf_trend",
]
