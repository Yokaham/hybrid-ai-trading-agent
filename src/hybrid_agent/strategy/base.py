"""Base strategy interfaces and signal DTOs."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

from hybrid_agent.core.constants import OrderSide
from hybrid_agent.core.models import Bar, InstrumentSpecification, Order, Position


class SignalDirection(str, Enum):
    """Directional conviction emitted by a strategy."""

    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"


@dataclass(frozen=True)
class StrategySignal:
    """Immutable signal metadata produced by a strategy."""

    symbol: str
    timestamp: datetime
    direction: SignalDirection
    confidence: float
    side: OrderSide | None = None
    entry_price: float | None = None
    stop_loss_price: float | None = None
    take_profit_price: float | None = None
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StrategyContext:
    """Point-in-time market and portfolio snapshot passed to strategies."""

    symbol: str
    bar: Bar
    features: Mapping[str, float]
    position: Position | None
    equity: float
    sentiment_score: float = 0.0
    news_confidence: float = 0.0
    news_article_count: int = 0
    htf_trend: int = 0  # +1 higher-timeframe uptrend, -1 downtrend, 0 neutral/not provided
    allow_short: bool = True
    fx_rate: float = 1.0  # account currency per 1 unit of the instrument's profit currency


class BaseStrategy(ABC):
    """Abstract base class for all trading strategies (backtest & paper/live)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable strategy identifier."""
        raise NotImplementedError

    @abstractmethod
    def evaluate(
        self,
        ctx: StrategyContext,
        spec: InstrumentSpecification,
    ) -> StrategySignal | None:
        """Evaluate current market context and optionally emit a directional signal."""
        raise NotImplementedError

    @abstractmethod
    def on_bar(
        self,
        ctx: StrategyContext,
        spec: InstrumentSpecification,
    ) -> Order | None:
        """Produce an executable Order (or None) from the current StrategyContext."""
        raise NotImplementedError

    def reset(self) -> None:
        """Reset any internal strategy state between runs."""
        return
