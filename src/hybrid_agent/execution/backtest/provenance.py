"""Neutral provenance and opening-observation module for backtest execution.

Houses ExecutionProvenance, ExecutionTimeBasis, PriorBarVolumeEvidence, and
OpeningMarketObservation without importing from events.py or execution_models.py
to prevent circular imports.
"""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import Enum

from hybrid_agent.core.models import (
    DataProvenance,
    DataSourceType,
    Quote,
    Timeframe,
    VolumeType,
    validate_utc_timestamp,
)


class ExecutionProvenance(str, Enum):
    """Execution origin classification indicating matching evidence source."""

    REAL_QUOTE = "REAL_QUOTE"
    SYNTHETIC_BAR = "SYNTHETIC_BAR"


class ExecutionTimeBasis(str, Enum):
    """Temporal basis for modeled or observed execution timestamps."""

    BAR_OPEN_TIME = "BAR_OPEN_TIME"
    EXCHANGE_QUOTE_TIME = "EXCHANGE_QUOTE_TIME"
    SYNTHETIC_BAR_CONFIRMATION_TIME = "SYNTHETIC_BAR_CONFIRMATION_TIME"
    BAR_CLOSE_TIME = "BAR_CLOSE_TIME"


@dataclass(frozen=True)
class PriorBarVolumeEvidence:
    """Validated prior completed bar volume evidence for opening liquidity checks."""

    symbol: str
    timeframe: Timeframe
    bar_start_time: datetime
    bar_end_time: datetime
    volume: Decimal
    volume_type: VolumeType
    is_synthetic: bool
    provenance: DataProvenance

    def __post_init__(self) -> None:
        if not self.symbol or not self.symbol.strip():
            raise ValueError("PriorBarVolumeEvidence symbol cannot be empty")
        validate_utc_timestamp(self.bar_start_time)
        validate_utc_timestamp(self.bar_end_time)
        if self.bar_end_time <= self.bar_start_time:
            raise ValueError("Prior bar end_time must exceed start_time")
        if self.volume_type != VolumeType.REAL_TRADED:
            raise ValueError(f"Prior volume must be REAL_TRADED, got {self.volume_type}")
        if self.is_synthetic or self.provenance.is_synthetic:
            raise ValueError("Prior volume evidence cannot be synthetic")
        if self.provenance.source_type == DataSourceType.SIMULATED:
            raise ValueError("Prior volume evidence cannot originate from SIMULATED source")
        if not self.volume.is_finite() or self.volume < Decimal(0):
            raise ValueError(f"Invalid prior volume: {self.volume}")


@dataclass(frozen=True)
class OpeningMarketObservation:
    """Validated opening-bar observation carrying only causal opening evidence."""

    symbol: str
    open_price: Decimal
    market_time: datetime
    availability_time: datetime
    market_event_id: str
    provenance: DataProvenance
    prior_volume_evidence: PriorBarVolumeEvidence | None = None
    opening_quote: Quote | None = None

    def __post_init__(self) -> None:
        if not self.symbol or not self.symbol.strip():
            raise ValueError("OpeningMarketObservation symbol cannot be empty")
        if not self.open_price.is_finite() or self.open_price <= Decimal(0):
            raise ValueError("open_price must be positive finite Decimal")
        validate_utc_timestamp(self.market_time)
        validate_utc_timestamp(self.availability_time)
        if self.availability_time < self.market_time:
            raise ValueError("availability_time cannot precede market_time")
        if not self.market_event_id or not self.market_event_id.strip():
            raise ValueError("market_event_id cannot be empty")
        if self.prior_volume_evidence is not None:
            if self.prior_volume_evidence.symbol.upper() != self.symbol.upper():
                raise ValueError("Prior volume symbol mismatch")
            if self.prior_volume_evidence.bar_end_time > self.market_time:
                raise ValueError("Prior bar must complete at or before market_time")
        if self.opening_quote is not None:
            if self.opening_quote.symbol.upper() != self.symbol.upper():
                raise ValueError("Opening quote symbol mismatch")
            if self.opening_quote.timestamp > self.availability_time:
                raise ValueError("Opening quote cannot be newer than availability_time")
            if self.opening_quote.provenance is None or self.opening_quote.provenance.is_synthetic:
                raise ValueError("Opening quote must carry non-synthetic DataProvenance")
