"""Continuous experience store recording live/paper [chart + news] observations for retraining."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from hybrid_agent.core.models import validate_utc_timestamp


@dataclass(frozen=True)
class MarketExperienceRecord:
    """Single point-in-time observation pairing chart features, news features, and close price."""

    symbol: str
    timestamp: datetime
    close_price: float
    features: dict[str, float]


class ExperienceStore:
    """Append-only JSONL store enabling continuous model improvement as live news+price arrive."""

    def __init__(self, path: str | Path = "./data/market_data/experience.jsonl") -> None:
        self.path = Path(path)

    def append(
        self,
        *,
        symbol: str,
        timestamp: datetime,
        close_price: float,
        features: Mapping[str, float],
    ) -> None:
        utc_ts = validate_utc_timestamp(timestamp)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "symbol": symbol.strip().upper(),
            "timestamp": utc_ts.isoformat(),
            "close_price": float(close_price),
            "features": {str(k): float(v) for k, v in features.items()},
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")

    def load(self, symbol: str | None = None) -> list[MarketExperienceRecord]:
        if not self.path.exists():
            return []
        clean_sym = symbol.strip().upper() if symbol else None
        records: list[MarketExperienceRecord] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                text = line.strip()
                if not text:
                    continue
                raw = json.loads(text)
                rec_sym = str(raw["symbol"]).upper()
                if clean_sym is not None and rec_sym != clean_sym:
                    continue
                records.append(
                    MarketExperienceRecord(
                        symbol=rec_sym,
                        timestamp=datetime.fromisoformat(raw["timestamp"]),
                        close_price=float(raw["close_price"]),
                        features={str(k): float(v) for k, v in raw["features"].items()},
                    )
                )
        records.sort(key=lambda r: r.timestamp)
        return records

    def record_outcome(
        self,
        *,
        symbol: str,
        timestamp: datetime,
        realized_pnl: float,
        win: bool,
        regime: str = "UNKNOWN",
    ) -> None:
        """Record realized trade outcome for drift and performance tracking."""
        utc_ts = validate_utc_timestamp(timestamp)
        outcome_path = self.path.with_suffix(".outcomes.jsonl")
        outcome_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "symbol": symbol.strip().upper(),
            "timestamp": utc_ts.isoformat(),
            "realized_pnl": float(realized_pnl),
            "win": bool(win),
            "regime": regime,
        }
        with outcome_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")

    def compute_rolling_win_rate(self, symbol: str | None = None, window: int = 20) -> float | None:
        """Compute rolling win rate over recent realized trade outcomes."""
        outcome_path = self.path.with_suffix(".outcomes.jsonl")
        if not outcome_path.exists():
            return None
        clean_sym = symbol.strip().upper() if symbol else None
        wins: list[bool] = []
        with outcome_path.open("r", encoding="utf-8") as f:
            for line in f:
                text = line.strip()
                if not text:
                    continue
                raw = json.loads(text)
                if clean_sym is not None and str(raw["symbol"]).upper() != clean_sym:
                    continue
                wins.append(bool(raw["win"]))
        if not wins:
            return None
        recent = wins[-max(1, window) :]
        return sum(1 for w in recent if w) / len(recent)

    def detect_drift(
        self, symbol: str | None = None, *, window: int = 20, min_win_rate: float = 0.35
    ) -> bool:
        """Return True when rolling win rate falls below min_win_rate."""
        wr = self.compute_rolling_win_rate(symbol, window=window)
        if wr is None:
            return False
        return wr < min_win_rate
