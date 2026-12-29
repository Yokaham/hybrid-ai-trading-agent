"""Three-strategy isolated forward paper-trading experiment runner."""

import importlib.metadata
import json
import logging
import math
import os
import signal
import socket
import sys
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Self

from hybrid_agent.config.settings import AppSettings
from hybrid_agent.core.constants import CurrencyConversionError, OrderStatus
from hybrid_agent.core.models import Bar, InstrumentSpecification, Timeframe
from hybrid_agent.data.base import (
    HistoricalMarketDataProvider,
    ProviderConnectionError,
    ProviderRateLimitError,
    lookback_start,
)
from hybrid_agent.data.news import BaseNewsProvider
from hybrid_agent.data.providers.yahoo import YahooFinanceHistoricalProvider
from hybrid_agent.execution.backtest.portfolio import AccountingClassification, LedgerEntryType
from hybrid_agent.execution.backtest.runner import compute_annualization_factor
from hybrid_agent.execution.brokers.paper import PaperBroker
from hybrid_agent.execution.fx import currency_converter_for
from hybrid_agent.features.chart_features import ChartFeatureExtractor
from hybrid_agent.features.sentiment import (
    BaseSentimentScorer,
    FinancialLexiconSentimentScorer,
)
from hybrid_agent.models.signal_model import LightGBMSignalModel
from hybrid_agent.risk.policy import RiskEngine
from hybrid_agent.strategy.base import BaseStrategy, SignalDirection, StrategyContext
from hybrid_agent.strategy.hybrid_ml import HybridAIStrategy
from hybrid_agent.strategy.scalping import compute_htf_trend
from hybrid_agent.strategy.trend_momentum import TrendMomentumStrategy

logger = logging.getLogger(__name__)
EXPERIMENT_STATE_SCHEMA_VERSION = 1


def _get_software_version() -> str:
    try:
        return importlib.metadata.version("hybrid-ai-trading-agent")
    except importlib.metadata.PackageNotFoundError:
        return "0.1.0"


class ExperimentLockError(RuntimeError):
    """Raised when an experiment directory is already owned by another running process."""


def _is_pid_running(pid: int) -> bool:
    """Return True if a process with the given PID is currently alive."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        process_query_limited = 0x1000
        still_active = 259
        handle = kernel32.OpenProcess(process_query_limited, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return int(exit_code.value) == still_active
            return False
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


class ExperimentLock:
    """Single-instance OS/PID lockfile for an experiment directory."""

    def __init__(self, exp_dir: Path, experiment_id: str) -> None:
        self.exp_dir = exp_dir
        self.experiment_id = experiment_id
        self.lock_path = exp_dir / ".experiment.lock"
        self.acquired = False

    def acquire(self) -> None:
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "experiment_id": self.experiment_id,
                "pid": os.getpid(),
                "hostname": socket.gethostname(),
                "acquired_at": datetime.now(UTC).isoformat(),
            },
            indent=2,
        )
        for _attempt in range(2):
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                try:
                    os.write(fd, payload.encode("utf-8"))
                finally:
                    os.close(fd)
                self.acquired = True
                return
            except FileExistsError:
                owner_pid = -1
                acquired_at = "unknown"
                try:
                    existing = json.loads(self.lock_path.read_text(encoding="utf-8"))
                    owner_pid = int(existing.get("pid", -1))
                    acquired_at = str(existing.get("acquired_at", "unknown"))
                except Exception:  # noqa: BLE001
                    owner_pid = -1
                if owner_pid != os.getpid() and _is_pid_running(owner_pid):
                    raise ExperimentLockError(
                        f"Experiment '{self.experiment_id}' is already locked by running PID "
                        f"{owner_pid} (acquired {acquired_at})"
                    )
                if owner_pid == os.getpid() and self.acquired:
                    return
                logger.warning(
                    "Removing stale lockfile for experiment '%s' (dead PID %s)",
                    self.experiment_id,
                    owner_pid,
                )
                self.lock_path.unlink(missing_ok=True)
        raise ExperimentLockError(
            f"Unable to acquire single-instance lock for experiment '{self.experiment_id}'"
        )

    def release(self) -> None:
        if not self.acquired:
            return
        try:
            if self.lock_path.exists():
                try:
                    existing = json.loads(self.lock_path.read_text(encoding="utf-8"))
                    if int(existing.get("pid", -1)) == os.getpid():
                        self.lock_path.unlink(missing_ok=True)
                except Exception:  # noqa: BLE001
                    self.lock_path.unlink(missing_ok=True)
        finally:
            self.acquired = False


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration for a 3-strategy parallel forward paper-trading experiment."""

    experiment_id: str = "forward_ab_c"
    symbols: tuple[str, ...] = ("AAPL", "NVDA", "BTC-USD")
    timeframe: Timeframe = Timeframe.H1
    initial_cash: float = 10_000.0
    account_currency: str = "USD"
    accounting_classification: AccountingClassification = AccountingClassification.LINEAR_CFD
    commission_rate: float = 0.0002
    spread_bps: float = 2.0
    fixed_slippage: float = 0.0
    allow_short: bool = True
    bar_lookback: int = 120
    output_dir: Path = Path("data/experiments")
    provider_max_retries: int = 3
    provider_backoff_seconds: float = 1.0
    stale_data_multiplier: float = 2.5
    max_staleness_seconds: float | None = None
    halt_on_stale_data: bool = False


@dataclass(frozen=True)
class StrategyMetricsSnapshot:
    """Comparable performance and decision telemetry for one isolated strategy."""

    strategy_id: str
    strategy_name: str
    starting_capital: float
    current_equity: float
    cash_balance: float
    realized_pnl: float
    unrealized_pnl: float
    net_return_pct: float
    win_rate: float
    profit_factor: float
    max_drawdown_pct: float
    avg_winning_trade: float
    avg_losing_trade: float
    closed_trades: int
    total_fills: int
    gross_exposure: float
    transaction_costs: float
    sharpe_ratio: float
    decision_counts: dict[str, int]
    delayed_observations: int = 0
    stale_skips: int = 0


@dataclass
class _StrategySlot:
    strategy_id: str
    strategy_name: str
    use_intelligence: bool
    use_ml: bool
    strategy: BaseStrategy
    broker: PaperBroker
    risk_engine: RiskEngine
    peak_equity: float
    day_open_equity: float
    current_day: date
    max_drawdown_pct: float
    equity_history: list[float]
    decision_counts: dict[str, int]
    last_bar_end: dict[str, datetime]
    total_fills: int
    delayed_observations: int
    stale_skips: int = 0


class ForwardExperimentRunner:
    """Runs Strategy A (Technical), B (Technical+Intel), and C (Hybrid AI) in strict isolation."""

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        specs: Mapping[str, InstrumentSpecification],
        data_provider: HistoricalMarketDataProvider | None = None,
        news_provider: BaseNewsProvider | None = None,
        sentiment_scorer: BaseSentimentScorer | None = None,
        ml_models: Mapping[str, LightGBMSignalModel] | None = None,
        ml_model: LightGBMSignalModel | None = None,
        settings: AppSettings | None = None,
        resume: bool = True,
    ) -> None:
        self.config = config
        self.specs = {k.upper(): v for k, v in specs.items()}
        self.data_provider = data_provider or YahooFinanceHistoricalProvider()
        self.news_provider = news_provider
        self.sentiment_scorer = sentiment_scorer or FinancialLexiconSentimentScorer()
        self.settings = settings or AppSettings(account_currency=config.account_currency)
        self.exp_dir = Path(config.output_dir) / config.experiment_id
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.exp_dir / "state.json"
        self._lock = ExperimentLock(self.exp_dir, config.experiment_id)
        self._lock.acquire()
        self._shutdown_event = threading.Event()
        self._shutdown_reason: str | None = None
        self._shutdown_at: str | None = None
        self.runtime_status: str = "INITIALIZED"
        self.last_observation_at: str | None = None
        self.symbol_status: dict[str, dict[str, Any]] = {}

        # Strict per-symbol ML model registry (never share one symbol's model across others)
        self.ml_models: dict[str, LightGBMSignalModel] = {
            k.upper(): v for k, v in (ml_models or {}).items()
        }
        if ml_model is not None and len(config.symbols) == 1 and not self.ml_models:
            self.ml_models[config.symbols[0].upper()] = ml_model

        self.model_registry: dict[str, dict[str, Any]] = {}
        for raw_sym in config.symbols:
            sym = raw_sym.upper()
            m = self.ml_models.get(sym)
            if m is None or not m.is_fitted:
                self.model_registry[sym] = {"status": "UNAVAILABLE"}
            else:
                meta = m.metadata
                self.model_registry[sym] = {
                    "status": "LOADED",
                    "version": meta.model_version if meta else "unversioned",
                    "timeframe": meta.timeframe if meta else config.timeframe.value,
                    "dataset_hash": meta.dataset_hash if meta else "",
                    "val_accuracy": meta.val_accuracy if meta else None,
                }

        self.slots: dict[str, _StrategySlot] = {}
        strat_defs: list[tuple[str, str, bool, bool, BaseStrategy]] = [
            (
                "strategy_a_technical",
                "Strategy A (Technical)",
                False,
                False,
                TrendMomentumStrategy(),
            ),
            (
                "strategy_b_intel",
                "Strategy B (Technical + Market Intel)",
                True,
                False,
                HybridAIStrategy(base_strategy=TrendMomentumStrategy(), ml_model=None),
            ),
            (
                "strategy_c_hybrid",
                "Strategy C (Hybrid AI)",
                True,
                True,
                HybridAIStrategy(base_strategy=TrendMomentumStrategy(), ml_model=None),
            ),
        ]
        today = datetime.now(UTC).date()
        for sid, sname, use_intel, use_ml, strat in strat_defs:
            (self.exp_dir / sid).mkdir(parents=True, exist_ok=True)
            broker = PaperBroker(
                initial_cash=config.initial_cash,
                account_currency=config.account_currency,
                accounting_classification=config.accounting_classification,
                specs=self.specs,
                data_provider=self.data_provider,
                commission_rate=config.commission_rate,
                spread_bps=config.spread_bps,
                fixed_slippage=config.fixed_slippage,
            )
            risk = RiskEngine(
                settings=self.settings,
                converter=currency_converter_for(broker, config.account_currency),
            )
            self.slots[sid] = _StrategySlot(
                strategy_id=sid,
                strategy_name=sname,
                use_intelligence=use_intel,
                use_ml=use_ml,
                strategy=strat,
                broker=broker,
                risk_engine=risk,
                peak_equity=config.initial_cash,
                day_open_equity=config.initial_cash,
                current_day=today,
                max_drawdown_pct=0.0,
                equity_history=[config.initial_cash],
                decision_counts={
                    "LONG": 0,
                    "SHORT": 0,
                    "HOLD": 0,
                    "RISK_REJECTED": 0,
                    "RESERVATION_REJECTED": 0,
                    "ML_MODEL_UNAVAILABLE": 0,
                    "STALE_DATA_SKIPPED": 0,
                },
                last_bar_end={},
                total_fills=0,
                delayed_observations=0,
                stale_skips=0,
            )

        try:
            if resume and self.state_path.exists():
                self._restore_state()
                self.runtime_status = "RESUMED"
        except Exception:
            self._lock.release()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def request_shutdown(self, reason: str = "manual") -> None:
        """Signal the runner to stop after the current step and persist state."""
        self._shutdown_reason = reason
        self._shutdown_at = datetime.now(UTC).isoformat()
        self.runtime_status = "STOPPING"
        self._shutdown_event.set()
        logger.info("Shutdown requested for '%s' (%s)", self.config.experiment_id, reason)

    def close(self) -> None:
        """Persist final state and release single-instance lock."""
        try:
            if self.runtime_status in ("INITIALIZED", "RESUMED", "RUNNING", "STOPPING"):
                self.runtime_status = "STOPPED"
            if self._shutdown_at is None:
                self._shutdown_at = datetime.now(UTC).isoformat()
                self._shutdown_reason = self._shutdown_reason or "closed"
            self._save_state()
        finally:
            self._lock.release()

    def run_loop(
        self,
        *,
        iterations: int | None = None,
        poll_seconds: float = 60.0,
    ) -> dict[str, StrategyMetricsSnapshot]:
        """Run bounded or continuous forward paper-trading iterations with graceful shutdown."""
        prev_int: Any = None
        prev_term: Any = None
        installed_signals = False
        if threading.current_thread() is threading.main_thread():

            def _handle_sig(signum: int, _frame: Any) -> None:
                self.request_shutdown(f"signal:{signum}")

            prev_int = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, _handle_sig)
            if hasattr(signal, "SIGTERM"):
                prev_term = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGTERM, _handle_sig)
            installed_signals = True

        last_snaps: dict[str, StrategyMetricsSnapshot] = {}
        step = 0
        try:
            while not self._shutdown_event.is_set():
                if iterations is not None and step >= iterations:
                    break
                last_snaps = self.run_once()
                step += 1
                if iterations is not None and step >= iterations:
                    break
                self._shutdown_event.wait(max(0.05, poll_seconds))
        finally:
            if installed_signals:
                signal.signal(signal.SIGINT, prev_int)
                if hasattr(signal, "SIGTERM") and prev_term is not None:
                    signal.signal(signal.SIGTERM, prev_term)
            if self._shutdown_event.is_set():
                self.runtime_status = "STOPPED"
                if not last_snaps:
                    last_snaps = self._build_snapshots({})
                self._save_state()
                self._write_reports(last_snaps)
                logger.info(
                    "Experiment '%s' shut down cleanly at %s (%s)",
                    self.config.experiment_id,
                    self._shutdown_at,
                    self._shutdown_reason,
                )
        return last_snaps

    def _log_decision(self, strategy_id: str, payload: dict[str, Any]) -> None:
        path = self.exp_dir / strategy_id / "decisions.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")

    def _save_state(self) -> None:
        payload: dict[str, Any] = {
            "schema_version": EXPERIMENT_STATE_SCHEMA_VERSION,
            "software_version": _get_software_version(),
            "saved_at": datetime.now(UTC).isoformat(),
            "runtime_status": self.runtime_status,
            "shutdown_reason": self._shutdown_reason,
            "shutdown_at": self._shutdown_at,
            "last_observation_at": self.last_observation_at,
            "symbol_status": self.symbol_status,
            "config": {
                "experiment_id": self.config.experiment_id,
                "symbols": list(self.config.symbols),
                "timeframe": self.config.timeframe.value,
                "initial_cash": self.config.initial_cash,
                "account_currency": self.config.account_currency,
                "accounting_classification": self.config.accounting_classification.value,
                "commission_rate": self.config.commission_rate,
                "spread_bps": self.config.spread_bps,
                "fixed_slippage": self.config.fixed_slippage,
                "allow_short": self.config.allow_short,
            },
            "model_registry": self.model_registry,
            "slots": {
                sid: {
                    "peak_equity": slot.peak_equity,
                    "day_open_equity": slot.day_open_equity,
                    "current_day": slot.current_day.isoformat(),
                    "max_drawdown_pct": slot.max_drawdown_pct,
                    "equity_history": list(slot.equity_history),
                    "decision_counts": dict(slot.decision_counts),
                    "last_bar_end": {s: ts.isoformat() for s, ts in slot.last_bar_end.items()},
                    "total_fills": slot.total_fills,
                    "delayed_observations": slot.delayed_observations,
                    "stale_skips": slot.stale_skips,
                    "strategy_order_counter": getattr(
                        getattr(slot.strategy, "base_strategy", slot.strategy),
                        "_order_counter",
                        0,
                    ),
                    "broker_state": slot.broker.snapshot_paper_state(),
                }
                for sid, slot in self.slots.items()
            },
        }
        tmp_path = self.exp_dir / f"state_{uuid.uuid4().hex}.tmp"
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.state_path)

    def _restore_state(self) -> None:
        raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        if raw.get("schema_version") != EXPERIMENT_STATE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported experiment state schema: {raw.get('schema_version')}")
        saved_cfg = raw.get("config") or {}
        if (
            saved_cfg.get("experiment_id")
            and saved_cfg["experiment_id"] != self.config.experiment_id
        ):
            raise ValueError(
                f"Experiment ID mismatch on resume: {saved_cfg['experiment_id']} != {self.config.experiment_id}"
            )
        if saved_cfg.get("timeframe") and saved_cfg["timeframe"] != self.config.timeframe.value:
            raise ValueError(
                f"Timeframe mismatch on resume: {saved_cfg['timeframe']} != {self.config.timeframe.value}"
            )
        saved_slots = raw.get("slots") or {}
        for sid, slot in self.slots.items():
            sdata = saved_slots.get(sid)
            if not sdata:
                continue
            slot.peak_equity = float(sdata["peak_equity"])
            slot.day_open_equity = float(sdata["day_open_equity"])
            slot.current_day = date.fromisoformat(sdata["current_day"])
            slot.max_drawdown_pct = float(sdata["max_drawdown_pct"])
            slot.equity_history = [float(x) for x in sdata.get("equity_history") or []]
            slot.decision_counts.update(
                {str(k): int(v) for k, v in (sdata.get("decision_counts") or {}).items()}
            )
            slot.last_bar_end = {
                str(sym): datetime.fromisoformat(str(ts))
                for sym, ts in (sdata.get("last_bar_end") or {}).items()
            }
            slot.total_fills = int(sdata.get("total_fills", 0))
            slot.delayed_observations = int(sdata.get("delayed_observations", 0))
            slot.stale_skips = int(sdata.get("stale_skips", 0))
            target_strat = getattr(slot.strategy, "base_strategy", slot.strategy)
            if hasattr(target_strat, "_order_counter") and "strategy_order_counter" in sdata:
                target_strat._order_counter = int(sdata["strategy_order_counter"])
            if "broker_state" in sdata:
                slot.broker.restore_paper_state(sdata["broker_state"])

    def _fetch_bars_with_retry(
        self, sym: str, tf: Timeframe, start: datetime, end: datetime
    ) -> list[Bar]:
        """Fetch historical bars with bounded exponential backoff on transient failures."""
        max_attempts = max(1, int(self.config.provider_max_retries))
        base_backoff = max(0.0, float(self.config.provider_backoff_seconds))
        for attempt in range(max_attempts):
            try:
                return self.data_provider.get_historical_bars(sym, tf, start, end)
            except (
                ProviderConnectionError,
                ProviderRateLimitError,
                TimeoutError,
                ConnectionError,
                OSError,
            ) as exc:
                logger.warning(
                    "Transient provider error for %s (attempt %d/%d): %s",
                    sym,
                    attempt + 1,
                    max_attempts,
                    exc,
                )
                if attempt + 1 >= max_attempts:
                    raise
                if base_backoff > 0.0:
                    time.sleep(base_backoff * (2**attempt))
            except Exception as exc:
                logger.error("Permanent provider error for %s: %s", sym, exc)
                raise
        return []

    def run_once(self) -> dict[str, StrategyMetricsSnapshot]:
        """Fetch one shared market+news snapshot and step all 3 strategies independently."""
        now_utc = datetime.now(UTC)
        tf = self.config.timeframe
        self.runtime_status = "RUNNING"
        stale_threshold = (
            float(self.config.max_staleness_seconds)
            if self.config.max_staleness_seconds is not None
            else tf.timedelta.total_seconds() * float(self.config.stale_data_multiplier)
        )

        # 1. Fetch identical market data & intelligence once per symbol
        shared_bars: dict[str, list[Bar]] = {}
        shared_intel: dict[str, tuple[float, float, int]] = {}
        for raw_sym in self.config.symbols:
            sym = raw_sym.upper()
            if sym not in self.specs:
                continue
            start = lookback_start(now_utc, tf, max(self.config.bar_lookback + 10, 65))
            try:
                bars = self._fetch_bars_with_retry(sym, tf, start, now_utc)
            except Exception as exc:  # noqa: BLE001
                self.symbol_status[sym] = {
                    "status": "PROVIDER_ERROR",
                    "error": str(exc),
                    "checked_at": now_utc.isoformat(),
                }
                continue
            closed = [b for b in bars if b.end_time <= now_utc] or bars[:-1]
            if len(closed) < 55:
                self.symbol_status[sym] = {
                    "status": "INSUFFICIENT_HISTORY",
                    "bar_count": len(closed),
                    "checked_at": now_utc.isoformat(),
                }
                continue
            latest = closed[-1]
            lag_seconds = max(0.0, (now_utc - latest.end_time).total_seconds())
            is_delayed = lag_seconds > tf.timedelta.total_seconds() * 1.5
            is_stale = lag_seconds > stale_threshold
            self.last_observation_at = now_utc.isoformat()
            prov = latest.provenance
            self.symbol_status[sym] = {
                "status": "STALE_DATA" if is_stale else ("DELAYED" if is_delayed else "HEALTHY"),
                "latest_bar_end": latest.end_time.isoformat(),
                "checked_at": now_utc.isoformat(),
                "lag_seconds": round(lag_seconds, 2),
                "stale_threshold_seconds": round(stale_threshold, 2),
                "is_synthetic": bool(prov.is_synthetic) if prov else False,
                "source_type": prov.source_type.value if prov else "UNKNOWN",
                "source_name": prov.source_name if prov else "unknown",
            }
            shared_bars[sym] = closed

            s_score, s_conf, s_cnt = 0.0, 0.0, 0
            if self.news_provider is not None:
                try:
                    articles = self.news_provider.fetch_news(sym, limit=15)
                    res = self.sentiment_scorer.score_articles(sym, articles, as_of=now_utc)
                    s_score, s_conf, s_cnt = res.score, res.confidence, res.article_count
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Shared news fetch failed for %s: %s", sym, exc)
            shared_intel[sym] = (s_score, s_conf, s_cnt)

        # 2. Step each strategy completely independently
        for slot in self.slots.values():
            for sym, closed_bars in shared_bars.items():
                latest_bar = closed_bars[-1]
                prev_end = slot.last_bar_end.get(sym)
                if prev_end is not None and latest_bar.end_time <= prev_end:
                    if (
                        sym in self.symbol_status
                        and self.symbol_status[sym].get("status") == "HEALTHY"
                    ):
                        self.symbol_status[sym]["status"] = "NO_NEW_BAR"
                    continue

                lag_seconds = max(0.0, (now_utc - latest_bar.end_time).total_seconds())
                is_delayed = lag_seconds > tf.timedelta.total_seconds() * 1.5
                is_stale = lag_seconds > stale_threshold
                if self.config.halt_on_stale_data and is_stale:
                    slot.stale_skips += 1
                    slot.decision_counts["STALE_DATA_SKIPPED"] = (
                        slot.decision_counts.get("STALE_DATA_SKIPPED", 0) + 1
                    )
                    self._log_decision(
                        slot.strategy_id,
                        {
                            "ts": latest_bar.end_time.isoformat(),
                            "received_at": now_utc.isoformat(),
                            "symbol": sym,
                            "decision": "STALE_DATA_SKIPPED",
                            "reason": (
                                f"Observation lag {lag_seconds:.1f}s exceeds threshold "
                                f"{stale_threshold:.1f}s"
                            ),
                            "is_delayed": True,
                            "is_stale": True,
                            "observation_lag_seconds": lag_seconds,
                            "equity": slot.broker.get_equity(),
                        },
                    )
                    continue

                # Match resting orders against ALL unseen closed bars in chronological order
                unseen = (
                    [b for b in closed_bars if b.end_time > prev_end]
                    if prev_end is not None
                    else [latest_bar]
                )
                for b in unseen:
                    fills = slot.broker.process_bar(b)
                    slot.total_fills += fills
                if is_delayed:
                    slot.delayed_observations += 1

                eq = slot.broker.get_equity()
                slot.equity_history.append(eq)
                slot.peak_equity = max(slot.peak_equity, eq)
                if latest_bar.end_time.date() != slot.current_day:
                    slot.current_day = latest_bar.end_time.date()
                    slot.day_open_equity = max(1e-9, eq)
                dd_frac = max(0.0, (slot.peak_equity - eq) / slot.peak_equity)
                slot.max_drawdown_pct = max(slot.max_drawdown_pct, dd_frac * 100.0)
                daily_loss = max(0.0, (slot.day_open_equity - eq) / slot.day_open_equity)

                slot.last_bar_end[sym] = latest_bar.end_time

                # Strategy C: explicit per-symbol ML check (never substitute another symbol's model)
                if slot.use_ml:
                    sym_model = self.ml_models.get(sym)
                    if sym_model is None or not sym_model.is_fitted:
                        slot.decision_counts["ML_MODEL_UNAVAILABLE"] += 1
                        self._log_decision(
                            slot.strategy_id,
                            {
                                "ts": latest_bar.end_time.isoformat(),
                                "received_at": now_utc.isoformat(),
                                "symbol": sym,
                                "decision": "ML_MODEL_UNAVAILABLE",
                                "ml_status": "UNAVAILABLE",
                                "is_delayed": is_delayed,
                                "observation_lag_seconds": lag_seconds,
                                "equity": eq,
                            },
                        )
                        continue
                    assert isinstance(slot.strategy, HybridAIStrategy)
                    slot.strategy.ml_model = sym_model

                fe = ChartFeatureExtractor()
                feats: dict[str, float] = {}
                for b in closed_bars:
                    feats = fe.update(b)

                s_score, s_conf, s_cnt = (
                    shared_intel[sym] if slot.use_intelligence else (0.0, 0.0, 0)
                )
                open_pos = {p.symbol: p for p in slot.broker.get_positions()}.get(sym)
                spec = self.specs[sym]
                try:
                    fx_rate = slot.risk_engine.converter.convert(
                        1.0, spec.profit_currency, self.config.account_currency
                    )
                except CurrencyConversionError as exc:
                    slot.decision_counts["RISK_REJECTED"] += 1
                    self._log_decision(
                        slot.strategy_id,
                        {
                            "ts": latest_bar.end_time.isoformat(),
                            "received_at": now_utc.isoformat(),
                            "symbol": sym,
                            "decision": "RISK_REJECTED",
                            "reason": f"No usable exchange rate: {exc}",
                            "is_delayed": is_delayed,
                            "observation_lag_seconds": lag_seconds,
                            "equity": eq,
                        },
                    )
                    continue
                ctx = StrategyContext(
                    symbol=sym,
                    bar=latest_bar,
                    features=feats,
                    position=open_pos,
                    equity=eq,
                    sentiment_score=s_score,
                    news_confidence=s_conf,
                    news_article_count=s_cnt,
                    htf_trend=compute_htf_trend(closed_bars),
                    allow_short=self.config.allow_short,
                    fx_rate=fx_rate,
                )
                sig = slot.strategy.evaluate(ctx, spec)
                proposed = slot.strategy.on_bar(ctx, spec)

                if proposed is None:
                    slot.decision_counts["HOLD"] += 1
                    self._log_decision(
                        slot.strategy_id,
                        {
                            "ts": latest_bar.end_time.isoformat(),
                            "received_at": now_utc.isoformat(),
                            "symbol": sym,
                            "decision": "HOLD",
                            "close": float(latest_bar.close),
                            "sentiment": s_score,
                            "is_delayed": is_delayed,
                            "observation_lag_seconds": lag_seconds,
                            "equity": eq,
                        },
                    )
                    continue

                check = slot.risk_engine.evaluate_order(
                    order=proposed,
                    portfolio_equity=eq,
                    current_drawdown_pct=dd_frac,
                    daily_loss_pct=daily_loss,
                    instrument_spec=spec,
                    reference_price=float(latest_bar.close),
                )
                if not check.approved:
                    slot.decision_counts["RISK_REJECTED"] += 1
                    self._log_decision(
                        slot.strategy_id,
                        {
                            "ts": latest_bar.end_time.isoformat(),
                            "received_at": now_utc.isoformat(),
                            "symbol": sym,
                            "decision": "RISK_REJECTED",
                            "reason": check.reason,
                            "is_delayed": is_delayed,
                            "observation_lag_seconds": lag_seconds,
                            "equity": eq,
                        },
                    )
                    continue

                proposed.transition_to(OrderStatus.APPROVED, timestamp=latest_bar.end_time)
                try:
                    slot.broker.submit_order(proposed)
                except Exception as exc:  # noqa: BLE001
                    slot.decision_counts["RESERVATION_REJECTED"] += 1
                    self._log_decision(
                        slot.strategy_id,
                        {
                            "ts": latest_bar.end_time.isoformat(),
                            "received_at": now_utc.isoformat(),
                            "symbol": sym,
                            "decision": "RESERVATION_REJECTED",
                            "reason": str(exc),
                            "is_delayed": is_delayed,
                            "observation_lag_seconds": lag_seconds,
                            "equity": eq,
                        },
                    )
                    continue

                dir_key = (
                    sig.direction.value
                    if sig is not None and sig.direction != SignalDirection.FLAT
                    else proposed.side.value
                )
                slot.decision_counts[dir_key] = slot.decision_counts.get(dir_key, 0) + 1
                self._log_decision(
                    slot.strategy_id,
                    {
                        "ts": latest_bar.end_time.isoformat(),
                        "received_at": now_utc.isoformat(),
                        "symbol": sym,
                        "decision": dir_key,
                        "order_id": proposed.id,
                        "qty": proposed.quantity,
                        "sl": proposed.stop_loss_price,
                        "tp": proposed.take_profit_price,
                        "sentiment": s_score,
                        "is_delayed": is_delayed,
                        "observation_lag_seconds": lag_seconds,
                        "equity": eq,
                    },
                )

        snapshots = self._build_snapshots(shared_bars)
        self._save_state()
        self._write_reports(snapshots)
        return snapshots

    def _build_snapshots(
        self, shared_bars: Mapping[str, Sequence[Bar]]
    ) -> dict[str, StrategyMetricsSnapshot]:
        out: dict[str, StrategyMetricsSnapshot] = {}
        sample_bars = next(iter(shared_bars.values()), [])
        sample_sym = self.config.symbols[0] if self.config.symbols else "AAPL"
        ann_factor = compute_annualization_factor(sample_bars, sample_sym)

        for sid, slot in self.slots.items():
            eq = slot.broker.get_equity()
            cash = slot.broker.get_cash_balance()
            positions = slot.broker.get_positions()
            unrealized = sum(p.unrealized_pnl for p in positions)
            closed_trade_records = slot.broker.get_closed_trades()
            trade_pnls = [float(t["pnl"]) for t in closed_trade_records]
            realized = sum(trade_pnls)
            gross_exp = float(
                sum(
                    (
                        slot.broker.to_account_currency(
                            r.quantity * r.current_price * r.contract_size, r.profit_currency
                        )
                        for r in slot.broker.portfolio.positions.get_open_records()
                    ),
                    Decimal(0),
                )
            )
            tx_costs = float(
                sum(
                    (
                        slot.broker.to_account_currency(abs(e.amount), e.currency)
                        for e in slot.broker.portfolio.ledger.get_entries()
                        if e.entry_type == LedgerEntryType.COMMISSION
                    ),
                    Decimal(0),
                )
            )

            wins = [p for p in trade_pnls if p > 0]
            losses = [p for p in trade_pnls if p < 0]
            closed_cnt = len(trade_pnls)
            win_rate = len(wins) / closed_cnt if closed_cnt > 0 else 0.0
            gross_p = sum(wins)
            gross_l = abs(sum(losses))
            pf = (gross_p / gross_l) if gross_l > 1e-12 else (gross_p if gross_p > 0 else 0.0)
            avg_win = sum(wins) / len(wins) if wins else 0.0
            avg_loss = sum(losses) / len(losses) if losses else 0.0

            rets = [
                (slot.equity_history[i] - slot.equity_history[i - 1]) / slot.equity_history[i - 1]
                for i in range(1, len(slot.equity_history))
                if slot.equity_history[i - 1] > 0
            ]
            sharpe = 0.0
            if len(rets) > 1:
                mean_r = sum(rets) / len(rets)
                var_r = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
                std_r = math.sqrt(var_r)
                if std_r > 1e-12:
                    sharpe = (mean_r / std_r) * math.sqrt(ann_factor)

            out[sid] = StrategyMetricsSnapshot(
                strategy_id=sid,
                strategy_name=slot.strategy_name,
                starting_capital=self.config.initial_cash,
                current_equity=eq,
                cash_balance=cash,
                realized_pnl=realized,
                unrealized_pnl=unrealized,
                net_return_pct=((eq - self.config.initial_cash) / self.config.initial_cash) * 100.0,
                win_rate=win_rate,
                profit_factor=pf,
                max_drawdown_pct=slot.max_drawdown_pct,
                avg_winning_trade=avg_win,
                avg_losing_trade=avg_loss,
                closed_trades=closed_cnt,
                total_fills=slot.total_fills,
                gross_exposure=gross_exp,
                transaction_costs=tx_costs,
                sharpe_ratio=sharpe,
                decision_counts=dict(slot.decision_counts),
                delayed_observations=slot.delayed_observations,
                stale_skips=slot.stale_skips,
            )
        return out

    def _write_reports(self, snapshots: Mapping[str, StrategyMetricsSnapshot]) -> None:
        json_path = self.exp_dir / "report.json"
        md_path = self.exp_dir / "report.md"
        payload = {
            "experiment_id": self.config.experiment_id,
            "software_version": _get_software_version(),
            "generated_at": datetime.now(UTC).isoformat(),
            "runtime_status": self.runtime_status,
            "data_provider": type(self.data_provider).__name__,
            "data_mode": "HISTORICAL_POLLING_PAPER",
            "last_observation_at": self.last_observation_at,
            "symbol_status": self.symbol_status,
            "timeframe": self.config.timeframe.value,
            "symbols": list(self.config.symbols),
            "execution_assumptions": {
                "initial_cash": self.config.initial_cash,
                "account_currency": self.config.account_currency,
                "accounting_classification": self.config.accounting_classification.value,
                "commission_rate": self.config.commission_rate,
                "spread_bps": self.config.spread_bps,
                "fixed_slippage": self.config.fixed_slippage,
                "allow_short": self.config.allow_short,
            },
            "instrument_specs": {
                sym: {
                    "tick_size": spec.tick_size,
                    "contract_size": spec.contract_size,
                    "min_volume": spec.min_volume,
                    "volume_step": spec.volume_step,
                    "price_precision": spec.price_precision,
                    "profit_currency": spec.profit_currency,
                }
                for sym, spec in self.specs.items()
            },
            "model_registry": self.model_registry,
            "strategies": {k: asdict(v) for k, v in snapshots.items()},
        }
        tmp_json = self.exp_dir / f"report_{uuid.uuid4().hex}.tmp"
        tmp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_json, json_path)

        lines = [
            f"# Forward Paper-Trading Experiment: `{self.config.experiment_id}`",
            f"- **Software Version:** `{payload['software_version']}` | **Provider:** `{payload['data_provider']}`",
            f"- **Symbols:** {', '.join(self.config.symbols)} | **Timeframe:** `{self.config.timeframe.value}`",
            f"- **Assumptions:** cash=${self.config.initial_cash:,.2f}, commission={self.config.commission_rate:.4%}, spread={self.config.spread_bps} bps, slippage=${self.config.fixed_slippage}",
            "",
            "| Strategy | Equity | Net Return | Realized P&L | Unrealized P&L | Trades | Win Rate | PF | Max DD | Costs | Sharpe | Delayed |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for s in snapshots.values():
            lines.append(
                f"| {s.strategy_name} | ${s.current_equity:,.2f} | {s.net_return_pct:+.2f}% | "
                f"${s.realized_pnl:+,.2f} | ${s.unrealized_pnl:+,.2f} | {s.closed_trades} | "
                f"{s.win_rate:.1%} | {s.profit_factor:.2f} | {s.max_drawdown_pct:.2f}% | "
                f"${s.transaction_costs:,.2f} | {s.sharpe_ratio:.2f} | {s.delayed_observations} |"
            )
        tmp_md = self.exp_dir / f"report_{uuid.uuid4().hex}.tmp"
        tmp_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp_md, md_path)
