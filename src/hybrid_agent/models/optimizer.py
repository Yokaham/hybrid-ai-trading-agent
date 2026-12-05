"""Rolling walk-forward Optuna parameter optimizer targeting risk-adjusted net profit."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import optuna

from hybrid_agent.core.models import Bar, InstrumentSpecification
from hybrid_agent.execution.backtest.runner import BacktestConfig, BacktestMetrics, BacktestRunner
from hybrid_agent.strategy.base import BaseStrategy
from hybrid_agent.strategy.hybrid_ml import HybridAIStrategy
from hybrid_agent.strategy.scalping import ScalpingStrategy
from hybrid_agent.strategy.trend_momentum import TrendMomentumStrategy

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass(frozen=True)
class OptimizationResult:
    """Best parameters and in-sample / out-of-sample profit metrics."""

    best_params: dict[str, float]
    in_sample_metrics: BacktestMetrics
    out_of_sample_metrics: BacktestMetrics
    trials_completed: int


@dataclass(frozen=True)
class RollingWalkForwardResult:
    """Aggregated metrics across multiple chronological walk-forward folds."""

    strategy_type: str
    folds: tuple[OptimizationResult, ...]
    mean_oos_return_pct: float
    mean_oos_sharpe: float
    worst_oos_drawdown_pct: float


class WalkForwardOptimizer:
    """Tunes strategy parameters with Optuna on train folds and evaluates on unseen test folds."""

    def __init__(
        self,
        config: BacktestConfig,
        spec: InstrumentSpecification,
        *,
        train_ratio: float = 0.7,
        drawdown_penalty: float = 0.5,
        seed: int = 42,
        strategy_type: str = "trend_momentum",
    ) -> None:
        if not (0.3 <= train_ratio <= 0.9):
            raise ValueError(f"train_ratio must be in [0.3, 0.9], got {train_ratio}")
        if strategy_type not in ("trend_momentum", "scalping", "hybrid_ml"):
            raise ValueError(f"Unsupported strategy_type: {strategy_type}")
        self.config = config
        self.spec = spec
        self.train_ratio = train_ratio
        self.drawdown_penalty = drawdown_penalty
        self.seed = seed
        self.strategy_type = strategy_type

    def _build_strategy(self, params: Mapping[str, float]) -> BaseStrategy:
        if self.strategy_type == "scalping":
            return ScalpingStrategy(
                atr_sl_mult=params["atr_sl_mult"],
                atr_tp_mult=params["atr_tp_mult"],
                risk_per_trade_pct=params["risk_per_trade_pct"],
            )
        base = TrendMomentumStrategy(
            adx_min=params["adx_min"],
            atr_sl_mult=params["atr_sl_mult"],
            atr_tp_mult=params["atr_tp_mult"],
            risk_per_trade_pct=params["risk_per_trade_pct"],
        )
        if self.strategy_type == "hybrid_ml":
            return HybridAIStrategy(base_strategy=base, ml_model=None)
        return base

    def _optimize_split(
        self,
        train_bars: Sequence[Bar],
        test_bars: Sequence[Bar],
        n_trials: int,
        sentiment_by_time: Mapping[datetime, float] | None,
    ) -> OptimizationResult:
        def objective(trial: optuna.Trial) -> float:
            params: dict[str, float] = {
                "atr_sl_mult": trial.suggest_float("atr_sl_mult", 1.0, 3.0),
                "atr_tp_mult": trial.suggest_float("atr_tp_mult", 1.5, 5.0),
                "risk_per_trade_pct": trial.suggest_float("risk_per_trade_pct", 0.003, 0.015),
            }
            if self.strategy_type != "scalping":
                params["adx_min"] = trial.suggest_float("adx_min", 12.0, 30.0)
            strat = self._build_strategy(params)
            metrics = BacktestRunner(self.config, strat, self.spec).run(
                train_bars, sentiment_by_time=sentiment_by_time
            )
            return metrics.return_pct - self.drawdown_penalty * metrics.max_drawdown_pct

        sampler = optuna.samplers.TPESampler(seed=self.seed)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=n_trials)

        best_params = dict(study.best_params)
        best_strat = self._build_strategy(best_params)
        in_sample = BacktestRunner(self.config, best_strat, self.spec).run(
            train_bars, sentiment_by_time=sentiment_by_time
        )
        out_of_sample = BacktestRunner(self.config, best_strat, self.spec).run(
            test_bars, sentiment_by_time=sentiment_by_time
        )
        return OptimizationResult(
            best_params=best_params,
            in_sample_metrics=in_sample,
            out_of_sample_metrics=out_of_sample,
            trials_completed=len(study.trials),
        )

    def optimize(
        self,
        bars: Sequence[Bar],
        n_trials: int = 20,
        sentiment_by_time: Mapping[datetime, float] | None = None,
    ) -> OptimizationResult:
        """Optimize strategy parameters on train bars and evaluate on unseen test bars."""
        ordered = sorted(bars, key=lambda b: b.end_time)
        split_idx = int(len(ordered) * self.train_ratio)
        train_bars = ordered[:split_idx]
        test_bars = ordered[split_idx:]
        if len(train_bars) < 60 or len(test_bars) < 30:
            raise ValueError(
                f"Insufficient bars for walk-forward split: train={len(train_bars)}, test={len(test_bars)}"
            )
        return self._optimize_split(train_bars, test_bars, n_trials, sentiment_by_time)

    def optimize_rolling(
        self,
        bars: Sequence[Bar],
        *,
        n_folds: int = 3,
        n_trials: int = 10,
        sentiment_by_time: Mapping[datetime, float] | None = None,
    ) -> RollingWalkForwardResult:
        """Run genuine chronological expanding-window rolling walk-forward optimization."""
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2")
        ordered = sorted(bars, key=lambda b: b.end_time)
        min_train = max(60, int(len(ordered) * 0.4))
        remaining = len(ordered) - min_train
        fold_size = remaining // n_folds
        if fold_size < 30:
            raise ValueError(
                f"Insufficient bars for {n_folds} rolling folds (fold_size={fold_size} < 30)"
            )

        folds: list[OptimizationResult] = []
        for k in range(n_folds):
            train_end = min_train + k * fold_size
            test_end = train_end + fold_size if k < n_folds - 1 else len(ordered)
            folds.append(
                self._optimize_split(
                    ordered[:train_end],
                    ordered[train_end:test_end],
                    n_trials,
                    sentiment_by_time,
                )
            )

        return RollingWalkForwardResult(
            strategy_type=self.strategy_type,
            folds=tuple(folds),
            mean_oos_return_pct=sum(f.out_of_sample_metrics.return_pct for f in folds) / len(folds),
            mean_oos_sharpe=sum(f.out_of_sample_metrics.sharpe_ratio for f in folds) / len(folds),
            worst_oos_drawdown_pct=max(f.out_of_sample_metrics.max_drawdown_pct for f in folds),
        )
