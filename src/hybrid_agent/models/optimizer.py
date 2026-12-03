"""Walk-forward Optuna parameter optimizer targeting risk-adjusted net profit."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import optuna

from hybrid_agent.core.models import Bar, InstrumentSpecification
from hybrid_agent.execution.backtest.runner import BacktestConfig, BacktestMetrics, BacktestRunner
from hybrid_agent.strategy.trend_momentum import TrendMomentumStrategy

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass(frozen=True)
class OptimizationResult:
    """Best parameters and in-sample / out-of-sample profit metrics."""

    best_params: dict[str, float]
    in_sample_metrics: BacktestMetrics
    out_of_sample_metrics: BacktestMetrics
    trials_completed: int


class WalkForwardOptimizer:
    """Tunes strategy parameters with Optuna on train bars and evaluates on unseen test bars."""

    def __init__(
        self,
        config: BacktestConfig,
        spec: InstrumentSpecification,
        *,
        train_ratio: float = 0.7,
        drawdown_penalty: float = 0.5,
        seed: int = 42,
    ) -> None:
        if not (0.3 <= train_ratio <= 0.9):
            raise ValueError(f"train_ratio must be in [0.3, 0.9], got {train_ratio}")
        self.config = config
        self.spec = spec
        self.train_ratio = train_ratio
        self.drawdown_penalty = drawdown_penalty
        self.seed = seed

    def optimize(
        self,
        bars: Sequence[Bar],
        n_trials: int = 20,
        sentiment_by_time: Mapping[datetime, float] | None = None,
    ) -> OptimizationResult:
        """Optimize TrendMomentumStrategy parameters for risk-adjusted net profit."""
        ordered = sorted(bars, key=lambda b: b.end_time)
        split_idx = int(len(ordered) * self.train_ratio)
        train_bars = ordered[:split_idx]
        test_bars = ordered[split_idx:]
        if len(train_bars) < 60 or len(test_bars) < 30:
            raise ValueError(
                f"Insufficient bars for walk-forward split: train={len(train_bars)}, test={len(test_bars)}"
            )

        def objective(trial: optuna.Trial) -> float:
            adx_min = trial.suggest_float("adx_min", 12.0, 30.0)
            atr_sl_mult = trial.suggest_float("atr_sl_mult", 1.0, 3.0)
            atr_tp_mult = trial.suggest_float("atr_tp_mult", 1.5, 5.0)
            risk_pct = trial.suggest_float("risk_per_trade_pct", 0.003, 0.015)

            strat = TrendMomentumStrategy(
                adx_min=adx_min,
                atr_sl_mult=atr_sl_mult,
                atr_tp_mult=atr_tp_mult,
                risk_per_trade_pct=risk_pct,
            )
            metrics = BacktestRunner(self.config, strat, self.spec).run(
                train_bars, sentiment_by_time=sentiment_by_time
            )
            # Penalize heavy drawdown so optimizer avoids reckless leverage
            return metrics.return_pct - self.drawdown_penalty * metrics.max_drawdown_pct

        sampler = optuna.samplers.TPESampler(seed=self.seed)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=n_trials)

        best_params = dict(study.best_params)
        best_strat = TrendMomentumStrategy(
            adx_min=best_params["adx_min"],
            atr_sl_mult=best_params["atr_sl_mult"],
            atr_tp_mult=best_params["atr_tp_mult"],
            risk_per_trade_pct=best_params["risk_per_trade_pct"],
        )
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
