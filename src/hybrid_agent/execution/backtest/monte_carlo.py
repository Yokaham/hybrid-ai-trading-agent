"""Monte Carlo bootstrap stress-testing for backtest trade sequences."""

import random
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class MonteCarloReport:
    """Distribution summary across N shuffled trade-order equity paths."""

    simulations: int
    trades_per_path: int
    prob_of_profit: float
    p5_return_pct: float
    median_return_pct: float
    p95_return_pct: float
    p95_max_drawdown_pct: float


class MonteCarloValidator:
    """Bootstraps realized trade PnLs to test strategy resilience against sequence risk."""

    def __init__(self, simulations: int = 500, seed: int = 42) -> None:
        if simulations < 10:
            raise ValueError("simulations must be >= 10")
        self.simulations = simulations
        self.seed = seed

    def run(
        self,
        trade_pnls: Sequence[float],
        initial_equity: float = 10_000.0,
    ) -> MonteCarloReport:
        if not trade_pnls:
            raise ValueError("trade_pnls cannot be empty")
        if initial_equity <= 0.0:
            raise ValueError("initial_equity must be positive")

        rng = random.Random(self.seed)
        n = len(trade_pnls)
        returns: list[float] = []
        max_dds: list[float] = []

        for _ in range(self.simulations):
            sampled = rng.choices(trade_pnls, k=n)
            eq = initial_equity
            peak = initial_equity
            worst_dd = 0.0
            for pnl in sampled:
                eq += pnl
                peak = max(peak, eq)
                dd = ((peak - eq) / peak) * 100.0 if peak > 0 else 0.0
                worst_dd = max(worst_dd, dd)
            returns.append(((eq - initial_equity) / initial_equity) * 100.0)
            max_dds.append(worst_dd)

        returns.sort()
        max_dds.sort()
        k = self.simulations
        return MonteCarloReport(
            simulations=k,
            trades_per_path=n,
            prob_of_profit=sum(1 for r in returns if r > 0.0) / k,
            p5_return_pct=returns[max(0, int(0.05 * k))],
            median_return_pct=returns[k // 2],
            p95_return_pct=returns[min(k - 1, int(0.95 * k))],
            p95_max_drawdown_pct=max_dds[min(k - 1, int(0.95 * k))],
        )
