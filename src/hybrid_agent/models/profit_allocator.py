"""Capital allocation & profit-sweeping tracker (Crypto profits -> Stock assets -> Scalping mode)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ProfitAllocationConfig:
    """Rules for sweeping trading profits into long-term stock assets and switching to scalping."""

    sweep_ratio: float = (
        0.40  # Sweep 40% of realized profit above high-water mark into stock reserve
    )
    min_sweep_amount: float = 100.0
    scalping_asset_threshold: float = 25_000.0


@dataclass(frozen=True)
class AllocationDecision:
    """Snapshot of current capital phase and recommended sweep action."""

    trading_equity: float
    stock_asset_reserve: float
    total_assets: float
    sweep_amount: float
    recommended_mode: str  # "GROWTH" or "SCALPING"


class ProfitAllocator:
    """Tracks realized profit sweeps from crypto/CFD trading into stock assets."""

    def __init__(
        self, config: ProfitAllocationConfig | None = None, initial_equity: float = 10_000.0
    ) -> None:
        self.config = config or ProfitAllocationConfig()
        self.high_water_equity = initial_equity
        self.stock_asset_reserve = 0.0

    def evaluate(self, current_trading_equity: float) -> AllocationDecision:
        sweep = 0.0
        gain = current_trading_equity - self.high_water_equity
        if gain > 0.0:
            candidate = gain * self.config.sweep_ratio
            if candidate >= self.config.min_sweep_amount:
                sweep = round(candidate, 2)
                self.stock_asset_reserve += sweep
                self.high_water_equity = current_trading_equity - sweep

        effective_trading = current_trading_equity - sweep
        total = effective_trading + self.stock_asset_reserve
        mode = "SCALPING" if total >= self.config.scalping_asset_threshold else "GROWTH"
        return AllocationDecision(
            trading_equity=effective_trading,
            stock_asset_reserve=self.stock_asset_reserve,
            total_assets=total,
            sweep_amount=sweep,
            recommended_mode=mode,
        )
