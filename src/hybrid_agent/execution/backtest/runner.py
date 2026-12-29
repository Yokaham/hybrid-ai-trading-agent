"""Event-driven historical backtest runner delegating to EngineCoordinator (Rev 3.9)."""

import math
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any

from hybrid_agent.config.settings import AppSettings
from hybrid_agent.core.models import (
    Bar,
    DataProvenance,
    DataSourceType,
    InstrumentSpecification,
    Order,
    VolumeType,
)
from hybrid_agent.execution.backtest.clock import SimulationClock
from hybrid_agent.execution.backtest.commission import (
    PercentageCommissionModel,
    ZeroCommissionModel,
)
from hybrid_agent.execution.backtest.coordinator import (
    CoordinatorPolicyConfig,
    EngineCoordinator,
)
from hybrid_agent.execution.backtest.event_queue import EventQueue
from hybrid_agent.execution.backtest.events import (
    MarketBarClosedEvent,
    MarketBarOpenedEvent,
)
from hybrid_agent.execution.backtest.fill_engine import FillEngine
from hybrid_agent.execution.backtest.liquidity import (
    DefaultLiquidityModel,
    MissingBarVolumePolicy,
)
from hybrid_agent.execution.backtest.monte_carlo import MonteCarloReport, MonteCarloValidator
from hybrid_agent.execution.backtest.order_manager import OrderManager
from hybrid_agent.execution.backtest.portfolio import (
    AccountingClassification,
    BacktestCurrencyAdapter,
    FXRateObservation,
    Portfolio,
    TimestampedCurrencyConverter,
)
from hybrid_agent.execution.backtest.provenance import (
    OpeningMarketObservation,
    PriorBarVolumeEvidence,
)
from hybrid_agent.execution.backtest.risk_tracker import PortfolioRiskTracker
from hybrid_agent.execution.backtest.slippage import FixedSlippageModel, ZeroSlippageModel
from hybrid_agent.execution.backtest.spread import SyntheticBarSpreadModel
from hybrid_agent.execution.fx import FX_MAX_AGE, own_price_rates
from hybrid_agent.features.chart_features import ChartFeatureExtractor
from hybrid_agent.risk.policy import RiskEngine, SimpleFixedRateConverter
from hybrid_agent.strategy.base import BaseStrategy, StrategyContext
from hybrid_agent.strategy.scalping import DEFAULT_BAR_LOOKBACK, compute_htf_trend


@dataclass(frozen=True)
class BacktestConfig:
    """Configuration for a deterministic historical backtest run."""

    initial_cash: float = 10_000.0
    account_currency: str = "USD"
    accounting_classification: AccountingClassification = AccountingClassification.LINEAR_CFD
    max_risk_per_trade_pct: float = 0.01
    max_position_size_pct: float = 0.10
    max_daily_loss_pct: float = 0.03
    max_drawdown_limit_pct: float = 0.10
    commission_rate: float = 0.0
    spread_bps: float = 2.0
    fixed_slippage: float = 0.0
    allow_short: bool = True
    # Milestone 3B.5 Revision 3.9 Owner Policy Decisions
    aggregate_portfolio_risk_limit_pct: float | None = 0.05
    opening_liquidity_overrun_policy: str | None = "PRIOR_BAR_REAL_TRADED_PROXY"
    stop_loss_only_brackets_allowed: bool | None = True
    short_cfd_mandatory_protective_stop: bool | None = True
    daily_loss_reset_boundary: str | None = "UTC_MIDNIGHT"
    # Rates to account_currency; only needed when the instrument's own price does not provide them
    fx_rates: tuple[FXRateObservation, ...] = ()


@dataclass(frozen=True)
class BacktestMetrics:
    """Summary performance and risk metrics from a completed backtest."""

    symbol: str
    total_bars: int
    total_fills: int
    closed_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    initial_equity: float
    final_equity: float
    net_profit: float
    return_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    equity_curve: tuple[tuple[datetime, float], ...]
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    profit_factor: float = 0.0
    expectancy: float = 0.0
    buy_and_hold_return_pct: float = 0.0
    monte_carlo: MonteCarloReport | None = None


def compute_annualization_factor(bars: Sequence[Bar], symbol: str) -> float:
    """Compute observation annualization factor from bar timeframe and asset calendar."""
    sym = symbol.upper()
    is_crypto = any(tok in sym for tok in ("BTC", "ETH", "SOL", "USDT", "-USD"))
    trading_days = 365.0 if is_crypto else 252.0
    if not bars:
        return trading_days
    tf_seconds = bars[0].timeframe.timedelta.total_seconds()
    if tf_seconds <= 0:
        return trading_days
    hours_per_day = 24.0 if (is_crypto or len(sym) == 6) else 6.5
    bars_per_day = max(1.0, (hours_per_day * 3600.0) / tf_seconds)
    if tf_seconds >= 86400:
        return trading_days / max(1.0, tf_seconds / 86400.0)
    return trading_days * bars_per_day


class _BarMarketDataSource:
    """Adapts a historical bar sequence to MarketDataEventSource."""

    def __init__(self, bars: Sequence[Bar]) -> None:
        self._bars = list(bars)

    def __iter__(self) -> Iterator[MarketBarClosedEvent | MarketBarOpenedEvent]:
        prev_bar: Bar | None = None
        for idx, bar in enumerate(self._bars):
            prior_ev: PriorBarVolumeEvidence | None = None
            if (
                prev_bar is not None
                and prev_bar.volume_type == VolumeType.REAL_TRADED
                and not prev_bar.is_synthetic
                and prev_bar.provenance is not None
                and not prev_bar.provenance.is_synthetic
                and prev_bar.provenance.source_type != DataSourceType.SIMULATED
            ):
                prior_ev = PriorBarVolumeEvidence(
                    symbol=prev_bar.symbol,
                    timeframe=prev_bar.timeframe,
                    bar_start_time=prev_bar.start_time,
                    bar_end_time=prev_bar.end_time,
                    volume=Decimal(str(prev_bar.volume)),
                    volume_type=prev_bar.volume_type,
                    is_synthetic=prev_bar.is_synthetic,
                    provenance=prev_bar.provenance,
                )
            prov = bar.provenance or DataProvenance(
                source_name="backtest",
                source_type=DataSourceType.SIMULATED,
                retrieved_at=bar.start_time,
                is_synthetic=bar.is_synthetic,
            )
            obs = OpeningMarketObservation(
                symbol=bar.symbol,
                open_price=Decimal(str(bar.open)),
                market_time=bar.start_time,
                availability_time=bar.start_time,
                market_event_id=f"open-{idx}-{bar.start_time.isoformat()}",
                provenance=prov,
                prior_volume_evidence=prior_ev,
            )
            yield MarketBarOpenedEvent(timestamp=bar.start_time, observation=obs)
            yield MarketBarClosedEvent(timestamp=bar.end_time, bar=bar)
            prev_bar = bar

    def reset(self) -> None:
        return None


class _ChartFeaturePipelineAdapter:
    """Adapts ChartFeatureExtractor to FeaturePipelineProtocol."""

    def __init__(self) -> None:
        self._extractor = ChartFeatureExtractor()
        self._last_bar: Bar | None = None

    def on_bar_closed(self, bar: Bar, timestamp: datetime) -> Mapping[str, Any]:
        self._last_bar = bar
        feats: dict[str, Any] = dict(self._extractor.update(bar))
        feats["__bar__"] = bar
        return feats

    def reset(self) -> None:
        self._extractor = ChartFeatureExtractor()
        self._last_bar = None


class _BaseStrategyAdapter:
    """Adapts BaseStrategy to EngineCoordinator StrategyProtocol."""

    def __init__(
        self,
        strategy: BaseStrategy,
        spec: InstrumentSpecification,
        portfolio: Portfolio,
        sentiment_by_time: Mapping[datetime, float] | None,
        allow_short: bool,
    ) -> None:
        self._strategy = strategy
        self._spec = spec
        self._portfolio = portfolio
        self._sentiment_by_time = sentiment_by_time or {}
        self._allow_short = allow_short
        self._recent_bars: deque[Bar] = deque(maxlen=DEFAULT_BAR_LOOKBACK)

    def on_features(
        self, symbol: str, features: Mapping[str, Any], timestamp: datetime
    ) -> Sequence[Order]:
        bar = features.get("__bar__")
        if not isinstance(bar, Bar):
            return ()
        self._recent_bars.append(bar)
        clean_feats = {k: float(v) for k, v in features.items() if k != "__bar__"}
        equity = float(self._portfolio.get_total_equity(as_of=timestamp))
        fx = self._portfolio.currency_converter.convert(
            Decimal(1), self._spec.profit_currency, self._portfolio.account_currency, timestamp
        )
        ctx = StrategyContext(
            symbol=symbol,
            bar=bar,
            features=clean_feats,
            position=self._portfolio.positions.get_position(symbol),
            equity=equity,
            sentiment_score=self._sentiment_by_time.get(bar.end_time, 0.0),
            htf_trend=compute_htf_trend(list(self._recent_bars)),
            allow_short=self._allow_short,
            fx_rate=float(fx.effective_rate),
        )
        proposed = self._strategy.on_bar(ctx, self._spec)
        return (proposed,) if proposed is not None else ()

    def reset(self) -> None:
        self._strategy.reset()
        self._recent_bars.clear()


class BacktestRunner:
    """Coordinates bar-by-bar backtesting through EngineCoordinator (Rev 3.9)."""

    def __init__(
        self,
        config: BacktestConfig,
        strategy: BaseStrategy,
        spec: InstrumentSpecification,
    ) -> None:
        self.config = config
        self.strategy = strategy
        self.spec = spec

    def run(
        self,
        bars: Sequence[Bar],
        sentiment_by_time: Mapping[datetime, float] | None = None,
    ) -> BacktestMetrics:
        """Execute a deterministic backtest through EngineCoordinator."""
        if not bars:
            raise ValueError("Cannot run backtest on empty bar sequence")

        ordered_bars = sorted(bars, key=lambda b: b.end_time)
        symbol = self.spec.symbol.upper()
        acct_curr = self.config.account_currency.upper()

        clock = SimulationClock()
        event_queue = EventQueue(clock=clock)
        converter = TimestampedCurrencyConverter(
            default_max_age=FX_MAX_AGE, pivot_currency=acct_curr
        )
        converter.add_rates(
            list(self.config.fx_rates or own_price_rates(ordered_bars, self.spec, acct_curr))
        )
        portfolio = Portfolio(
            account_currency=acct_curr,
            currency_converter=converter,
        )

        settings = AppSettings(
            account_currency=acct_curr,
            max_risk_per_trade_pct=min(0.05, self.config.max_risk_per_trade_pct),
            max_position_size_pct=min(1.0, self.config.max_position_size_pct),
            max_daily_loss_pct=min(0.10, self.config.max_daily_loss_pct),
            max_drawdown_limit_pct=min(0.20, self.config.max_drawdown_limit_pct),
        )
        risk_converter = BacktestCurrencyAdapter(converter, clock)
        if self.spec.profit_currency == acct_curr and self.spec.quote_currency == acct_curr:
            risk_engine = RiskEngine(
                settings=settings,
                converter=SimpleFixedRateConverter({acct_curr: 1.0}),
            )
        else:
            risk_engine = RiskEngine(settings=settings, converter=risk_converter)

        comm_model = (
            PercentageCommissionModel(
                self.config.commission_rate, acct_curr, charge_in_quote_currency=True
            )
            if self.config.commission_rate > 0
            else ZeroCommissionModel()
        )
        spread_model = SyntheticBarSpreadModel(
            percentage_spread=Decimal(str(self.config.spread_bps)) / Decimal(10000)
        )
        slip_model = (
            FixedSlippageModel(fixed_slippage=Decimal(str(self.config.fixed_slippage)))
            if self.config.fixed_slippage > 0
            else ZeroSlippageModel()
        )
        liq_model = DefaultLiquidityModel(
            missing_bar_volume_policy=MissingBarVolumePolicy.UNLIMITED_WITH_DIAGNOSTIC
        )
        fill_engine = FillEngine(
            spread_model=spread_model,
            slippage_model=slip_model,
            commission_model=comm_model,
            liquidity_model=liq_model,
            instrument_specs={symbol: self.spec},
        )
        order_manager = OrderManager()
        risk_tracker = PortfolioRiskTracker(
            commission_model=comm_model,
            aggregate_portfolio_risk_limit_pct=self.config.aggregate_portfolio_risk_limit_pct,
            short_cfd_mandatory_protective_stop=bool(
                self.config.short_cfd_mandatory_protective_stop
            ),
            stop_loss_only_brackets_allowed=bool(self.config.stop_loss_only_brackets_allowed),
            daily_loss_reset_boundary=str(self.config.daily_loss_reset_boundary or "UTC_MIDNIGHT"),
        )

        policy_cfg = CoordinatorPolicyConfig(
            initial_cash=Decimal(str(self.config.initial_cash)),
            account_currency=acct_curr,
            aggregate_portfolio_risk_limit_pct=self.config.aggregate_portfolio_risk_limit_pct,
            opening_liquidity_overrun_policy=self.config.opening_liquidity_overrun_policy,
            stop_loss_only_brackets_allowed=self.config.stop_loss_only_brackets_allowed,
            short_cfd_mandatory_protective_stop=self.config.short_cfd_mandatory_protective_stop,
            daily_loss_reset_boundary=self.config.daily_loss_reset_boundary,
        )

        coordinator = EngineCoordinator(
            config=policy_cfg,
            clock=clock,
            event_queue=event_queue,
            market_source=_BarMarketDataSource(ordered_bars),
            instrument_specs={symbol: self.spec},
            accounting_map={symbol: self.config.accounting_classification},
            feature_pipeline=_ChartFeaturePipelineAdapter(),
            strategy=_BaseStrategyAdapter(
                self.strategy,
                self.spec,
                portfolio,
                sentiment_by_time,
                self.config.allow_short,
            ),
            order_manager=order_manager,
            fill_engine=fill_engine,
            portfolio=portfolio,
            risk_engine=risk_engine,
            risk_tracker=risk_tracker,
            stage_intrabar_bars=True,
        )
        coordinator.initialize()
        result = coordinator.run()

        equity_curve = list(result.equity_curve)
        final_equity = result.final_equity
        net_profit = final_equity - self.config.initial_cash
        return_pct = (net_profit / self.config.initial_cash) * 100.0

        trade_pnls = result.realized_trade_pnls
        wins = sum(1 for p in trade_pnls if p > 0)
        losses = sum(1 for p in trade_pnls if p < 0)
        closed_trades = len(trade_pnls)
        win_rate = (wins / closed_trades) if closed_trades > 0 else 0.0

        returns = [
            (equity_curve[i][1] - equity_curve[i - 1][1]) / equity_curve[i - 1][1]
            for i in range(1, len(equity_curve))
            if equity_curve[i - 1][1] > 0
        ]
        ann_factor = compute_annualization_factor(ordered_bars, symbol)
        sharpe = 0.0
        sortino = 0.0
        if len(returns) > 1:
            mean_r = sum(returns) / len(returns)
            var_r = sum((r - mean_r) ** 2 for r in returns) / (len(returns) - 1)
            std_r = math.sqrt(var_r)
            if std_r > 1e-12:
                sharpe = (mean_r / std_r) * math.sqrt(ann_factor)
            downside = [min(0.0, r) ** 2 for r in returns]
            down_dev = math.sqrt(sum(downside) / len(returns))
            if down_dev > 1e-12:
                sortino = (mean_r / down_dev) * math.sqrt(ann_factor)

        gross_profit = sum(p for p in trade_pnls if p > 0)
        gross_loss = abs(sum(p for p in trade_pnls if p < 0))
        profit_factor = (
            (gross_profit / gross_loss)
            if gross_loss > 1e-12
            else (gross_profit if gross_profit > 0 else 0.0)
        )
        expectancy = (sum(trade_pnls) / closed_trades) if closed_trades > 0 else 0.0

        years = max(1e-6, len(ordered_bars) / ann_factor)
        ann_return_pct = return_pct / years
        calmar = (
            (ann_return_pct / result.max_drawdown_pct) if result.max_drawdown_pct > 1e-9 else 0.0
        )

        first_px = float(ordered_bars[0].open)
        last_px = float(ordered_bars[-1].close)
        buy_and_hold_pct = ((last_px - first_px) / first_px) * 100.0 if first_px > 0 else 0.0

        mc_report: MonteCarloReport | None = None
        if len(trade_pnls) >= 2:
            mc_report = MonteCarloValidator(simulations=200, seed=42).run(
                trade_pnls, initial_equity=self.config.initial_cash
            )

        return BacktestMetrics(
            symbol=symbol,
            total_bars=len(ordered_bars),
            total_fills=result.total_fills,
            closed_trades=closed_trades,
            winning_trades=wins,
            losing_trades=losses,
            win_rate=win_rate,
            initial_equity=self.config.initial_cash,
            final_equity=final_equity,
            net_profit=net_profit,
            return_pct=return_pct,
            max_drawdown_pct=result.max_drawdown_pct,
            sharpe_ratio=sharpe,
            equity_curve=tuple(equity_curve),
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            profit_factor=profit_factor,
            expectancy=expectancy,
            buy_and_hold_return_pct=buy_and_hold_pct,
            monte_carlo=mc_report,
        )
