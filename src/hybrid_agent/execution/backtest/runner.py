"""Event-driven historical backtest runner integrating features, risk, execution, and portfolio."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from hybrid_agent.config.settings import AppSettings
from hybrid_agent.core.constants import OrderStatus
from hybrid_agent.core.models import Bar, InstrumentSpecification
from hybrid_agent.execution.backtest.clock import SimulationClock
from hybrid_agent.execution.backtest.commission import (
    PercentageCommissionModel,
    ZeroCommissionModel,
)
from hybrid_agent.execution.backtest.events import (
    MarketBarClosedEvent,
    OrderSubmittedEvent,
)
from hybrid_agent.execution.backtest.fill_engine import FillEngine
from hybrid_agent.execution.backtest.liquidity import (
    DefaultLiquidityModel,
    MissingBarVolumePolicy,
)
from hybrid_agent.execution.backtest.order_manager import OrderManager
from hybrid_agent.execution.backtest.portfolio import (
    AccountingClassification,
    BacktestCurrencyAdapter,
    Portfolio,
    TimestampedCurrencyConverter,
)
from hybrid_agent.execution.backtest.slippage import FixedSlippageModel, ZeroSlippageModel
from hybrid_agent.execution.backtest.spread import SyntheticBarSpreadModel
from hybrid_agent.features.chart_features import ChartFeatureExtractor
from hybrid_agent.risk.policy import RiskEngine, SimpleFixedRateConverter
from hybrid_agent.strategy.base import BaseStrategy, StrategyContext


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


class BacktestRunner:
    """Coordinates bar-by-bar backtesting with zero lookahead and realistic execution costs."""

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
        """Execute a deterministic backtest over chronologically ordered historical bars."""
        if not bars:
            raise ValueError("Cannot run backtest on empty bar sequence")

        ordered_bars = sorted(bars, key=lambda b: b.end_time)
        symbol = self.spec.symbol
        acct_curr = self.config.account_currency.upper()

        clock = SimulationClock(ordered_bars[0].start_time)
        converter = TimestampedCurrencyConverter(pivot_currency=acct_curr)
        portfolio = Portfolio(
            account_currency=acct_curr,
            currency_converter=converter,
        )
        portfolio.register_instrument(
            symbol=symbol,
            accounting_classification=self.config.accounting_classification,
            quote_currency=self.spec.quote_currency,
            profit_currency=self.spec.profit_currency,
            contract_size=self.spec.contract_size,
        )
        portfolio.initialize_cash(
            currency=acct_curr,
            amount=Decimal(str(self.config.initial_cash)),
            timestamp=ordered_bars[0].start_time,
            reference_id="opening-deposit",
        )

        settings = AppSettings(
            account_currency=acct_curr,
            max_risk_per_trade_pct=min(0.05, self.config.max_risk_per_trade_pct),
            max_position_size_pct=min(1.0, self.config.max_position_size_pct),
            max_daily_loss_pct=min(0.10, self.config.max_daily_loss_pct),
            max_drawdown_limit_pct=min(0.20, self.config.max_drawdown_limit_pct),
        )
        risk_converter = BacktestCurrencyAdapter(converter, clock)
        # Ensure identity rate if single-currency backtest
        if self.spec.profit_currency == acct_curr and self.spec.quote_currency == acct_curr:
            risk_engine = RiskEngine(
                settings=settings,
                converter=SimpleFixedRateConverter({acct_curr: 1.0}),
            )
        else:
            risk_engine = RiskEngine(settings=settings, converter=risk_converter)

        comm_model = (
            PercentageCommissionModel(self.config.commission_rate, acct_curr)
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
        feature_engine = ChartFeatureExtractor()
        self.strategy.reset()

        equity_curve: list[tuple[datetime, float]] = []
        peak_equity = self.config.initial_cash
        max_dd_pct = 0.0
        total_fills = 0
        trade_pnls: list[float] = []
        last_realized_total = Decimal(0)

        current_day = ordered_bars[0].end_time.date()
        day_open_equity = self.config.initial_cash

        for idx, bar in enumerate(ordered_bars):
            # 1. Advance clock to bar open & match resting orders against this bar
            clock.advance_to(bar.start_time)
            active_orders = order_manager.get_active_orders()
            if active_orders:
                bracket_map: dict[str, str] = {}
                for snap in active_orders:
                    b = order_manager.get_bracket_for_order(snap.order.id)
                    if b is not None:
                        bracket_map[snap.order.id] = b.bracket_id
                candidates = fill_engine.match_bar(
                    bar=bar,
                    active_orders=active_orders,
                    market_event_id=f"bar-{idx}-{bar.start_time.isoformat()}",
                    bracket_membership=bracket_map or None,
                )
                for cand in candidates:
                    # Skip if order was already closed by an earlier OCO sibling fill in the same bar
                    current_snap = order_manager.get_execution_state(cand.order_id)
                    if current_snap.is_terminal:
                        continue
                    order_manager.record_fill(cand.fill_record)
                    portfolio_evt, comm_curr = cand.to_portfolio_event_and_currency()
                    pos_evt = portfolio.apply_fill(
                        event=portfolio_evt,
                        spec=self.spec,
                        accounting_type=self.config.accounting_classification,
                        commission_currency=comm_curr,
                    )
                    total_fills += 1

                    # Track closed trade PnL deltas
                    curr_realized = portfolio.positions.get_cumulative_realized_pnl(
                        self.spec.profit_currency
                    )
                    if curr_realized != last_realized_total:
                        trade_pnls.append(float(curr_realized - last_realized_total))
                        last_realized_total = curr_realized

                    _ = pos_evt

            # 2. Bar close: advance clock, update features, mark portfolio
            clock.advance_to(bar.end_time)
            _closed_evt = MarketBarClosedEvent(bar=bar, timestamp=bar.end_time)
            features = feature_engine.update(bar)

            marked = portfolio.mark_portfolio(
                timestamp=bar.end_time,
                current_prices={symbol: bar.close},
                peak_equity=peak_equity,
            )
            equity = marked.equity
            peak_equity = max(peak_equity, equity)
            max_dd_pct = max(max_dd_pct, marked.drawdown_pct)
            equity_curve.append((bar.end_time, equity))

            if bar.end_time.date() != current_day:
                current_day = bar.end_time.date()
                day_open_equity = max(1e-9, equity)

            daily_loss_pct = max(0.0, (day_open_equity - equity) / day_open_equity)
            current_dd_frac = (
                max(0.0, (peak_equity - equity) / peak_equity) if peak_equity > 0 else 0.0
            )

            # 3. Evaluate strategy on closed bar (resting order becomes eligible on NEXT bar)
            sentiment = (sentiment_by_time or {}).get(bar.end_time, 0.0)
            ctx = StrategyContext(
                symbol=symbol,
                bar=bar,
                features=features,
                position=portfolio.positions.get_position(symbol),
                equity=equity,
                sentiment_score=sentiment,
                allow_short=self.config.allow_short,
            )
            proposed = self.strategy.on_bar(ctx, self.spec)
            if proposed is not None:
                check = risk_engine.evaluate_order(
                    order=proposed,
                    portfolio_equity=equity,
                    current_drawdown_pct=current_dd_frac,
                    daily_loss_pct=daily_loss_pct,
                    instrument_spec=self.spec,
                    reference_price=float(bar.close),
                )
                if check.approved:
                    proposed.transition_to(OrderStatus.APPROVED, timestamp=bar.end_time)
                    sub_evt = OrderSubmittedEvent(
                        order=proposed,
                        timestamp=bar.end_time,
                        submission_time=bar.end_time,
                    )
                    order_manager.register_order(sub_evt, instrument_spec=self.spec)

        final_equity = equity_curve[-1][1] if equity_curve else self.config.initial_cash
        net_profit = final_equity - self.config.initial_cash
        return_pct = (net_profit / self.config.initial_cash) * 100.0

        wins = sum(1 for p in trade_pnls if p > 0)
        losses = sum(1 for p in trade_pnls if p < 0)
        closed_trades = len(trade_pnls)
        win_rate = (wins / closed_trades) if closed_trades > 0 else 0.0

        # Annualized Sharpe from bar-to-bar equity returns
        returns = [
            (equity_curve[i][1] - equity_curve[i - 1][1]) / equity_curve[i - 1][1]
            for i in range(1, len(equity_curve))
            if equity_curve[i - 1][1] > 0
        ]
        sharpe = 0.0
        if len(returns) > 1:
            mean_r = sum(returns) / len(returns)
            var_r = sum((r - mean_r) ** 2 for r in returns) / (len(returns) - 1)
            std_r = math.sqrt(var_r)
            if std_r > 1e-12:
                sharpe = (mean_r / std_r) * math.sqrt(252.0)

        return BacktestMetrics(
            symbol=symbol,
            total_bars=len(ordered_bars),
            total_fills=total_fills,
            closed_trades=closed_trades,
            winning_trades=wins,
            losing_trades=losses,
            win_rate=win_rate,
            initial_equity=self.config.initial_cash,
            final_equity=final_equity,
            net_profit=net_profit,
            return_pct=return_pct,
            max_drawdown_pct=max_dd_pct,
            sharpe_ratio=sharpe,
            equity_curve=tuple(equity_curve),
        )
