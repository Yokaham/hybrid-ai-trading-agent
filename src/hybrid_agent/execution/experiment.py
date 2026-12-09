"""Three-strategy isolated forward paper-trading experiment runner."""

import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from hybrid_agent.config.settings import AppSettings
from hybrid_agent.core.constants import OrderStatus
from hybrid_agent.core.models import Bar, InstrumentSpecification, Timeframe
from hybrid_agent.data.base import HistoricalMarketDataProvider
from hybrid_agent.data.news import BaseNewsProvider
from hybrid_agent.data.providers.yahoo import YahooFinanceHistoricalProvider
from hybrid_agent.execution.backtest.portfolio import AccountingClassification, LedgerEntryType
from hybrid_agent.execution.backtest.runner import compute_annualization_factor
from hybrid_agent.execution.brokers.paper import PaperBroker
from hybrid_agent.features.chart_features import ChartFeatureExtractor
from hybrid_agent.features.sentiment import (
    BaseSentimentScorer,
    FinancialLexiconSentimentScorer,
)
from hybrid_agent.models.signal_model import LightGBMSignalModel
from hybrid_agent.risk.policy import RiskEngine, SimpleFixedRateConverter
from hybrid_agent.strategy.base import BaseStrategy, SignalDirection, StrategyContext
from hybrid_agent.strategy.hybrid_ml import HybridAIStrategy
from hybrid_agent.strategy.scalping import compute_htf_trend
from hybrid_agent.strategy.trend_momentum import TrendMomentumStrategy

logger = logging.getLogger(__name__)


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


@dataclass
class _StrategySlot:
    strategy_id: str
    strategy_name: str
    use_intelligence: bool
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
    last_realized_total: Decimal
    trade_pnls: list[float]
    total_fills: int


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
        ml_model: LightGBMSignalModel | None = None,
        settings: AppSettings | None = None,
    ) -> None:
        self.config = config
        self.specs = {k.upper(): v for k, v in specs.items()}
        self.data_provider = data_provider or YahooFinanceHistoricalProvider()
        self.news_provider = news_provider
        self.sentiment_scorer = sentiment_scorer or FinancialLexiconSentimentScorer()
        self.ml_model = ml_model
        self.settings = settings or AppSettings(account_currency=config.account_currency)
        self.exp_dir = Path(config.output_dir) / config.experiment_id
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        self.slots: dict[str, _StrategySlot] = {}
        strat_defs: list[tuple[str, str, bool, BaseStrategy]] = [
            ("strategy_a_technical", "Strategy A (Technical)", False, TrendMomentumStrategy()),
            (
                "strategy_b_intel",
                "Strategy B (Technical + Market Intel)",
                True,
                HybridAIStrategy(base_strategy=TrendMomentumStrategy(), ml_model=None),
            ),
            (
                "strategy_c_hybrid",
                "Strategy C (Hybrid AI)",
                True,
                HybridAIStrategy(base_strategy=TrendMomentumStrategy(), ml_model=ml_model),
            ),
        ]
        today = datetime.now(UTC).date()
        for sid, sname, use_intel, strat in strat_defs:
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
                converter=SimpleFixedRateConverter({config.account_currency.upper(): 1.0}),
            )
            self.slots[sid] = _StrategySlot(
                strategy_id=sid,
                strategy_name=sname,
                use_intelligence=use_intel,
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
                },
                last_bar_end={},
                last_realized_total=Decimal(0),
                trade_pnls=[],
                total_fills=0,
            )

    def _log_decision(self, strategy_id: str, payload: dict[str, Any]) -> None:
        path = self.exp_dir / strategy_id / "decisions.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")

    def run_once(self) -> dict[str, StrategyMetricsSnapshot]:
        """Fetch one shared market+news snapshot and step all 3 strategies independently."""
        now_utc = datetime.now(UTC)
        tf = self.config.timeframe

        # 1. Fetch identical market data & intelligence once per symbol
        shared_bars: dict[str, list[Bar]] = {}
        shared_intel: dict[str, tuple[float, float, int]] = {}
        for raw_sym in self.config.symbols:
            sym = raw_sym.upper()
            if sym not in self.specs:
                continue
            start = now_utc - tf.timedelta * max(self.config.bar_lookback + 10, 65)
            bars = self.data_provider.get_historical_bars(sym, tf, start, now_utc)
            closed = [b for b in bars if b.end_time <= now_utc] or bars[:-1]
            if len(closed) < 55:
                continue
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
                    continue

                # Match resting orders on newly closed bars BEFORE strategy evaluation (zero lookahead)
                unseen = (
                    [b for b in closed_bars if b.end_time > prev_end]
                    if prev_end is not None
                    else [latest_bar]
                )
                for b in unseen:
                    fills = slot.broker.process_bar(b)
                    slot.total_fills += fills

                curr_realized = slot.broker.portfolio.positions.get_cumulative_realized_pnl(
                    self.specs[sym].profit_currency
                )
                if curr_realized != slot.last_realized_total:
                    slot.trade_pnls.append(float(curr_realized - slot.last_realized_total))
                    slot.last_realized_total = curr_realized

                eq = slot.broker.get_equity()
                slot.equity_history.append(eq)
                slot.peak_equity = max(slot.peak_equity, eq)
                if latest_bar.end_time.date() != slot.current_day:
                    slot.current_day = latest_bar.end_time.date()
                    slot.day_open_equity = max(1e-9, eq)
                dd_frac = max(0.0, (slot.peak_equity - eq) / slot.peak_equity)
                slot.max_drawdown_pct = max(slot.max_drawdown_pct, dd_frac * 100.0)
                daily_loss = max(0.0, (slot.day_open_equity - eq) / slot.day_open_equity)

                fe = ChartFeatureExtractor()
                feats: dict[str, float] = {}
                for b in closed_bars:
                    feats = fe.update(b)

                s_score, s_conf, s_cnt = (
                    shared_intel[sym] if slot.use_intelligence else (0.0, 0.0, 0)
                )
                open_pos = {p.symbol: p for p in slot.broker.get_positions()}.get(sym)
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
                )
                spec = self.specs[sym]
                sig = slot.strategy.evaluate(ctx, spec)
                proposed = slot.strategy.on_bar(ctx, spec)
                slot.last_bar_end[sym] = latest_bar.end_time

                if proposed is None:
                    slot.decision_counts["HOLD"] += 1
                    self._log_decision(
                        slot.strategy_id,
                        {
                            "ts": latest_bar.end_time.isoformat(),
                            "symbol": sym,
                            "decision": "HOLD",
                            "close": float(latest_bar.close),
                            "sentiment": s_score,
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
                            "symbol": sym,
                            "decision": "RISK_REJECTED",
                            "reason": check.reason,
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
                            "symbol": sym,
                            "decision": "RESERVATION_REJECTED",
                            "reason": str(exc),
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
                        "symbol": sym,
                        "decision": dir_key,
                        "order_id": proposed.id,
                        "qty": proposed.quantity,
                        "sl": proposed.stop_loss_price,
                        "tp": proposed.take_profit_price,
                        "sentiment": s_score,
                        "equity": eq,
                    },
                )

        snapshots = self._build_snapshots(shared_bars)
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
            realized = float(slot.last_realized_total)
            gross_exp = sum(p.quantity * p.current_price * p.contract_size for p in positions)
            tx_costs = float(
                sum(
                    (
                        abs(e.amount)
                        for e in slot.broker.portfolio.ledger.get_entries()
                        if e.entry_type == LedgerEntryType.COMMISSION
                    ),
                    Decimal(0),
                )
            )

            wins = [p for p in slot.trade_pnls if p > 0]
            losses = [p for p in slot.trade_pnls if p < 0]
            closed_cnt = len(slot.trade_pnls)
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
            )
        return out

    def _write_reports(self, snapshots: Mapping[str, StrategyMetricsSnapshot]) -> None:
        json_path = self.exp_dir / "report.json"
        md_path = self.exp_dir / "report.md"
        payload = {
            "experiment_id": self.config.experiment_id,
            "generated_at": datetime.now(UTC).isoformat(),
            "timeframe": self.config.timeframe.value,
            "symbols": list(self.config.symbols),
            "strategies": {k: asdict(v) for k, v in snapshots.items()},
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        lines = [
            f"# Forward Paper-Trading Experiment: `{self.config.experiment_id}`",
            f"- **Symbols:** {', '.join(self.config.symbols)} | **Timeframe:** `{self.config.timeframe.value}`",
            "",
            "| Strategy | Equity | Net Return | Realized P&L | Unrealized P&L | Trades | Win Rate | PF | Max DD | Costs | Sharpe |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for s in snapshots.values():
            lines.append(
                f"| {s.strategy_name} | ${s.current_equity:,.2f} | {s.net_return_pct:+.2f}% | "
                f"${s.realized_pnl:+,.2f} | ${s.unrealized_pnl:+,.2f} | {s.closed_trades} | "
                f"{s.win_rate:.1%} | {s.profit_factor:.2f} | {s.max_drawdown_pct:.2f}% | "
                f"${s.transaction_costs:,.2f} | {s.sharpe_ratio:.2f} |"
            )
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
