"""Unified CLI entrypoint for backtesting, Optuna optimization, and paper/XM MT5 trading."""

import argparse
from datetime import UTC, datetime, timedelta

from hybrid_agent.config.settings import AppSettings
from hybrid_agent.core.models import InstrumentSpecification, Timeframe
from hybrid_agent.data.news import YahooNewsProvider, strip_broker_suffix
from hybrid_agent.data.providers.yahoo import YahooFinanceHistoricalProvider
from hybrid_agent.execution.backtest import AccountingClassification, BacktestConfig, BacktestRunner
from hybrid_agent.execution.brokers import MT5Broker, MT5Config, PaperBroker
from hybrid_agent.execution.fx import currency_converter_for, historical_fx_rates
from hybrid_agent.execution.live_runner import LiveTradingAgent
from hybrid_agent.features.sentiment import (
    FinancialLexiconSentimentScorer,
    SentimentTimelineBuilder,
)
from hybrid_agent.models import LightGBMSignalModel
from hybrid_agent.models.optimizer import WalkForwardOptimizer
from hybrid_agent.risk.policy import RiskEngine
from hybrid_agent.strategy import HybridAIStrategy, TrendMomentumStrategy


def _load_default_ml_model(
    symbol: str | None = None, timeframe: Timeframe = Timeframe.D1
) -> LightGBMSignalModel | None:
    from pathlib import Path

    from hybrid_agent.models import SymbolModelManager

    if symbol is not None:
        mgr = SymbolModelManager()
        if mgr.model_path(symbol, timeframe=timeframe).exists():
            return LightGBMSignalModel.load(
                mgr.model_path(symbol, timeframe=timeframe),
                expected_timeframe=timeframe.value,
            )

    model_path = Path("data/models/hybrid_lgbm.pkl")
    if model_path.exists():
        return LightGBMSignalModel.load(model_path)
    return None


_FX_CURRENCIES = frozenset({"USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "NZD"})


def _quote_currency(symbol: str) -> str:
    """Return the currency a symbol is priced in: USDJPY, USDJPY=X, BTC-JPY -> JPY; else USD."""
    pair = strip_broker_suffix(symbol).removesuffix("=X")
    quote = pair.rsplit("-", 1)[1] if "-" in pair else (pair[3:] if len(pair) == 6 else "")
    return quote if quote in _FX_CURRENCIES else "USD"


def default_spec(symbol: str) -> InstrumentSpecification:
    """Create a realistic LINEAR InstrumentSpecification per asset class."""
    clean = symbol.strip().upper()
    quote = _quote_currency(clean)
    fx_pair = strip_broker_suffix(clean).removesuffix("=X")
    is_fx = len(fx_pair) == 6 and {fx_pair[:3], fx_pair[3:]} <= _FX_CURRENCIES
    if is_fx or (len(clean) == 6 and clean.isalpha()):
        is_jpy = quote == "JPY"
        return InstrumentSpecification(
            symbol=clean,
            tick_size=0.001 if is_jpy else 0.0001,
            contract_size=1.0,
            min_volume=0.01,
            volume_step=0.01,
            price_precision=3 if is_jpy else 5,
            profit_currency=quote,
            quote_currency=quote,
            base_currency=clean[:3],
        )
    if any(tok in clean for tok in ("BTC", "ETH", "SOL", "-USD")):
        return InstrumentSpecification(
            symbol=clean,
            tick_size=0.01,
            contract_size=1.0,
            min_volume=0.0001,
            volume_step=0.0001,
            price_precision=2,
            profit_currency=quote,
            quote_currency=quote,
            base_currency=clean.split("-")[0][:5],
        )
    return InstrumentSpecification(
        symbol=clean,
        tick_size=0.01,
        contract_size=1.0,
        min_volume=1.0,
        volume_step=1.0,
        price_precision=2,
        profit_currency="USD",
        quote_currency="USD",
        base_currency=clean[:5],
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-agent",
        description="Multi-market hybrid AI trading bot (Technical + Trend + News/Sentiment + ML)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    bt = sub.add_parser("backtest", help="Run a historical backtest on Yahoo Finance data")
    bt.add_argument("--symbol", required=True, help="Symbol e.g. EURUSD, XAUUSD, BTC-USD, AAPL")
    bt.add_argument("--days", type=int, default=59, help="Lookback calendar days")
    bt.add_argument("--timeframe", default="1h", help="Timeframe: 1m, 5m, 15m, 1h, 1d")
    bt.add_argument("--cash", type=float, default=10_000.0, help="Initial account cash")
    bt.add_argument("--with-news", action="store_true", help="Include Yahoo news sentiment")

    opt = sub.add_parser("optimize", help="Run Optuna walk-forward profit optimization")
    opt.add_argument("--symbol", required=True)
    opt.add_argument("--days", type=int, default=59)
    opt.add_argument("--timeframe", default="1h")
    opt.add_argument("--trials", type=int, default=15)

    tr = sub.add_parser("trade", help="Run live paper trading (PaperBroker or XM MT5 Demo)")
    tr.add_argument("--broker", choices=["paper", "mt5"], default="paper")
    tr.add_argument("--symbols", nargs="+", required=True, help="Symbols to trade")
    tr.add_argument("--timeframe", default="1h")
    tr.add_argument("--poll-seconds", type=float, default=60.0)
    tr.add_argument("--iterations", type=int, default=1)
    tr.add_argument("--mt5-login", type=int, default=None)
    tr.add_argument("--mt5-password", default=None)
    tr.add_argument("--mt5-server", default=None)

    trn = sub.add_parser("train", help="Train LightGBM on historical [Chart + News] data")
    trn.add_argument("--symbols", nargs="+", default=["AAPL", "MSFT", "EURUSD", "XAUUSD"])
    trn.add_argument("--days", type=int, default=59)
    trn.add_argument("--timeframe", default="1h")
    trn.add_argument("--horizon", type=int, default=3)
    trn.add_argument("--out", default="data/models/hybrid_lgbm.pkl")
    trn.add_argument("--with-gdelt", action="store_true", help="Pull historical GDELT news")

    wb = sub.add_parser("web", help="Launch cross-platform Web Dashboard (any OS / browser)")
    wb.add_argument("--host", default="127.0.0.1")
    wb.add_argument("--port", type=int, default=8000)
    wb.add_argument("--no-browser", action="store_true")

    exp = sub.add_parser(
        "experiment",
        help="Run isolated 3-strategy forward paper-trading experiment (A vs B vs C)",
    )
    exp.add_argument("--id", default="forward_ab_c", help="Experiment ID")
    exp.add_argument("--symbols", nargs="+", default=["AAPL", "NVDA", "BTC-USD"])
    exp.add_argument("--timeframe", default="1h")
    exp.add_argument("--cash", type=float, default=10_000.0)
    exp.add_argument("--iterations", type=int, default=1)
    exp.add_argument("--poll-seconds", type=float, default=60.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "web":
        from hybrid_agent.app.web import serve_web

        return serve_web(host=args.host, port=args.port, open_browser=not args.no_browser)

    if args.command == "experiment":
        from hybrid_agent.execution.experiment import ExperimentConfig, ForwardExperimentRunner

        tf = Timeframe.from_string(args.timeframe)
        syms = tuple(s.upper() for s in args.symbols)
        specs = {s: default_spec(s) for s in syms}
        ml_models: dict[str, LightGBMSignalModel] = {}
        for s in syms:
            loaded = _load_default_ml_model(s, timeframe=tf)
            if loaded is not None:
                ml_models[s] = loaded
        runner = ForwardExperimentRunner(
            ExperimentConfig(
                experiment_id=args.id,
                symbols=syms,
                timeframe=tf,
                initial_cash=args.cash,
                halt_on_stale_data=True,
            ),
            specs=specs,
            news_provider=YahooNewsProvider(),
            sentiment_scorer=FinancialLexiconSentimentScorer(),
            ml_models=ml_models,
        )
        try:
            max_iters = None if args.iterations <= 0 else args.iterations
            snaps = runner.run_loop(iterations=max_iters, poll_seconds=args.poll_seconds)
            for s in snaps.values():
                print(
                    f"[{s.strategy_id}] Eq=${s.current_equity:,.2f} ({s.net_return_pct:+.2f}%) "
                    f"Trades={s.closed_trades} Costs=${s.transaction_costs:,.2f} "
                    f"Decisions={s.decision_counts}"
                )
            print(f"Report saved -> {runner.exp_dir / 'report.md'}")
        finally:
            runner.close()
        return 0

    if args.command == "train":
        import numpy as np

        from hybrid_agent.data.news import HistoricalGDELTNewsProvider
        from hybrid_agent.features.sentiment import LLMNewsImpactScorer

        tf = Timeframe.from_string(args.timeframe)
        end = datetime.now(UTC)
        start = end - timedelta(days=args.days)
        hist_provider = YahooFinanceHistoricalProvider()
        gdelt = HistoricalGDELTNewsProvider()
        yahoo_news = YahooNewsProvider()
        timeline_builder = SentimentTimelineBuilder(scorer=LLMNewsImpactScorer())

        X_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        for sym in args.symbols:
            bars = hist_provider.get_historical_bars(sym, tf, start, end)
            articles = list(yahoo_news.fetch_news(sym, limit=25))
            if args.with_gdelt:
                try:
                    articles.extend(
                        gdelt.fetch_historical_news(sym, start=start, end=end, limit=100)
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"[WARN] GDELT fetch skipped for {sym}: {exc}")
            rich_tl = timeline_builder.build_rich_timeline(sym, bars, articles)
            X_sym, y_sym = LightGBMSignalModel.build_dataset(
                bars, news_timeline=rich_tl, horizon_bars=args.horizon
            )
            X_parts.append(X_sym)
            y_parts.append(y_sym)
            print(f"[{sym}] Built {len(y_sym)} causal [Chart + News] training rows")

        X_all = np.vstack(X_parts)
        y_all = np.concatenate(y_parts)
        model = LightGBMSignalModel()
        report = model.fit(X_all, y_all)
        model.save(args.out)
        print(
            f"Saved trained GPU+CPU ensemble -> {args.out} "
            f"(device={report.device_used}, samples={report.samples}, pos_rate={report.positive_rate:.2%}, "
            f"train_acc={report.train_accuracy:.2%}, val_acc={report.val_accuracy:.2%})"
        )
        return 0

    if args.command in ("backtest", "optimize"):
        tf = Timeframe.from_string(args.timeframe)
        end = datetime.now(UTC)
        start = end - timedelta(days=args.days)
        provider = YahooFinanceHistoricalProvider()
        bars = provider.get_historical_bars(args.symbol, tf, start, end)
        spec = default_spec(args.symbol)
        cfg = BacktestConfig(
            initial_cash=getattr(args, "cash", 10_000.0),
            accounting_classification=AccountingClassification.LINEAR_CFD,
            fx_rates=historical_fx_rates(provider, spec, "USD", tf, start, end),
        )
        if args.command == "backtest":
            sentiment_map = None
            if args.with_news:
                articles = YahooNewsProvider().fetch_news(args.symbol, limit=25)
                sentiment_map = SentimentTimelineBuilder().build(args.symbol, bars, articles)
            metrics = BacktestRunner(
                cfg,
                HybridAIStrategy(ml_model=_load_default_ml_model(args.symbol, timeframe=tf)),
                spec,
            ).run(bars, sentiment_map)
            print(
                f"[{metrics.symbol}] Bars={metrics.total_bars} Fills={metrics.total_fills} "
                f"Closed={metrics.closed_trades} WinRate={metrics.win_rate:.1%} "
                f"NetProfit=${metrics.net_profit:,.2f} ({metrics.return_pct:+.2f}%) "
                f"B&H={metrics.buy_and_hold_return_pct:+.2f}% "
                f"MaxDD={metrics.max_drawdown_pct:.2f}% Sharpe={metrics.sharpe_ratio:.2f} "
                f"Sortino={metrics.sortino_ratio:.2f} PF={metrics.profit_factor:.2f}"
            )
            if metrics.monte_carlo is not None:
                mc = metrics.monte_carlo
                print(
                    f"  MonteCarlo({mc.simulations}): P(profit)={mc.prob_of_profit:.1%} "
                    f"p5={mc.p5_return_pct:+.2f}% median={mc.median_return_pct:+.2f}% "
                    f"p95_DD={mc.p95_max_drawdown_pct:.2f}%"
                )
            return 0

        res = WalkForwardOptimizer(cfg, spec).optimize(bars, n_trials=args.trials)
        print(f"Best Params: {res.best_params}")
        print(
            f"In-Sample:  {res.in_sample_metrics.return_pct:+.2f}% "
            f"(DD={res.in_sample_metrics.max_drawdown_pct:.2f}%)"
        )
        print(
            f"Out-Sample: {res.out_of_sample_metrics.return_pct:+.2f}% "
            f"(DD={res.out_of_sample_metrics.max_drawdown_pct:.2f}%)"
        )
        return 0

    tf = Timeframe.from_string(args.timeframe)
    specs = {s.upper(): default_spec(s) for s in args.symbols}
    settings = AppSettings()
    news = YahooNewsProvider()
    scorer = FinancialLexiconSentimentScorer()
    strategy = HybridAIStrategy(
        base_strategy=TrendMomentumStrategy(),
        ml_model=_load_default_ml_model(),
    )

    if args.broker == "mt5":
        mt5_broker = MT5Broker(
            MT5Config(
                login=args.mt5_login,
                password=args.mt5_password,
                server=args.mt5_server,
                require_demo_account=True,
            )
        )
        mt5_broker.connect()
        try:
            specs = {s.upper(): mt5_broker.get_instrument_spec(s.upper()) for s in args.symbols}
            agent = LiveTradingAgent(
                broker=mt5_broker,
                strategy=strategy,
                risk_engine=RiskEngine(
                    settings, currency_converter_for(mt5_broker, settings.account_currency)
                ),
                specs=specs,
                news_provider=news,
                sentiment_scorer=scorer,
                timeframe=tf,
            )
            agent.run_loop(
                list(specs), poll_seconds=args.poll_seconds, max_iterations=args.iterations
            )
        finally:
            mt5_broker.disconnect()
    else:
        paper = PaperBroker(specs=specs, data_provider=YahooFinanceHistoricalProvider())
        agent = LiveTradingAgent(
            broker=paper,
            strategy=strategy,
            risk_engine=RiskEngine(
                settings, currency_converter_for(paper, settings.account_currency)
            ),
            specs=specs,
            news_provider=news,
            sentiment_scorer=scorer,
            timeframe=tf,
        )
        agent.run_loop(list(specs), poll_seconds=args.poll_seconds, max_iterations=args.iterations)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
