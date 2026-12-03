"""Unit tests for LightGBMSignalModel, WalkForwardOptimizer, and HybridAIStrategy."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

from hybrid_agent.core.models import Bar, InstrumentSpecification
from hybrid_agent.execution.backtest import BacktestConfig
from hybrid_agent.models import LightGBMSignalModel, WalkForwardOptimizer
from hybrid_agent.strategy import HybridAIStrategy, StrategyContext


def _make_bars(n: int = 160) -> list[Bar]:
    t0 = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    bars: list[Bar] = []
    price = 100.0
    for i in range(n):
        drift = (-0.30 if (i % 4 == 3) else 0.50) if i < 95 else (0.30 if (i % 4 == 3) else -0.55)
        open_p = price
        close_p = max(10.0, price + drift)
        bars.append(
            Bar(
                symbol="EURUSD",
                start_time=t0 + timedelta(hours=i),
                end_time=t0 + timedelta(hours=i + 1),
                open=round(open_p, 4),
                high=round(max(open_p, close_p) + 0.35, 4),
                low=round(min(open_p, close_p) - 0.35, 4),
                close=round(close_p, 4),
                volume=1000.0,
            )
        )
        price = close_p
    return bars


def test_lightgbm_signal_model_fit_predict_and_roundtrip(tmp_path: Path) -> None:
    bars = _make_bars(140)
    X, y = LightGBMSignalModel.build_dataset(bars, horizon_bars=3)
    model = LightGBMSignalModel(n_estimators=15, num_leaves=7)
    report = model.fit(X, y)

    assert report.samples == len(y)
    assert model.is_fitted

    sample_feats = dict(zip(model.feature_names, X[0], strict=True))
    prob = model.predict_up_probability(sample_feats)
    assert prob is not None
    assert 0.0 <= prob <= 1.0

    save_path = tmp_path / "lgbm.pkl"
    model.save(save_path)
    loaded = LightGBMSignalModel.load(save_path)
    assert loaded.predict_up_probability(sample_feats) == prob


def test_walk_forward_optimizer_runs_optuna_study() -> None:
    spec = InstrumentSpecification(
        symbol="EURUSD",
        tick_size=0.0001,
        contract_size=1.0,
        min_volume=1.0,
        volume_step=1.0,
        price_precision=4,
        profit_currency="USD",
        quote_currency="USD",
        base_currency="EUR",
    )
    bars = _make_bars(150)
    opt = WalkForwardOptimizer(config=BacktestConfig(), spec=spec, train_ratio=0.7)
    result = opt.optimize(bars, n_trials=4)

    assert result.trials_completed == 4
    assert "adx_min" in result.best_params
    assert result.in_sample_metrics.total_bars > 0
    assert result.out_of_sample_metrics.total_bars > 0


def test_hybrid_ai_strategy_combines_sentiment_and_ml() -> None:
    bars = _make_bars(140)
    X, y = LightGBMSignalModel.build_dataset(bars, horizon_bars=3)
    model = LightGBMSignalModel(n_estimators=10, num_leaves=7)
    model.fit(X, y)

    spec = InstrumentSpecification(
        symbol="EURUSD",
        tick_size=0.0001,
        contract_size=1.0,
        min_volume=1.0,
        volume_step=1.0,
        price_precision=4,
        profit_currency="USD",
        quote_currency="USD",
        base_currency="EUR",
    )
    from hybrid_agent.features.chart_features import ChartFeatureExtractor
    from hybrid_agent.strategy import TrendMomentumStrategy

    strat = HybridAIStrategy(
        base_strategy=TrendMomentumStrategy(adx_min=15.0, rsi_long_max=85.0),
        ml_model=model,
        min_ml_long_prob=0.0,
        min_sentiment_for_long=-0.1,
    )
    series = ChartFeatureExtractor.extract_series(bars)
    orders = []
    for i in range(55, 95):
        ctx = StrategyContext(
            symbol="EURUSD",
            bar=bars[i],
            features=series[i],
            position=None,
            equity=10_000.0,
            sentiment_score=0.25,
            news_confidence=0.8,
            news_article_count=3,
        )
        o = strat.on_bar(ctx, spec)
        if o is not None:
            orders.append(o)
    assert len(orders) >= 1


def test_experience_store_and_gdelt_parser_and_llm_scorer(tmp_path: Path) -> None:
    from hybrid_agent.data.news import HistoricalGDELTNewsProvider, NewsArticle
    from hybrid_agent.features.chart_features import ChartFeatureExtractor
    from hybrid_agent.features.sentiment import LLMNewsImpactScorer
    from hybrid_agent.models.experience import ExperienceStore

    # 1. GDELT JSON parser
    articles = HistoricalGDELTNewsProvider.parse_gdelt_json(
        "XAUUSD",
        {
            "articles": [
                {
                    "title": "Fed signals rate cuts boosting gold",
                    "seendate": "20250110T120000Z",
                    "url": "https://example.com/gold",
                    "domain": "reuters.com",
                }
            ]
        },
    )
    assert len(articles) == 1
    assert articles[0].symbol == "XAUUSD"

    # 2. LLMNewsImpactScorer offline fallback when no API key
    scorer = LLMNewsImpactScorer(api_key=None)
    t_now = datetime(2025, 1, 10, 14, 0, tzinfo=UTC)
    res = scorer.score_articles(
        "XAUUSD",
        [
            NewsArticle(
                article_id="g1",
                symbol="XAUUSD",
                title="Gold surges on dovish Fed",
                summary="",
                publisher="reuters.com",
                published_at=t_now - timedelta(hours=1),
            )
        ],
        as_of=t_now,
    )
    assert res.score > 0.0
    assert res.confidence > 0.0

    # 3. ExperienceStore roundtrip + dataset build
    bars = _make_bars(80)
    series = ChartFeatureExtractor.extract_series(bars)
    store = ExperienceStore(tmp_path / "exp.jsonl")
    for b, feats in zip(bars, series, strict=True):
        f = dict(feats)
        f["news_favorability"] = 0.2
        f["news_confidence"] = 0.5
        f["news_article_count"] = 2.0
        store.append(symbol="EURUSD", timestamp=b.end_time, close_price=float(b.close), features=f)

    loaded = store.load("EURUSD")
    assert len(loaded) == 80
    X_exp, y_exp = LightGBMSignalModel.build_dataset_from_experience(loaded, horizon_bars=3)
    assert X_exp.shape[0] == len(y_exp) and X_exp.shape[0] > 10
