"""Tests that every symbol is judged by its own ML model and never by another symbol's."""

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from hybrid_agent.app.web import WebBotRuntime
from hybrid_agent.cli import default_spec
from hybrid_agent.core.constants import OrderSide
from hybrid_agent.core.models import Bar, Timeframe
from hybrid_agent.models import LightGBMSignalModel, SymbolModelManager
from hybrid_agent.models.model_manager import SHARED_MODEL_NAME
from hybrid_agent.strategy import HybridAIStrategy, StrategyContext
from hybrid_agent.strategy.base import SignalDirection, StrategySignal

_NOW = datetime(2026, 3, 2, tzinfo=UTC)


def _model(up_probability: float) -> MagicMock:
    model = MagicMock(is_fitted=True)
    model.predict_up_probability.return_value = up_probability
    return model


def _buy_signal(strategy: HybridAIStrategy, symbol: str) -> StrategySignal | None:
    bar = Bar(
        symbol=symbol,
        start_time=_NOW,
        end_time=_NOW + Timeframe.H1.timedelta,
        open=100.0,
        high=101.0,
        low=99.0,
        close=100.0,
        volume=1.0,
    )
    strategy.base_strategy = MagicMock()
    strategy.base_strategy.evaluate.return_value = StrategySignal(
        symbol=symbol,
        timestamp=_NOW,
        direction=SignalDirection.LONG,
        confidence=0.5,
        side=OrderSide.BUY,
    )
    ctx = StrategyContext(symbol=symbol, bar=bar, features={}, position=None, equity=10_000.0)
    return strategy.evaluate(ctx, default_spec(symbol))


def test_strategy_asks_the_model_of_the_symbol_being_traded() -> None:
    bullish, bearish = _model(0.9), _model(0.1)
    strategy = HybridAIStrategy(ml_models={"btc-usd": bullish, "EURUSD": bearish})

    btc = _buy_signal(strategy, "BTC-USD")
    assert btc is not None
    assert btc.metadata["ml_up_prob"] == 0.9
    assert _buy_signal(strategy, "EURUSD") is None

    # No model of its own: traded without ML rather than with someone else's opinion
    gold = _buy_signal(strategy, "XAUUSD")
    assert gold is not None
    assert "ml_up_prob" not in gold.metadata
    assert bullish.predict_up_probability.call_count == 1
    assert bearish.predict_up_probability.call_count == 1


def test_one_failed_training_does_not_affect_other_symbols(tmp_path: Path) -> None:
    mgr = SymbolModelManager(tmp_path)
    btc = _model(0.9)
    logs: list[str] = []

    def train(symbol: str, *, timeframe: Timeframe) -> tuple[MagicMock, None]:
        assert timeframe == Timeframe.H1
        if symbol == "EURUSD":
            raise ValueError("no data")
        return btc, None

    with patch.object(mgr, "get_or_train", side_effect=train):
        models = mgr.models_for(["EURUSD", "BTC-USD"], Timeframe.H1, logs.append)

    assert models == {"BTC-USD": btc}
    assert any("No ML model for EURUSD (1h)" in line for line in logs)


def test_saved_model_is_used_when_retraining_fails(tmp_path: Path) -> None:
    mgr = SymbolModelManager(tmp_path, max_age_days=0)  # always considered out of date
    LightGBMSignalModel().save(
        mgr.model_path("EURUSD", Timeframe.H1), symbol="EURUSD", timeframe="1h"
    )
    with patch.object(mgr, "_fetch_history", side_effect=ConnectionError("offline")):
        models = mgr.models_for(["EURUSD"], Timeframe.H1)
    assert models["EURUSD"].metadata is not None
    assert models["EURUSD"].metadata.symbol == "EURUSD"


@pytest.mark.parametrize(
    ("symbol", "timeframe", "usable"),
    [
        ("BTC-USD", Timeframe.H1, True),
        ("BTC/USDT:USDT", Timeframe.H1, True),
        ("EURUSDm", Timeframe.H1, True),
        ("AAPL", Timeframe.H1, False),
        ("BTC-USD", Timeframe.D1, False),
    ],
)
def test_shared_model_only_covers_what_it_was_trained_on(
    tmp_path: Path, symbol: str, timeframe: Timeframe, usable: bool
) -> None:
    LightGBMSignalModel().save(
        tmp_path / SHARED_MODEL_NAME, symbol="BTC-USD+EURUSD", timeframe="1h"
    )
    found = SymbolModelManager(tmp_path).load_existing(symbol, timeframe)
    assert (found is not None) is usable


def test_shared_model_of_unknown_origin_is_ignored(tmp_path: Path) -> None:
    LightGBMSignalModel().save(tmp_path / SHARED_MODEL_NAME)
    assert SymbolModelManager(tmp_path).load_existing("BTC-USD", Timeframe.D1) is None


def test_web_bot_loads_a_model_for_every_symbol() -> None:
    runtime = WebBotRuntime(api_token="t")
    runtime.connect({"broker_type": "paper", "symbols": ["BTC-USD", "EURUSD"]})
    models = {"BTC-USD": _model(0.9), "EURUSD": _model(0.1)}
    agent = MagicMock()

    def run_once(symbols: list[str]) -> list[object]:
        runtime.stop_bot()
        return []

    agent.run_once.side_effect = run_once
    with (
        patch.object(runtime.ollama_mgr, "initialize", return_value=None),
        patch.object(SymbolModelManager, "models_for", return_value=models) as load,
        patch("hybrid_agent.app.web.ExperienceStore"),
        patch("hybrid_agent.app.web.LiveTradingAgent", return_value=agent) as build,
    ):
        runtime.start_bot("15m")
        assert runtime._thread is not None
        runtime._thread.join(timeout=10)

    assert load.call_args.args[:2] == (["BTC-USD", "EURUSD"], Timeframe.M15)
    assert build.call_args.kwargs["strategy"].ml_models == models
