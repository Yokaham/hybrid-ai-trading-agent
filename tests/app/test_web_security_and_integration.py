"""Security and integration tests for Web Dashboard auth, MarketDataFeed, and ProfitAllocator."""

import io
import json
from datetime import UTC, datetime, timedelta
from typing import Any

from hybrid_agent.app.web import WebBotRuntime, make_handler
from hybrid_agent.config.settings import AppSettings
from hybrid_agent.core.models import (
    Bar,
    DataProvenance,
    DataSourceType,
    InstrumentSpecification,
    Timeframe,
    VolumeType,
)
from hybrid_agent.data.feed import MarketDataFeed
from hybrid_agent.execution.brokers.paper import PaperBroker
from hybrid_agent.execution.live_runner import LiveTradingAgent
from hybrid_agent.models.profit_allocator import ProfitAllocationConfig, ProfitAllocator
from hybrid_agent.risk.policy import RiskEngine, SimpleFixedRateConverter
from hybrid_agent.strategy.trend_momentum import TrendMomentumStrategy


def _invoke_handler(
    handler_cls: type[Any],
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
) -> tuple[int, str]:
    """Invoke BaseHTTPRequestHandler in-memory without opening a TCP socket."""
    h = handler_cls.__new__(handler_cls)
    h.path = path
    h.headers = dict(headers or {})
    if body:
        h.headers.setdefault("Content-Length", str(len(body)))
    h.rfile = io.BytesIO(body)
    h.wfile = io.BytesIO()
    status_holder: list[int] = []
    h.send_response = lambda code, message=None: status_holder.append(code)  # type: ignore[method-assign]
    h.send_header = lambda k, v: None  # type: ignore[method-assign]
    h.end_headers = lambda: None  # type: ignore[method-assign]
    if method == "GET":
        h.do_GET()
    else:
        h.do_POST()
    return status_holder[0], h.wfile.getvalue().decode("utf-8")


def test_web_dashboard_post_requires_valid_token() -> None:
    runtime = WebBotRuntime(api_token="secret-test-token")
    handler_cls = make_handler(runtime)

    # GET / serves HTML containing the injected token
    code_get, html = _invoke_handler(handler_cls, "GET", "/")
    assert code_get == 200
    assert "secret-test-token" in html

    # POST without token -> 401 Unauthorized
    code_unauth, body_unauth = _invoke_handler(
        handler_cls,
        "POST",
        "/api/stop",
        headers={"Content-Type": "application/json"},
        body=b"{}",
    )
    assert code_unauth == 401
    assert "Unauthorized" in body_unauth

    # POST with valid token -> 200 OK
    payload = json.dumps({"broker_type": "paper", "symbols": ["EURUSD"]}).encode("utf-8")
    code_ok, body_ok = _invoke_handler(
        handler_cls,
        "POST",
        "/api/connect",
        headers={
            "Content-Type": "application/json",
            "X-Hybrid-Token": "secret-test-token",
        },
        body=payload,
    )
    assert code_ok == 200
    assert json.loads(body_ok)["ok"] is True


def test_live_agent_populates_market_feed_and_profit_allocator() -> None:
    t0 = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - timedelta(hours=70)
    prov = DataProvenance(
        source_name="int_test",
        source_type=DataSourceType.HISTORICAL,
        retrieved_at=t0,
        is_synthetic=False,
    )
    bars = [
        Bar(
            symbol="AAPL",
            start_time=t0 + timedelta(hours=i),
            end_time=t0 + timedelta(hours=i + 1),
            open=100.0 + i * 0.2,
            high=101.0 + i * 0.2,
            low=99.5 + i * 0.2,
            close=100.5 + i * 0.2,
            volume=1000.0,
            volume_type=VolumeType.REAL_TRADED,
            timeframe=Timeframe.H1,
            provenance=prov,
        )
        for i in range(60)
    ]

    class _Provider:
        def get_historical_bars(
            self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime
        ) -> list[Bar]:
            return bars

    spec = InstrumentSpecification(
        symbol="AAPL",
        tick_size=0.01,
        contract_size=1.0,
        min_volume=1.0,
        volume_step=1.0,
        price_precision=2,
        profit_currency="USD",
        quote_currency="USD",
        base_currency="AAPL",
    )
    broker = PaperBroker(initial_cash=12_000.0, specs={"AAPL": spec}, data_provider=_Provider())
    feed = MarketDataFeed()
    allocator = ProfitAllocator(
        ProfitAllocationConfig(sweep_ratio=0.3, min_sweep_amount=100.0),
        initial_equity=10_000.0,
    )
    agent = LiveTradingAgent(
        broker=broker,
        strategy=TrendMomentumStrategy(),
        risk_engine=RiskEngine(AppSettings(), SimpleFixedRateConverter({"USD": 1.0})),
        specs={"AAPL": spec},
        timeframe=Timeframe.H1,
        market_feed=feed,
        profit_allocator=allocator,
    )
    agent.run_once(["AAPL"])
    assert len(feed.get_bars("AAPL", Timeframe.H1)) == 60
    assert allocator.stock_asset_reserve > 0.0
