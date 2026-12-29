"""Unit tests for news ingestion providers."""

from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest

from hybrid_agent.data.news import (
    RssNewsProvider,
    YahooNewsProvider,
    format_news_symbol,
    strip_broker_suffix,
)


def test_format_news_symbol_maps_fx_and_cfds() -> None:
    assert format_news_symbol("eurusd") == "EURUSD=X"
    assert format_news_symbol("XAUUSD") == "GC=F"
    assert format_news_symbol("BTCUSD") == "BTC-USD"
    assert format_news_symbol("AAPL") == "AAPL"


def test_yahoo_news_provider_parses_nested_and_legacy_items() -> None:
    mock_ticker = MagicMock()
    mock_ticker.news = [
        {
            "id": "art-1",
            "content": {
                "title": "Gold surges to record high on dovish Fed",
                "summary": "Bullion rallies sharply.",
                "pubDate": "2025-01-10T14:30:00Z",
                "provider": {"displayName": "Reuters"},
                "canonicalUrl": {"url": "https://example.com/1"},
            },
        },
        {
            "uuid": "art-2",
            "title": "Dollar slips ahead of CPI",
            "publisher": "Bloomberg",
            "link": "https://example.com/2",
            "providerPublishTime": 1736514000,
        },
    ]

    with patch("hybrid_agent.data.news.yf.Ticker", return_value=mock_ticker):
        provider = YahooNewsProvider()
        articles = provider.fetch_news("XAUUSD", limit=10)

    assert len(articles) == 2
    assert articles[0].article_id == "art-1"
    assert articles[0].symbol == "XAUUSD"
    assert articles[0].publisher == "Reuters"
    assert articles[0].published_at == datetime(2025, 1, 10, 14, 30, tzinfo=UTC)
    assert articles[1].article_id == "art-2"
    assert articles[1].published_at.tzinfo == UTC


def test_rss_news_provider_parses_xml() -> None:
    xml_payload = b"""<?xml version="1.0" encoding="UTF-8" ?>
    <rss version="2.0">
      <channel>
        <item>
          <title>EURUSD rallies after strong Eurozone PMI</title>
          <link>https://example.com/eurusd</link>
          <guid>rss-1</guid>
          <pubDate>Fri, 10 Jan 2025 15:00:00 GMT</pubDate>
          <description>Positive growth surprise boosts Euro.</description>
          <source>FXStreet</source>
        </item>
      </channel>
    </rss>"""

    articles = RssNewsProvider.parse_rss_xml("EURUSD", xml_payload, limit=5)
    assert len(articles) == 1
    assert articles[0].article_id == "rss-1"
    assert articles[0].publisher == "FXStreet"
    assert articles[0].published_at == datetime(2025, 1, 10, 15, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("symbol", "expected"),
    [
        ("BTC/USDT:USDT", "BTC-USD"),
        ("SOL/USDT", "SOL-USD"),
        ("eth/usdc:usdc", "ETH-USD"),
        ("ETH/BTC", "ETH-BTC"),
    ],
)
def test_exchange_pairs_map_to_yahoo_tickers(symbol: str, expected: str) -> None:
    assert strip_broker_suffix(symbol) == expected
    assert format_news_symbol(symbol) == expected
