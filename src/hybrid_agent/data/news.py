"""News ingestion models and multi-market news providers (Yahoo Finance, RSS, Historical GDELT)."""

import hashlib
import json
import logging
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import yfinance as yf

from hybrid_agent.core.models import validate_utc_timestamp
from hybrid_agent.data.base import ProviderConnectionError

logger = logging.getLogger(__name__)

_COMMON_FX_CURRENCIES = frozenset({"EUR", "USD", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD"})
_USD_QUOTES = frozenset({"USD", "USDT", "USDC"})
_CFD_TO_YF_MAP: dict[str, str] = {
    "XAUUSD": "GC=F",
    "XAGUSD": "SI=F",
    "US500": "^GSPC",
    "NAS100": "^NDX",
    "US30": "^DJI",
    "UK100": "^FTSE",
    "GER40": "^GDAXI",
    "BTCUSD": "BTC-USD",
    "ETHUSD": "ETH-USD",
}


def strip_broker_suffix(symbol: str) -> str:
    """Normalize XM/broker suffixes such as EURUSD#, EURUSDm, XAUUSD.pro -> EURUSD, XAUUSD."""
    cleaned = symbol.strip().upper()
    if "/" in cleaned:
        # Exchange pairs such as BTC/USDT or BTC/USDT:USDT (futures) -> BTC-USD
        base, quote = cleaned.split(":", 1)[0].split("/", 1)
        return f"{base}-USD" if quote in _USD_QUOTES else f"{base}-{quote}"
    for sep in (".", "#"):
        if sep in cleaned:
            cleaned = cleaned.split(sep, 1)[0]
    if len(cleaned) == 7 and cleaned.endswith("M") and cleaned[:6].isalpha():
        cleaned = cleaned[:6]
    if cleaned == "GOLD":
        return "XAUUSD"
    if cleaned == "SILVER":
        return "XAGUSD"
    return cleaned


_MACRO_QUERY_MAP: dict[str, str] = {
    "XAUUSD": '("gold price" OR XAUUSD OR "Federal Reserve" OR "US inflation" OR "Treasury yields" OR "central bank gold")',
    "XAGUSD": '("silver price" OR XAGUSD OR "precious metals" OR "Federal Reserve" OR "industrial demand")',
    "EURUSD": '(EURUSD OR "EUR/USD" OR "ECB interest rate" OR "Federal Reserve" OR "US CPI" OR "Eurozone PMI")',
    "GBPUSD": '(GBPUSD OR "GBP/USD" OR "Bank of England" OR "Federal Reserve" OR "UK inflation")',
    "USDJPY": '(USDJPY OR "USD/JPY" OR "Bank of Japan" OR "Federal Reserve" OR "yield curve")',
    "US500": '("S&P 500" OR US500 OR "Federal Reserve" OR "US tariff" OR "corporate earnings")',
    "NAS100": '(Nasdaq OR NAS100 OR "AI chips" OR "antitrust" OR "Federal Reserve" OR "tech earnings")',
    "BTCUSD": '(Bitcoin OR BTC OR crypto OR "Bitcoin ETF" OR "SEC crypto")',
    "ETHUSD": '(Ethereum OR ETH OR crypto OR "SEC crypto")',
}

_EQUITY_ECOSYSTEM_MAP: dict[str, tuple[str, ...]] = {
    "AAPL": (
        "Apple",
        "TSMC",
        "Foxconn",
        "Samsung",
        "smartphone supply chain",
        "antitrust",
        "tariffs",
    ),
    "MSFT": (
        "Microsoft",
        "OpenAI",
        "Azure",
        "cloud competition",
        "AWS",
        "Google Cloud",
        "antitrust",
    ),
    "NVDA": ("Nvidia", "TSMC", "SK Hynix", "AMD", "Intel", "AI chip export ban", "data center"),
    "TSLA": ("Tesla", "CATL", "Panasonic", "lithium", "BYD", "EV subsidy", "auto tariffs"),
    "AMZN": ("Amazon", "AWS", "Walmart", "logistics", "antitrust", "consumer spending"),
    "GOOGL": ("Google", "Alphabet", "DOJ antitrust", "AI search", "digital ads"),
    "META": ("Meta", "digital advertising", "AI capex", "EU regulation", "TikTok"),
}


def build_news_search_queries(symbol: str) -> list[str]:
    """Build multi-angle queries covering company, funding, suppliers, competitors, and policy."""
    base = strip_broker_suffix(symbol)
    if base in _MACRO_QUERY_MAP:
        return [_MACRO_QUERY_MAP[base]]

    if base in _EQUITY_ECOSYSTEM_MAP:
        terms = _EQUITY_ECOSYSTEM_MAP[base]
        company = terms[0]
        ecosystem = " OR ".join(f'"{t}"' for t in terms[1:])
        return [
            f'("{base}" OR "{company}") AND (earnings OR funding OR guidance OR acquisition OR product)',
            f'("{company}" OR {ecosystem}) AND (supplier OR competitor OR tariff OR policy OR regulation)',
        ]

    # Dynamic fallback for any arbitrary stock ticker
    return [
        f'("{base}" OR "{base} stock") AND (earnings OR funding OR supplier OR competitor OR regulation OR policy)'
    ]


def build_news_search_query(symbol: str) -> str:
    """Primary combined search query for GDELT / RSS."""
    return build_news_search_queries(symbol)[0]


def format_news_symbol(symbol: str) -> str:
    """Normalize an internal or CFD symbol into a Yahoo Finance query ticker."""
    cleaned = strip_broker_suffix(symbol)
    if cleaned in _CFD_TO_YF_MAP:
        return _CFD_TO_YF_MAP[cleaned]
    if (
        len(cleaned) == 6
        and cleaned.isalpha()
        and not cleaned.endswith("=X")
        and cleaned[:3] in _COMMON_FX_CURRENCIES
        and cleaned[3:] in _COMMON_FX_CURRENCIES
    ):
        return f"{cleaned}=X"
    return cleaned


def _parse_datetime_utc(raw: Any) -> datetime | None:
    """Parse unix timestamps or ISO/RFC-2822 strings into timezone-aware UTC datetime."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return datetime.fromtimestamp(float(raw), tz=UTC)
    if isinstance(raw, datetime):
        if raw.tzinfo is None:
            return raw.replace(tzinfo=UTC)
        return raw.astimezone(UTC)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            dt = datetime.fromisoformat(text)
            return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
        except ValueError:
            pass
        try:
            dt = parsedate_to_datetime(text)
            return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
        except (ValueError, TypeError):
            return None
    return None


@dataclass(frozen=True)
class NewsArticle:
    """Immutable market news item with strict UTC publication timestamp."""

    article_id: str
    symbol: str
    title: str
    summary: str
    publisher: str
    published_at: datetime
    url: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        if not self.title.strip():
            raise ValueError("NewsArticle title cannot be empty")
        object.__setattr__(self, "symbol", self.symbol.strip().upper())
        object.__setattr__(self, "published_at", validate_utc_timestamp(self.published_at))


class BaseNewsProvider(ABC):
    """Abstract interface for fetching market and asset news."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable provider identifier."""
        raise NotImplementedError

    @abstractmethod
    def fetch_news(self, symbol: str, limit: int = 20) -> list[NewsArticle]:
        """Fetch recent news articles for a symbol, sorted newest-first."""
        raise NotImplementedError


class YahooNewsProvider(BaseNewsProvider):
    """Fetches financial headlines via yfinance without requiring an API key."""

    @property
    def name(self) -> str:
        return "yahoo_news"

    def fetch_news(self, symbol: str, limit: int = 20) -> list[NewsArticle]:
        if limit <= 0:
            return []
        yf_symbol = format_news_symbol(symbol)
        try:
            raw_items = yf.Ticker(yf_symbol).news or []
        except Exception as exc:
            raise ProviderConnectionError(
                f"Failed to fetch Yahoo news for '{symbol}' ({yf_symbol}): {exc}"
            ) from exc

        articles: list[NewsArticle] = []
        for item in raw_items[:limit]:
            article = self._parse_item(symbol.strip().upper(), item)
            if article is not None:
                articles.append(article)

        articles.sort(key=lambda a: a.published_at, reverse=True)
        return articles

    @staticmethod
    def _parse_item(symbol: str, item: dict[str, Any]) -> NewsArticle | None:
        # Handle both nested yfinance >= 0.2.50 (`content` key) and flat legacy dict
        raw_content = item.get("content")
        content: dict[str, Any] = raw_content if isinstance(raw_content, dict) else item
        title = str(content.get("title") or "").strip()
        if not title:
            return None

        summary = str(content.get("summary") or content.get("description") or "").strip()
        pub_raw = (
            content.get("pubDate") or content.get("displayTime") or item.get("providerPublishTime")
        )
        published_at = _parse_datetime_utc(pub_raw)
        if published_at is None:
            return None

        provider_info = content.get("provider")
        if isinstance(provider_info, dict):
            publisher = str(provider_info.get("displayName") or "Yahoo Finance").strip()
        else:
            publisher = str(content.get("publisher") or "Yahoo Finance").strip()

        canonical = content.get("canonicalUrl")
        if isinstance(canonical, dict):
            url = str(canonical.get("url") or "").strip()
        else:
            url = str(content.get("link") or content.get("url") or "").strip()

        raw_id = str(item.get("id") or item.get("uuid") or content.get("id") or "").strip()
        if not raw_id:
            raw_id = hashlib.sha256(
                f"{symbol}:{title}:{published_at.isoformat()}".encode()
            ).hexdigest()[:16]

        return NewsArticle(
            article_id=raw_id,
            symbol=symbol,
            title=title,
            summary=summary,
            publisher=publisher,
            published_at=published_at,
            url=url,
            source="yahoo_news",
        )


class RssNewsProvider(BaseNewsProvider):
    """Zero-dependency RSS news fetcher (e.g., Google News RSS for any market/ticker)."""

    DEFAULT_URL_TEMPLATE = "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"

    def __init__(
        self,
        url_template: str = DEFAULT_URL_TEMPLATE,
        timeout_seconds: float = 10.0,
    ) -> None:
        self.url_template = url_template
        self.timeout_seconds = timeout_seconds

    @property
    def name(self) -> str:
        return "rss_news"

    def fetch_news(self, symbol: str, limit: int = 20) -> list[NewsArticle]:
        if limit <= 0:
            return []
        clean_symbol = symbol.strip().upper()
        query = urllib.parse.quote_plus(f"{clean_symbol} market")
        feed_url = self.url_template.format(
            query=query, symbol=urllib.parse.quote_plus(clean_symbol)
        )

        try:
            req = urllib.request.Request(
                feed_url,
                headers={"User-Agent": "hybrid-ai-trading-agent/0.1"},
            )
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                xml_bytes = resp.read()
        except Exception as exc:
            raise ProviderConnectionError(
                f"Failed to fetch RSS news from '{feed_url}': {exc}"
            ) from exc

        return self.parse_rss_xml(clean_symbol, xml_bytes, limit=limit)

    @staticmethod
    def parse_rss_xml(symbol: str, xml_bytes: bytes, limit: int = 20) -> list[NewsArticle]:
        """Parse standard RSS 2.0 XML payload into NewsArticle instances."""
        root = ET.fromstring(xml_bytes)
        items = root.findall(".//item")
        articles: list[NewsArticle] = []

        for elem in items[:limit]:
            title = (elem.findtext("title") or "").strip()
            if not title:
                continue
            pub_dt = _parse_datetime_utc(elem.findtext("pubDate"))
            if pub_dt is None:
                continue
            link = (elem.findtext("link") or "").strip()
            summary = (elem.findtext("description") or "").strip()
            source_elem = elem.find("source")
            publisher = (
                source_elem.text.strip() if source_elem is not None and source_elem.text else "RSS"
            )
            guid = (elem.findtext("guid") or "").strip()
            article_id = (
                guid
                or hashlib.sha256(f"{symbol}:{title}:{pub_dt.isoformat()}".encode()).hexdigest()[
                    :16
                ]
            )

            articles.append(
                NewsArticle(
                    article_id=article_id,
                    symbol=symbol,
                    title=title,
                    summary=summary,
                    publisher=publisher,
                    published_at=pub_dt,
                    url=link,
                    source="rss_news",
                )
            )

        articles.sort(key=lambda a: a.published_at, reverse=True)
        return articles


class HistoricalGDELTNewsProvider(BaseNewsProvider):
    """Free historical news fetcher using the GDELT Doc 2.0 API (no API key required).

    Enables pulling historical news articles within [start, end] for training ML models
    with real historical news + chart data.
    """

    BASE_URL = "https://api.gdeltproject.org/api/v2/doc/doc"

    def __init__(self, timeout_seconds: float = 15.0) -> None:
        self.timeout_seconds = timeout_seconds

    @property
    def name(self) -> str:
        return "gdelt_historical"

    def fetch_news(self, symbol: str, limit: int = 20) -> list[NewsArticle]:
        end = datetime.now(UTC)
        start = datetime.fromtimestamp(end.timestamp() - 7 * 86400, tz=UTC)
        return self.fetch_historical_news(symbol, start=start, end=end, limit=limit)

    def fetch_historical_news(
        self,
        symbol: str,
        *,
        start: datetime,
        end: datetime,
        limit: int = 100,
    ) -> list[NewsArticle]:
        """Fetch historical English news articles matching symbol & macro drivers in [start, end]."""
        start_utc = validate_utc_timestamp(start)
        end_utc = validate_utc_timestamp(end)
        if end_utc <= start_utc:
            raise ValueError("end must be later than start")

        clean_symbol = strip_broker_suffix(symbol)
        query = f"{build_news_search_query(clean_symbol)} sourcelang:eng"
        params = urllib.parse.urlencode(
            {
                "query": query,
                "mode": "ArtList",
                "maxrecords": min(250, max(1, limit)),
                "format": "json",
                "startdatetime": start_utc.strftime("%Y%m%d%H%M%S"),
                "enddatetime": end_utc.strftime("%Y%m%d%H%M%S"),
                "sort": "DateDesc",
            }
        )
        url = f"{self.BASE_URL}?{params}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "hybrid-ai-trading-agent/0.1"})
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception as exc:
            raise ProviderConnectionError(
                f"Failed to fetch GDELT news for '{symbol}': {exc}"
            ) from exc

        return self.parse_gdelt_json(clean_symbol, payload)

    @staticmethod
    def parse_gdelt_json(symbol: str, payload: dict[str, Any]) -> list[NewsArticle]:
        """Parse GDELT Doc 2.0 JSON response into UTC-validated NewsArticle instances."""
        raw_articles = payload.get("articles") or []
        articles: list[NewsArticle] = []
        for item in raw_articles:
            title = str(item.get("title") or "").strip()
            if not title:
                continue
            seendate = str(item.get("seendate") or "").strip()
            published_at: datetime | None = None
            if seendate:
                try:
                    # GDELT format: YYYYMMDDTHHMMSSZ
                    published_at = datetime.strptime(seendate, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
                except ValueError:
                    published_at = _parse_datetime_utc(seendate)
            if published_at is None:
                continue

            url = str(item.get("url") or "").strip()
            publisher = str(item.get("domain") or "GDELT").strip()
            article_id = hashlib.sha256(
                f"{symbol}:{title}:{published_at.isoformat()}".encode()
            ).hexdigest()[:16]
            articles.append(
                NewsArticle(
                    article_id=article_id,
                    symbol=symbol,
                    title=title,
                    summary="",
                    publisher=publisher,
                    published_at=published_at,
                    url=url,
                    source="gdelt_historical",
                )
            )
        articles.sort(key=lambda a: a.published_at, reverse=True)
        return articles
