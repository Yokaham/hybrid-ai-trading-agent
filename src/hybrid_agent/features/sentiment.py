"""Causal financial news sentiment & LLM asset-impact scoring with timeline alignment."""

import hashlib
import json
import math
import os
import re
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from hybrid_agent.core.models import Bar, validate_utc_timestamp
from hybrid_agent.data.news import NewsArticle, strip_broker_suffix

_TOKEN_RE = re.compile(r"[a-z]+")

_BULLISH_WEIGHTS: dict[str, float] = {
    "beat": 0.7,
    "beats": 0.7,
    "bull": 0.8,
    "bullish": 0.9,
    "buy": 0.6,
    "boom": 0.8,
    "breakout": 0.7,
    "dovish": 0.5,
    "expansion": 0.6,
    "gain": 0.6,
    "gains": 0.6,
    "growth": 0.6,
    "hawkish": 0.4,
    "higher": 0.5,
    "hike": 0.3,
    "outperform": 0.8,
    "positive": 0.6,
    "profit": 0.7,
    "profits": 0.7,
    "rally": 0.8,
    "rallies": 0.8,
    "record": 0.5,
    "recover": 0.6,
    "recovery": 0.6,
    "rise": 0.5,
    "rises": 0.5,
    "rising": 0.5,
    "soar": 0.9,
    "soars": 0.9,
    "strong": 0.6,
    "stronger": 0.7,
    "surge": 0.9,
    "surges": 0.9,
    "upgrade": 0.8,
    "upgraded": 0.8,
    "upside": 0.7,
}

_BEARISH_WEIGHTS: dict[str, float] = {
    "bear": -0.8,
    "bearish": -0.9,
    "crash": -1.0,
    "crashes": -1.0,
    "crisis": -0.9,
    "cut": -0.4,
    "decline": -0.6,
    "declines": -0.6,
    "default": -1.0,
    "downgrade": -0.8,
    "downgraded": -0.8,
    "downside": -0.7,
    "drop": -0.6,
    "drops": -0.6,
    "fall": -0.6,
    "falls": -0.6,
    "falling": -0.6,
    "fear": -0.6,
    "inflation": -0.3,
    "layoff": -0.7,
    "layoffs": -0.7,
    "loss": -0.7,
    "losses": -0.7,
    "miss": -0.7,
    "misses": -0.7,
    "negative": -0.6,
    "plunge": -0.9,
    "plunges": -0.9,
    "recession": -0.9,
    "risk": -0.3,
    "sell": -0.6,
    "selloff": -0.9,
    "sink": -0.8,
    "sinks": -0.8,
    "slump": -0.8,
    "slumps": -0.8,
    "tumble": -0.8,
    "tumbles": -0.8,
    "underperform": -0.8,
    "warn": -0.6,
    "warning": -0.7,
    "weak": -0.6,
    "weaker": -0.7,
}

_NEGATIONS = frozenset({"not", "no", "never", "neither", "fails", "failed", "without", "less"})
_BOOSTERS = frozenset({"sharply", "significantly", "strongly", "steeply", "heavily", "major"})


@dataclass(frozen=True)
class SentimentResult:
    """Point-in-time aggregated sentiment & favorability score bounded in [-1.0, 1.0]."""

    symbol: str
    as_of: datetime
    score: float
    article_count: int
    positive_count: int
    negative_count: int
    neutral_count: int
    top_headlines: tuple[str, ...]
    confidence: float = 0.0
    reasoning: str = ""


class BaseSentimentScorer(ABC):
    """Abstract interface for financial text and news sentiment scoring."""

    @abstractmethod
    def score_text(self, text: str) -> float:
        """Score a single text snippet in [-1.0, 1.0]."""
        raise NotImplementedError

    def score_articles(
        self,
        symbol: str,
        articles: Sequence[NewsArticle],
        as_of: datetime,
        lookback_hours: float = 48.0,
        half_life_hours: float = 12.0,
    ) -> SentimentResult:
        """Compute causal time-decayed sentiment from articles published at or before `as_of`."""
        as_of_utc = validate_utc_timestamp(as_of)
        if lookback_hours <= 0 or half_life_hours <= 0:
            raise ValueError("lookback_hours and half_life_hours must be strictly positive")

        cutoff = as_of_utc - timedelta(hours=lookback_hours)
        clean_symbol = symbol.strip().upper()

        weighted_sum = 0.0
        total_weight = 0.0
        pos_count = 0
        neg_count = 0
        neu_count = 0
        eligible: list[tuple[datetime, str]] = []

        for article in articles:
            if article.symbol != clean_symbol:
                continue
            # Strict lookahead guard: exclude any article published after as_of
            if article.published_at > as_of_utc or article.published_at < cutoff:
                continue

            combined_text = f"{article.title}. {article.summary}".strip()
            s = self.score_text(combined_text)
            age_hours = max(0.0, (as_of_utc - article.published_at).total_seconds() / 3600.0)
            weight = math.exp(-math.log(2.0) * age_hours / half_life_hours)

            weighted_sum += s * weight
            total_weight += weight
            eligible.append((article.published_at, article.title))

            if s > 0.05:
                pos_count += 1
            elif s < -0.05:
                neg_count += 1
            else:
                neu_count += 1

        eligible.sort(key=lambda x: x[0], reverse=True)
        score = max(-1.0, min(1.0, weighted_sum / total_weight)) if total_weight > 0.0 else 0.0
        confidence = min(1.0, len(eligible) / 5.0) * abs(score) if eligible else 0.0

        return SentimentResult(
            symbol=clean_symbol,
            as_of=as_of_utc,
            score=score,
            article_count=len(eligible),
            positive_count=pos_count,
            negative_count=neg_count,
            neutral_count=neu_count,
            top_headlines=tuple(title for _, title in eligible[:5]),
            confidence=confidence,
        )


class FinancialLexiconSentimentScorer(BaseSentimentScorer):
    """Fast, deterministic financial lexicon scorer with negation and intensity handling."""

    def score_text(self, text: str) -> float:
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return 0.0

        raw_score = 0.0
        hits = 0

        for idx, tok in enumerate(tokens):
            weight = _BULLISH_WEIGHTS.get(tok) or _BEARISH_WEIGHTS.get(tok)
            if weight is None:
                continue

            # Check preceding 2 tokens for negation or intensity boosters
            window = tokens[max(0, idx - 2) : idx]
            if any(w in _NEGATIONS for w in window):
                weight = -0.75 * weight
            elif any(w in _BOOSTERS for w in window):
                weight = 1.25 * weight

            raw_score += weight
            hits += 1

        if hits == 0:
            return 0.0
        # Smooth saturation into [-1.0, 1.0]
        return math.tanh(raw_score / math.sqrt(hits))


class LLMNewsImpactScorer(BaseSentimentScorer):
    """Asset-aware LLM scorer evaluating news favorability for price rise in [-1.0, 1.0].

    Supports:
    - Local Ollama (`qwen3:8b` optimized for 6GB VRAM: `think=False`, `num_ctx=2048`, JSON mode)
    - Gemini (`GEMINI_API_KEY`) or OpenAI (`OPENAI_API_KEY`)
    - Automatic fallback to FinancialLexiconSentimentScorer when offline or unconfigured.
    """

    def __init__(
        self,
        *,
        provider: str = "auto",
        api_key: str | None = None,
        model: str | None = None,
        ollama_url: str = "http://127.0.0.1:11434",
        timeout_seconds: float = 60.0,
        fallback: BaseSentimentScorer | None = None,
    ) -> None:
        self.provider = provider.lower()
        self.api_key = api_key
        self.model = model
        self.ollama_url = ollama_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.fallback = fallback or FinancialLexiconSentimentScorer()
        self._cache: dict[str, tuple[float, float, str]] = {}

    def _is_ollama_available(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.ollama_url}/api/tags")
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                return bool(resp.status == 200)
        except Exception:  # noqa: BLE001
            return False

    def _resolve_provider_and_key(self) -> tuple[str, str] | None:
        if self.provider == "ollama":
            return ("ollama", "")
        if self.provider == "auto" and self.api_key is None and self._is_ollama_available():
            return ("ollama", "")
        if self.provider == "gemini" or (
            self.provider == "auto" and (self.api_key or os.getenv("GEMINI_API_KEY"))
        ):
            key = self.api_key or os.getenv("GEMINI_API_KEY", "")
            if key:
                return ("gemini", key)
        if self.provider == "openai" or (
            self.provider == "auto" and (self.api_key or os.getenv("OPENAI_API_KEY"))
        ):
            key = self.api_key or os.getenv("OPENAI_API_KEY", "")
            if key:
                return ("openai", key)
        return None

    def score_text(self, text: str) -> float:
        return self.fallback.score_text(text)

    def score_articles(
        self,
        symbol: str,
        articles: Sequence[NewsArticle],
        as_of: datetime,
        lookback_hours: float = 48.0,
        half_life_hours: float = 12.0,
    ) -> SentimentResult:
        as_of_utc = validate_utc_timestamp(as_of)
        base_res = self.fallback.score_articles(
            symbol,
            articles,
            as_of_utc,
            lookback_hours=lookback_hours,
            half_life_hours=half_life_hours,
        )
        if base_res.article_count == 0:
            return base_res

        creds = self._resolve_provider_and_key()
        if creds is None:
            return base_res

        clean_sym = strip_broker_suffix(symbol)
        headlines = base_res.top_headlines
        cache_key = hashlib.sha256(f"{clean_sym}|{'||'.join(headlines)}".encode()).hexdigest()
        if cache_key in self._cache:
            fav, conf, reason = self._cache[cache_key]
            return SentimentResult(
                symbol=base_res.symbol,
                as_of=as_of_utc,
                score=fav,
                article_count=base_res.article_count,
                positive_count=base_res.positive_count,
                negative_count=base_res.negative_count,
                neutral_count=base_res.neutral_count,
                top_headlines=headlines,
                confidence=conf,
                reasoning=reason,
            )

        try:
            fav, conf, reason = self._query_llm(creds[0], creds[1], clean_sym, headlines)
            self._cache[cache_key] = (fav, conf, reason)
            return SentimentResult(
                symbol=base_res.symbol,
                as_of=as_of_utc,
                score=fav,
                article_count=base_res.article_count,
                positive_count=base_res.positive_count,
                negative_count=base_res.negative_count,
                neutral_count=base_res.neutral_count,
                top_headlines=headlines,
                confidence=conf,
                reasoning=reason,
            )
        except Exception:  # noqa: BLE001
            return base_res

    def _query_llm(
        self,
        provider: str,
        api_key: str,
        symbol: str,
        headlines: tuple[str, ...],
    ) -> tuple[float, float, str]:
        prompt = (
            f"You are a quantitative market analyst. Given these recent headlines for '{symbol}', "
            f"evaluate how favorable they are for '{symbol}' price RISING over the next few hours to days. "
            f"Account for macro relationships (e.g. strong USD hurts EURUSD and XAUUSD; dovish Fed helps Gold & stocks).\n"
            f"Headlines:\n" + "\n".join(f"- {h}" for h in headlines) + "\n\n"
            'Respond ONLY with valid JSON: {"favorability": <float -1.0 to 1.0>, "confidence": <float 0.0 to 1.0>, "reasoning": "<short 1-sentence reason>"}'
        )

        if provider == "ollama":
            model_name = self.model or "qwen3:8b"
            url = f"{self.ollama_url}/api/chat"
            # Optimized for 6GB RTX 4050 VRAM: disable thinking tokens, small KV cache, JSON mode
            body = json.dumps(
                {
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "think": False,
                    "format": "json",
                    "keep_alive": "10m",
                    "options": {
                        "temperature": 0.0,
                        "num_ctx": 2048,
                        "num_predict": 120,
                    },
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                url, data=body, headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            raw_text = data["message"]["content"]
        elif provider == "gemini":
            model_name = self.model or "gemini-2.0-flash"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
            body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
            req = urllib.request.Request(
                url, data=body, headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        else:
            model_name = self.model or "gpt-4o-mini"
            url = "https://api.openai.com/v1/chat/completions"
            body = json.dumps(
                {
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            )
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_text = data["choices"][0]["message"]["content"]

        parsed = self._extract_json(raw_text)
        fav = max(-1.0, min(1.0, float(parsed.get("favorability", 0.0))))
        conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.5))))
        reason = str(parsed.get("reasoning", "")).strip()
        return fav, conf, reason

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        cleaned = text.strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
        return dict(json.loads(cleaned))


class SentimentTimelineBuilder:
    """Builds a causal bar-aligned sentiment lookup map for BacktestRunner."""

    def __init__(
        self,
        scorer: BaseSentimentScorer | None = None,
        lookback_hours: float = 48.0,
        half_life_hours: float = 12.0,
    ) -> None:
        self.scorer = scorer or FinancialLexiconSentimentScorer()
        self.lookback_hours = lookback_hours
        self.half_life_hours = half_life_hours

    def build(
        self,
        symbol: str,
        bars: Sequence[Bar],
        articles: Sequence[NewsArticle],
    ) -> dict[datetime, float]:
        """Return {bar.end_time: causal_sentiment_score} for direct BacktestRunner use."""
        timeline: dict[datetime, float] = {}
        for bar in bars:
            res = self.scorer.score_articles(
                symbol=symbol,
                articles=articles,
                as_of=bar.end_time,
                lookback_hours=self.lookback_hours,
                half_life_hours=self.half_life_hours,
            )
            timeline[bar.end_time] = res.score
        return timeline

    def build_rich_timeline(
        self,
        symbol: str,
        bars: Sequence[Bar],
        articles: Sequence[NewsArticle],
    ) -> dict[datetime, SentimentResult]:
        """Return {bar.end_time: SentimentResult} with favorability, confidence, and article counts."""
        timeline: dict[datetime, SentimentResult] = {}
        for bar in bars:
            timeline[bar.end_time] = self.scorer.score_articles(
                symbol=symbol,
                articles=articles,
                as_of=bar.end_time,
                lookback_hours=self.lookback_hours,
                half_life_hours=self.half_life_hours,
            )
        return timeline
