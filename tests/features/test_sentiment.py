"""Unit tests for causal news sentiment scoring and timeline alignment."""

from datetime import UTC, datetime, timedelta

from hybrid_agent.core.models import Bar
from hybrid_agent.data.news import NewsArticle
from hybrid_agent.features.sentiment import (
    FinancialLexiconSentimentScorer,
    SentimentTimelineBuilder,
)


def test_lexicon_scorer_polarity_and_negation() -> None:
    scorer = FinancialLexiconSentimentScorer()

    pos = scorer.score_text("Gold surges sharply after strong growth beat")
    neg = scorer.score_text("Stock plunges on weak earnings and recession warning")
    negated = scorer.score_text("Company fails to rally and does not beat estimates")

    assert pos > 0.4
    assert neg < -0.4
    assert negated < 0.0


def test_sentiment_scorer_enforces_strict_lookahead_guard_and_time_decay() -> None:
    scorer = FinancialLexiconSentimentScorer()
    t_now = datetime(2025, 1, 10, 12, 0, tzinfo=UTC)

    articles = [
        NewsArticle(
            article_id="recent-pos",
            symbol="XAUUSD",
            title="Gold rallies strongly on safe-haven demand",
            summary="",
            publisher="Reuters",
            published_at=t_now - timedelta(hours=1),
        ),
        NewsArticle(
            article_id="old-neg",
            symbol="XAUUSD",
            title="Gold drops on profit taking",
            summary="",
            publisher="Reuters",
            published_at=t_now - timedelta(hours=36),
        ),
        NewsArticle(
            article_id="future-leak",
            symbol="XAUUSD",
            title="Gold crashes in future headline",
            summary="",
            publisher="Reuters",
            published_at=t_now + timedelta(minutes=1),
        ),
    ]

    result = scorer.score_articles("XAUUSD", articles, as_of=t_now)
    # Future article MUST be excluded (only 2 articles counted)
    assert result.article_count == 2
    assert "Gold crashes in future headline" not in result.top_headlines
    # Recent positive outweighs 36h-old negative due to 12h half-life decay
    assert result.score > 0.0


def test_sentiment_timeline_builder_aligns_causally_to_bars() -> None:
    t0 = datetime(2025, 1, 10, 10, 0, tzinfo=UTC)
    bars = [
        Bar(
            symbol="AAPL",
            start_time=t0,
            end_time=t0 + timedelta(hours=1),
            open=150.0,
            high=151.0,
            low=149.0,
            close=150.5,
            volume=1000.0,
        ),
        Bar(
            symbol="AAPL",
            start_time=t0 + timedelta(hours=1),
            end_time=t0 + timedelta(hours=2),
            open=150.5,
            high=153.0,
            low=150.0,
            close=152.5,
            volume=1200.0,
        ),
    ]
    articles = [
        NewsArticle(
            article_id="n1",
            symbol="AAPL",
            title="Apple surges on upgrade and strong demand",
            summary="",
            publisher="CNBC",
            published_at=t0 + timedelta(hours=1, minutes=30),
        )
    ]

    timeline = SentimentTimelineBuilder().build("AAPL", bars, articles)
    assert timeline[bars[0].end_time] == 0.0
    assert timeline[bars[1].end_time] > 0.3


def test_llm_news_impact_scorer_ollama_qwen_optimized_payload() -> None:
    import json
    from unittest.mock import MagicMock, patch

    from hybrid_agent.features.sentiment import LLMNewsImpactScorer

    t_now = datetime(2025, 1, 10, 14, 0, tzinfo=UTC)
    articles = [
        NewsArticle(
            article_id="q1",
            symbol="XAUUSD",
            title="Strong US jobs report boosts Treasury yields and Dollar",
            summary="",
            publisher="Reuters",
            published_at=t_now - timedelta(hours=1),
        )
    ]

    mock_resp = MagicMock()
    mock_resp.status = 200
    mock_resp.read.return_value = json.dumps(
        {
            "message": {
                "content": json.dumps(
                    {
                        "favorability": -0.65,
                        "confidence": 0.85,
                        "reasoning": "Stronger USD and higher yields weigh on Gold.",
                    }
                )
            }
        }
    ).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp

    with patch(
        "hybrid_agent.features.sentiment.urllib.request.urlopen", return_value=mock_resp
    ) as mock_open:
        scorer = LLMNewsImpactScorer(provider="ollama", model="qwen3:8b")
        res = scorer.score_articles("XAUUSD", articles, as_of=t_now)

    assert res.score == -0.65
    assert res.confidence == 0.85
    assert "Gold" in res.reasoning
    sent_req = mock_open.call_args[0][0]
    sent_body = json.loads(sent_req.data.decode("utf-8"))
    assert sent_body["model"] == "qwen3:8b"
    assert sent_body["think"] is False
    assert sent_body["options"]["num_ctx"] == 2048
