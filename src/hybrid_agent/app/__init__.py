"""Cross-platform Desktop and Web UI applications for Hybrid AI Trading Agent."""

from hybrid_agent.app.desktop import TradingBotApp, main
from hybrid_agent.app.web import WebBotRuntime, serve_web

__all__ = ["TradingBotApp", "WebBotRuntime", "main", "serve_web"]
