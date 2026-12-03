# Hybrid AI Trading Agent

A modular, cross-platform quantitative trading platform combining **deterministic rule-based strategies**, **higher-timeframe (HTF) trend alignment**, **local LLM news & macro sentiment evaluation (Ollama Qwen3-8B)**, **GPU+CPU ensemble machine learning (XGBoost CUDA + LightGBM)**, **event-driven backtesting**, and **paper/demo execution**.

> **CRITICAL NOTICE**: This repository is built for **Research, Backtesting, and Paper/Demo Trading**. Always validate strategies on a paper or demo account before considering live capital.

---

## Key Capabilities

1. **Unanimous 4-Engine Trade Consensus (`HybridAIStrategy`)**
   Trades are only executed when **all active engines** return a positive directional affirmation:
   - **Engine 1 — Hard-Coded Technical Rules**: `TrendMomentumStrategy` (EMA/ADX/RSI/MACD/ATR) or `ScalpingStrategy` (tight ATR-scaled SL/TP, RSI pullbacks, Bollinger Band/EMA micro-signals).
   - **Engine 2 — Higher-Timeframe (HTF) Trend Filter**: `compute_htf_trend` ensures entries align with the broader macro trend.
   - **Engine 3 — News & Macro Sentiment**: Pulls company, supplier, competitor, funding, and government policy news (`YahooNewsProvider`, `HistoricalGDELTNewsProvider`) and scores impact via local **Ollama (`qwen3:8b`) Market Researcher** (`src/hybrid_agent/prompts/market_researcher.md`) with automatic fallback to `LLMNewsImpactScorer` / `FinancialLexiconSentimentScorer`.
   - **Engine 4 — GPU+CPU ML Signal Ensemble (`LightGBMSignalModel`)**: Hybrid **XGBoost (RTX CUDA GPU)** + **LightGBM (multi-core CPU)** trained on causal `[Chart + News]` features (`chart_features.py` + `sentiment.py`), with per-symbol auto-training and caching (`SymbolModelManager`) and self-improving trade journaling (`ExperienceStore`).

2. **Cross-Platform Interfaces**
   - **Web Dashboard (`hybrid_agent.app.web`)**: Runs on Windows, macOS, and Linux via any browser (`Launch_Web_Dashboard.bat` or `python -m hybrid_agent.cli web`).
   - **Desktop GUI (`hybrid_agent.app.desktop`)**: Native Tkinter/Matplotlib desktop app (`Launch_Hybrid_Trader.bat`).
   - **Unified CLI (`hybrid_agent.cli`)**: Commands for `backtest`, `optimize`, `train`, `trade`, and `web`.

3. **Backtesting, Optimization & Validation**
   - **Event-Driven Backtest Engine (`execution/backtest/`)**: Chronological next-bar execution, bid/ask spread, slippage, commission, volume liquidity limits, conservative stop-first bracket matching, and multi-currency `CashBook`.
   - **Walk-Forward Optuna Optimizer (`WalkForwardOptimizer`)** & **Monte Carlo Stress Testing (`MonteCarloValidator`)**.
   - **Crypto-to-Assets Capital Allocator (`ProfitAllocator`)**: Routes crypto profits into long-term equity/asset accumulation and transitions to dedicated daily scalping once asset thresholds are met.

4. **Paper & Demo Broker Adapters (`execution/brokers/`)**
   - `PaperBroker` (built-in simulated paper account)
   - `MT5Broker` (MetaTrader 5 / XM Demo)
   - `AlpacaBroker` (Alpaca Paper / Live equities & crypto)
   - `CCXTBroker` (Multi-exchange crypto testnet/live)

---

## Documentation Index

- [Development Status & Verification Log](DEVELOPMENT_STATUS.md)
- [System Architecture](docs/ARCHITECTURE.md)
- [Project Roadmap](docs/ROADMAP.md)
- [Vision & Principles](docs/VISION.md)
- [Component Decisions](docs/COMPONENT_DECISIONS.md)
- [Comparative Research Register](docs/RESEARCH_REGISTER.md)
- [Risk Policy & Circuit Breakers](docs/RISK_POLICY.md)
- [Data Pipeline & Backtesting](docs/DATA_AND_BACKTESTING.md)
- [Backtest Engine Architecture](docs/BACKTEST_ENGINE_ARCHITECTURE.md)
- [Backtest Evaluation](docs/BACKTEST_EVALUATION.md)
- [Regulatory & Broker Isolation](docs/REGULATORY_AND_BROKER_NOTES.md)

---

## Quickstart

### Prerequisites
- Python 3.12+ (64-bit)
- Optional: NVIDIA GPU + CUDA for accelerated XGBoost training
- Optional: [Ollama](https://ollama.com/) with `qwen3:8b` for local LLM market sentiment analysis

### Setup
```bash
# Clone the repository
git clone https://github.com/Yokaham/hybrid-ai-trading-agent.git
cd hybrid-ai-trading-agent

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows (or: source .venv/bin/activate on macOS/Linux)

# Install in editable mode with development dependencies
pip install -e ".[dev]"

# Copy environment template
copy .env.example .env

# Run test suite & linter
pytest -q
ruff check src tests
```

### Launching the Bot
```bash
# Cross-platform Web Dashboard (Windows / macOS / Linux)
python -m hybrid_agent.cli web --host 127.0.0.1 --port 8000

# Desktop GUI (Windows)
Launch_Hybrid_Trader.bat

# Run a backtest on Yahoo Finance data
python -m hybrid_agent.cli backtest --symbol NVDA --days 365 --timeframe 1d --with-news

# Train the GPU+CPU [Chart + News] ML ensemble
python -m hybrid_agent.cli train --symbols AAPL NVDA US500 XAUUSD BTC-USD --days 365 --timeframe 1d

# Start Paper Trading
python -m hybrid_agent.cli trade --broker paper --symbols AAPL NVDA --timeframe 1h --iterations 10
```

---

## License

This project is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
