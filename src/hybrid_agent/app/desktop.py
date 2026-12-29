"""Windows Desktop GUI for Hybrid AI Trading Agent (XM MT5, Paper, Backtest & News)."""

import queue
import threading
import tkinter as tk
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Any

from hybrid_agent.cli import default_spec
from hybrid_agent.config.settings import AppSettings
from hybrid_agent.core.models import InstrumentSpecification, Position, Timeframe
from hybrid_agent.data.news import NewsArticle, YahooNewsProvider
from hybrid_agent.data.providers.yahoo import YahooFinanceHistoricalProvider
from hybrid_agent.execution.backtest import (
    AccountingClassification,
    BacktestConfig,
    BacktestMetrics,
    BacktestRunner,
)
from hybrid_agent.execution.base import BaseBroker
from hybrid_agent.execution.brokers import (
    AlpacaBroker,
    AlpacaConfig,
    CCXTBroker,
    CCXTConfig,
    MT5Broker,
    MT5Config,
    PaperBroker,
)
from hybrid_agent.execution.fx import currency_converter_for, historical_fx_rates
from hybrid_agent.execution.live_runner import LiveTradingAgent
from hybrid_agent.features.sentiment import (
    SentimentResult,
    SentimentTimelineBuilder,
)
from hybrid_agent.models.optimizer import OptimizationResult, WalkForwardOptimizer
from hybrid_agent.risk.policy import RiskEngine
from hybrid_agent.strategy import HybridAIStrategy, TrendMomentumStrategy


@dataclass(frozen=True)
class AccountLinkParams:
    """User-supplied account connection parameters from the GUI or Web UI."""

    broker_type: str  # "mt5", "paper", "ccxt", or "alpaca"
    login: int | None = None
    password: str | None = None
    server: str | None = None
    terminal_path: str | None = None
    require_demo: bool = True
    initial_paper_cash: float = 10_000.0
    api_key: str = ""
    api_secret: str = ""
    exchange_id: str = "bybit"
    sandbox: bool = True


class BotController:
    """Headless-testable controller powering the desktop UI."""

    def __init__(self) -> None:
        self.broker: BaseBroker | None = None
        self.specs: dict[str, InstrumentSpecification] = {}
        self.news_provider = YahooNewsProvider()
        from hybrid_agent.features.sentiment import LLMNewsImpactScorer

        self.sentiment_scorer = LLMNewsImpactScorer()
        self.data_provider = YahooFinanceHistoricalProvider()
        self.broker_type: str = "paper"

    def link_account(
        self,
        params: AccountLinkParams,
        symbols: list[str],
        *,
        mt5_client: Any | None = None,
    ) -> float:
        """Connect to XM MT5 or initialize local PaperBroker and return current equity."""
        clean_symbols = [s.strip().upper() for s in symbols if s.strip()]
        if not clean_symbols:
            clean_symbols = ["EURUSD", "XAUUSD"]

        if params.broker_type == "mt5":
            cfg = MT5Config(
                login=params.login,
                password=params.password or None,
                server=params.server or None,
                terminal_path=params.terminal_path or None,
                require_demo_account=params.require_demo,
            )
            mt5_broker = MT5Broker(cfg, client=mt5_client)
            mt5_broker.connect()
            self.broker = mt5_broker
            self.broker_type = "mt5"
            self.specs = {}
            for sym in clean_symbols:
                try:
                    self.specs[sym] = mt5_broker.get_instrument_spec(sym)
                except Exception:  # noqa: BLE001
                    self.specs[sym] = default_spec(sym)
            return mt5_broker.get_equity()

        if params.broker_type == "ccxt":
            ccxt_broker = CCXTBroker(
                CCXTConfig(
                    exchange_id=params.exchange_id,
                    api_key=params.api_key,
                    secret=params.api_secret,
                    sandbox=params.sandbox,
                )
            )
            self.broker = ccxt_broker
            self.broker_type = "ccxt"
            self.specs = {sym: default_spec(sym) for sym in clean_symbols}
            return ccxt_broker.get_equity()

        if params.broker_type == "alpaca":
            alpaca_broker = AlpacaBroker(
                AlpacaConfig(
                    api_key=params.api_key,
                    api_secret=params.api_secret,
                    paper=params.sandbox,
                )
            )
            self.broker = alpaca_broker
            self.broker_type = "alpaca"
            self.specs = {sym: default_spec(sym) for sym in clean_symbols}
            return alpaca_broker.get_equity()

        specs = {sym: default_spec(sym) for sym in clean_symbols}
        paper = PaperBroker(
            initial_cash=params.initial_paper_cash,
            specs=specs,
            data_provider=self.data_provider,
        )
        self.broker = paper
        self.broker_type = "paper"
        self.specs = specs
        return paper.get_equity()

    def disconnect(self) -> None:
        if isinstance(self.broker, MT5Broker):
            self.broker.disconnect()
        self.broker = None

    def get_snapshot(self) -> tuple[float, list[Position]]:
        if self.broker is None:
            return 0.0, []
        return self.broker.get_equity(), self.broker.get_positions()

    def run_backtest(
        self,
        symbol: str,
        days: int,
        timeframe_str: str,
        initial_cash: float,
        with_news: bool,
    ) -> BacktestMetrics:
        tf = Timeframe.from_string(timeframe_str)
        end = datetime.now(UTC)
        start = end - timedelta(days=days)
        clean_sym = symbol.strip().upper()
        bars = self.data_provider.get_historical_bars(clean_sym, tf, start, end)
        spec = default_spec(clean_sym)
        cfg = BacktestConfig(
            initial_cash=initial_cash,
            accounting_classification=AccountingClassification.LINEAR_CFD,
            fx_rates=historical_fx_rates(self.data_provider, spec, "USD", tf, start, end),
        )
        sentiment_map = None
        if with_news:
            articles = self.news_provider.fetch_news(clean_sym, limit=25)
            sentiment_map = SentimentTimelineBuilder().build(clean_sym, bars, articles)
        return BacktestRunner(cfg, HybridAIStrategy(), spec).run(bars, sentiment_map)

    def run_optimization(
        self,
        symbol: str,
        days: int,
        timeframe_str: str,
        trials: int,
    ) -> OptimizationResult:
        tf = Timeframe.from_string(timeframe_str)
        end = datetime.now(UTC)
        start = end - timedelta(days=days)
        clean_sym = symbol.strip().upper()
        bars = self.data_provider.get_historical_bars(clean_sym, tf, start, end)
        spec = default_spec(clean_sym)
        cfg = BacktestConfig(
            accounting_classification=AccountingClassification.LINEAR_CFD,
            fx_rates=historical_fx_rates(self.data_provider, spec, "USD", tf, start, end),
        )
        return WalkForwardOptimizer(cfg, spec).optimize(bars, n_trials=trials)

    def fetch_and_score_news(self, symbol: str) -> tuple[SentimentResult, list[NewsArticle]]:
        clean_sym = symbol.strip().upper()
        articles = self.news_provider.fetch_news(clean_sym, limit=20)
        res = self.sentiment_scorer.score_articles(clean_sym, articles, as_of=datetime.now(UTC))
        return res, articles


class TradingBotApp:
    """Dark-themed Windows Desktop Application for the Hybrid AI Trading Agent."""

    BG = "#0f172a"
    CARD = "#1e293b"
    FG = "#f8fafc"
    MUTED = "#94a3b8"
    ACCENT = "#38bdf8"
    GREEN = "#22c55e"
    RED = "#ef4444"

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Hybrid AI Trading Agent — Multi-Market & XM MT5")
        self.root.geometry("1160x760")
        self.root.configure(bg=self.BG)

        self.controller = BotController()
        from hybrid_agent.models import OllamaLifecycleManager

        self._ollama_mgr = OllamaLifecycleManager()
        self._ui_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._bot_stop_event = threading.Event()
        self._bot_thread: threading.Thread | None = None

        self._configure_styles()
        self._build_layout()
        self.root.after(200, self._process_ui_queue)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _configure_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=self.BG)
        style.configure("Card.TFrame", background=self.CARD)
        style.configure("TLabel", background=self.BG, foreground=self.FG, font=("Segoe UI", 10))
        style.configure(
            "Card.TLabel", background=self.CARD, foreground=self.FG, font=("Segoe UI", 10)
        )
        style.configure(
            "Title.TLabel",
            background=self.BG,
            foreground=self.ACCENT,
            font=("Segoe UI", 15, "bold"),
        )
        style.configure(
            "KPI.TLabel", background=self.CARD, foreground=self.GREEN, font=("Segoe UI", 16, "bold")
        )
        style.configure("TNotebook", background=self.BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=self.CARD, foreground=self.FG, padding=(14, 8))
        style.map(
            "TNotebook.Tab",
            background=[("selected", self.ACCENT)],
            foreground=[("selected", "#0f172a")],
        )
        style.configure(
            "Treeview",
            background=self.CARD,
            fieldbackground=self.CARD,
            foreground=self.FG,
            rowheight=26,
        )
        style.configure(
            "Treeview.Heading",
            background="#334155",
            foreground=self.FG,
            font=("Segoe UI", 9, "bold"),
        )

    def _build_layout(self) -> None:
        header = ttk.Frame(self.root, padding=(16, 12))
        header.pack(fill="x")
        ttk.Label(header, text="Hybrid AI Trading Agent", style="Title.TLabel").pack(side="left")
        self.status_var = tk.StringVar(value="Account: Disconnected  |  Bot: Idle")
        ttk.Label(header, textvariable=self.status_var, foreground=self.MUTED).pack(side="right")

        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True, padx=14, pady=(0, 14))

        self.tab_account = ttk.Frame(notebook, padding=14)
        self.tab_dashboard = ttk.Frame(notebook, padding=14)
        self.tab_backtest = ttk.Frame(notebook, padding=14)
        self.tab_news = ttk.Frame(notebook, padding=14)

        notebook.add(self.tab_account, text="1. Link Account & Run Bot")
        notebook.add(self.tab_dashboard, text="2. Live Dashboard")
        notebook.add(self.tab_backtest, text="3. Backtest & Optimize")
        notebook.add(self.tab_news, text="4. News & Sentiment")

        self._build_account_tab()
        self._build_dashboard_tab()
        self._build_backtest_tab()
        self._build_news_tab()

    def _build_account_tab(self) -> None:
        left = ttk.Frame(self.tab_account, style="Card.TFrame", padding=16)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))

        ttk.Label(
            left,
            text="Link Broker / XM MT5 Account",
            style="Card.TLabel",
            font=("Segoe UI", 12, "bold"),
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 12))

        self.broker_var = tk.StringVar(value="mt5")
        ttk.Label(left, text="Broker Mode:", style="Card.TLabel").grid(
            row=1, column=0, sticky="w", pady=4
        )
        ttk.Combobox(
            left, textvariable=self.broker_var, values=["mt5", "paper"], state="readonly", width=28
        ).grid(row=1, column=1, sticky="w", pady=4)

        self.login_var = tk.StringVar()
        self.password_var = tk.StringVar()
        self.server_var = tk.StringVar(value="XMGlobal-MT5 5")
        self.terminal_var = tk.StringVar()
        self.paper_cash_var = tk.StringVar(value="10000")
        self.demo_only_var = tk.BooleanVar(value=True)

        fields = [
            ("MT5 Login ID (optional if open):", self.login_var, False),
            ("MT5 Password:", self.password_var, True),
            ("XM / MT5 Server:", self.server_var, False),
            ("MT5 terminal64.exe (optional):", self.terminal_var, False),
            ("Paper Starting Cash ($):", self.paper_cash_var, False),
        ]
        for idx, (label, var, secret) in enumerate(fields, start=2):
            ttk.Label(left, text=label, style="Card.TLabel").grid(
                row=idx, column=0, sticky="w", pady=4
            )
            entry = ttk.Entry(left, textvariable=var, width=31, show="*" if secret else "")
            entry.grid(row=idx, column=1, sticky="w", pady=4)
            if "terminal64" in label:
                ttk.Button(left, text="Browse", command=self._browse_terminal).grid(
                    row=idx, column=2, padx=6
                )

        ttk.Checkbutton(
            left,
            text="Safety Guard: Require Demo / Competition Account Only",
            variable=self.demo_only_var,
        ).grid(row=7, column=0, columnspan=3, sticky="w", pady=10)

        btn_row = ttk.Frame(left, style="Card.TFrame")
        btn_row.grid(row=8, column=0, columnspan=3, sticky="w", pady=8)
        ttk.Button(btn_row, text="Link & Connect Account", command=self._on_connect).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(btn_row, text="Disconnect", command=self._on_disconnect).pack(side="left")

        right = ttk.Frame(self.tab_account, style="Card.TFrame", padding=16)
        right.pack(side="right", fill="both", expand=True, padx=(8, 0))

        ttk.Label(
            right, text="Trading & Bot Settings", style="Card.TLabel", font=("Segoe UI", 12, "bold")
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))

        self.symbols_var = tk.StringVar(value="EURUSD, XAUUSD")
        self.timeframe_var = tk.StringVar(value="1h")
        self.poll_var = tk.StringVar(value="60")
        self.strategy_var = tk.StringVar(value="HybridAI (Tech + Trend + News)")

        ttk.Label(right, text="Symbols (comma-separated):", style="Card.TLabel").grid(
            row=1, column=0, sticky="w", pady=4
        )
        ttk.Entry(right, textvariable=self.symbols_var, width=30).grid(
            row=1, column=1, sticky="w", pady=4
        )

        ttk.Label(right, text="Timeframe:", style="Card.TLabel").grid(
            row=2, column=0, sticky="w", pady=4
        )
        ttk.Combobox(
            right,
            textvariable=self.timeframe_var,
            values=["1m", "5m", "15m", "1h", "4h", "1d"],
            state="readonly",
            width=27,
        ).grid(row=2, column=1, sticky="w", pady=4)

        ttk.Label(right, text="Poll Interval (seconds):", style="Card.TLabel").grid(
            row=3, column=0, sticky="w", pady=4
        )
        ttk.Entry(right, textvariable=self.poll_var, width=30).grid(
            row=3, column=1, sticky="w", pady=4
        )

        ttk.Label(right, text="Strategy:", style="Card.TLabel").grid(
            row=4, column=0, sticky="w", pady=4
        )
        ttk.Combobox(
            right,
            textvariable=self.strategy_var,
            values=["HybridAI (Tech + Trend + News)", "TrendMomentum"],
            state="readonly",
            width=27,
        ).grid(row=4, column=1, sticky="w", pady=4)

        run_row = ttk.Frame(right, style="Card.TFrame")
        run_row.grid(row=5, column=0, columnspan=2, sticky="w", pady=16)
        ttk.Button(run_row, text="Start Trading Bot", command=self._on_start_bot).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(run_row, text="Stop Bot", command=self._on_stop_bot).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(run_row, text="Run Single Cycle", command=self._on_single_cycle).pack(
            side="left"
        )

    def _build_dashboard_tab(self) -> None:
        kpi_frame = ttk.Frame(self.tab_dashboard)
        kpi_frame.pack(fill="x", pady=(0, 12))

        self.equity_kpi = tk.StringVar(value="$0.00")
        self.pos_count_kpi = tk.StringVar(value="0")
        self.pnl_kpi = tk.StringVar(value="$0.00")

        for title, var in [
            ("Account Equity", self.equity_kpi),
            ("Open Positions", self.pos_count_kpi),
            ("Unrealized P&L", self.pnl_kpi),
        ]:
            card = ttk.Frame(kpi_frame, style="Card.TFrame", padding=14)
            card.pack(side="left", fill="x", expand=True, padx=4)
            ttk.Label(card, text=title, style="Card.TLabel", foreground=self.MUTED).pack(anchor="w")
            ttk.Label(card, textvariable=var, style="KPI.TLabel").pack(anchor="w", pady=(4, 0))

        ttk.Button(kpi_frame, text="Refresh", command=self._refresh_dashboard).pack(
            side="right", padx=6
        )

        cols = ("symbol", "side", "qty", "entry", "current", "sl", "pnl")
        self.pos_tree = ttk.Treeview(self.tab_dashboard, columns=cols, show="headings", height=8)
        for col, hdr in [
            ("symbol", "Symbol"),
            ("side", "Side"),
            ("qty", "Quantity"),
            ("entry", "Entry Price"),
            ("current", "Current Price"),
            ("sl", "Stop Loss"),
            ("pnl", "Unrealized P&L"),
        ]:
            self.pos_tree.heading(col, text=hdr)
            self.pos_tree.column(col, width=140, anchor="center")
        self.pos_tree.pack(fill="x", pady=(0, 12))

        ttk.Label(self.tab_dashboard, text="Live Execution & Analysis Log:").pack(anchor="w")
        self.log_box = scrolledtext.ScrolledText(
            self.tab_dashboard,
            height=13,
            bg=self.CARD,
            fg=self.FG,
            insertbackground=self.FG,
            font=("Consolas", 9),
        )
        self.log_box.pack(fill="both", expand=True, pady=(4, 0))

    def _build_backtest_tab(self) -> None:
        ctrl = ttk.Frame(self.tab_backtest, style="Card.TFrame", padding=12)
        ctrl.pack(fill="x", pady=(0, 12))

        self.bt_symbol_var = tk.StringVar(value="XAUUSD")
        self.bt_days_var = tk.StringVar(value="59")
        self.bt_tf_var = tk.StringVar(value="1h")
        self.bt_cash_var = tk.StringVar(value="10000")
        self.bt_trials_var = tk.StringVar(value="15")
        self.bt_news_var = tk.BooleanVar(value=True)

        ttk.Label(ctrl, text="Symbol:", style="Card.TLabel").grid(row=0, column=0, padx=6, pady=4)
        ttk.Entry(ctrl, textvariable=self.bt_symbol_var, width=12).grid(row=0, column=1, padx=6)
        ttk.Label(ctrl, text="Days:", style="Card.TLabel").grid(row=0, column=2, padx=6)
        ttk.Entry(ctrl, textvariable=self.bt_days_var, width=8).grid(row=0, column=3, padx=6)
        ttk.Label(ctrl, text="TF:", style="Card.TLabel").grid(row=0, column=4, padx=6)
        ttk.Combobox(
            ctrl,
            textvariable=self.bt_tf_var,
            values=["5m", "15m", "1h", "1d"],
            width=8,
            state="readonly",
        ).grid(row=0, column=5, padx=6)
        ttk.Label(ctrl, text="Cash ($):", style="Card.TLabel").grid(row=0, column=6, padx=6)
        ttk.Entry(ctrl, textvariable=self.bt_cash_var, width=10).grid(row=0, column=7, padx=6)
        ttk.Checkbutton(ctrl, text="Use News Sentiment", variable=self.bt_news_var).grid(
            row=0, column=8, padx=8
        )
        ttk.Button(ctrl, text="Run Backtest", command=self._on_run_backtest).grid(
            row=0, column=9, padx=6
        )

        ttk.Label(ctrl, text="Optuna Trials:", style="Card.TLabel").grid(
            row=1, column=0, padx=6, pady=6
        )
        ttk.Entry(ctrl, textvariable=self.bt_trials_var, width=12).grid(row=1, column=1, padx=6)
        ttk.Button(ctrl, text="Optimize for Profit", command=self._on_run_optimize).grid(
            row=1, column=9, padx=6
        )

        self.bt_output = scrolledtext.ScrolledText(
            self.tab_backtest, bg=self.CARD, fg=self.FG, font=("Consolas", 10)
        )
        self.bt_output.pack(fill="both", expand=True)

    def _build_news_tab(self) -> None:
        top = ttk.Frame(self.tab_news, style="Card.TFrame", padding=12)
        top.pack(fill="x", pady=(0, 10))

        self.news_symbol_var = tk.StringVar(value="XAUUSD")
        self.news_score_var = tk.StringVar(value="Sentiment Score: --")
        ttk.Label(top, text="Symbol:", style="Card.TLabel").pack(side="left", padx=(0, 6))
        ttk.Entry(top, textvariable=self.news_symbol_var, width=16).pack(side="left", padx=(0, 10))
        ttk.Button(top, text="Fetch & Score News", command=self._on_fetch_news).pack(
            side="left", padx=(0, 16)
        )
        ttk.Label(
            top,
            textvariable=self.news_score_var,
            style="Card.TLabel",
            font=("Segoe UI", 11, "bold"),
        ).pack(side="left")

        cols = ("time", "publisher", "title")
        self.news_tree = ttk.Treeview(self.tab_news, columns=cols, show="headings")
        self.news_tree.heading("time", text="Published (UTC)")
        self.news_tree.heading("publisher", text="Publisher")
        self.news_tree.heading("title", text="Headline")
        self.news_tree.column("time", width=180)
        self.news_tree.column("publisher", width=160)
        self.news_tree.column("title", width=720)
        self.news_tree.pack(fill="both", expand=True)

    def _browse_terminal(self) -> None:
        path = filedialog.askopenfilename(
            title="Select MetaTrader 5 terminal64.exe",
            filetypes=[("Executable", "*.exe"), ("All Files", "*.*")],
        )
        if path:
            self.terminal_var.set(path)

    def _log(self, msg: str) -> None:
        ts = datetime.now(UTC).strftime("%H:%M:%S UTC")
        self._ui_queue.put(("log", f"[{ts}] {msg}\n"))

    def _on_connect(self) -> None:
        try:
            login_txt = self.login_var.get().strip()
            params = AccountLinkParams(
                broker_type=self.broker_var.get(),
                login=int(login_txt) if login_txt else None,
                password=self.password_var.get(),
                server=self.server_var.get().strip(),
                terminal_path=self.terminal_var.get().strip(),
                require_demo=self.demo_only_var.get(),
                initial_paper_cash=float(self.paper_cash_var.get() or 10_000.0),
            )
            symbols = [s.strip().upper() for s in self.symbols_var.get().split(",") if s.strip()]
            equity = self.controller.link_account(params, symbols)
            self.status_var.set(
                f"Account: Connected ({params.broker_type.upper()})  |  Equity: ${equity:,.2f}"
            )
            self._log(f"Connected to {params.broker_type.upper()} account. Equity: ${equity:,.2f}")
            self._refresh_dashboard()
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Connection Error", str(exc))
            self._log(f"Connection failed: {exc}")

    def _on_disconnect(self) -> None:
        self._on_stop_bot()
        self.controller.disconnect()
        self.status_var.set("Account: Disconnected  |  Bot: Idle")
        self._log("Disconnected from broker.")

    def _build_live_agent(self) -> LiveTradingAgent:
        assert self.controller.broker is not None
        settings = AppSettings()
        risk = RiskEngine(
            settings=settings,
            converter=currency_converter_for(self.controller.broker, settings.account_currency),
        )
        base = TrendMomentumStrategy()
        from hybrid_agent.models import ExperienceStore, LightGBMSignalModel, SymbolModelManager

        mgr = SymbolModelManager()
        symbols = list(self.controller.specs.keys())
        ml_model: LightGBMSignalModel | None = None
        if symbols:
            try:
                ml_model, rep = mgr.get_or_train(symbols[0])
                if rep is not None:
                    self._log(
                        f"Trained dedicated {symbols[0]} model ({rep.device_used}): "
                        f"samples={rep.samples}, val_acc={rep.val_accuracy:.1%}"
                    )
            except Exception as exc:  # noqa: BLE001
                self._log(f"Auto-train skipped ({exc}); using rule+sentiment mode.")
        if ml_model is None:
            fallback_path = mgr.model_dir / "hybrid_lgbm.pkl"
            if fallback_path.exists():
                ml_model = LightGBMSignalModel.load(fallback_path)
        strat = (
            HybridAIStrategy(base_strategy=base, ml_model=ml_model)
            if "Hybrid" in self.strategy_var.get()
            else base
        )
        return LiveTradingAgent(
            broker=self.controller.broker,
            strategy=strat,
            risk_engine=risk,
            specs=self.controller.specs,
            news_provider=self.controller.news_provider,
            sentiment_scorer=self.controller.sentiment_scorer,
            experience_store=ExperienceStore(),
            timeframe=Timeframe.from_string(self.timeframe_var.get()),
        )

    def _on_single_cycle(self) -> None:
        if self.controller.broker is None:
            messagebox.showwarning("Not Connected", "Please link/connect an account first.")
            return
        symbols = list(self.controller.specs.keys())

        def worker() -> None:
            try:
                agent = self._build_live_agent()
                orders = agent.run_once(symbols)
                self._log(f"Cycle complete on {symbols}: {len(orders)} order(s) submitted.")
                self._ui_queue.put(("refresh", None))
            except Exception as exc:  # noqa: BLE001
                self._log(f"Cycle error: {exc}")

        threading.Thread(target=worker, daemon=True).start()

    def _on_start_bot(self) -> None:
        if self.controller.broker is None:
            messagebox.showwarning("Not Connected", "Please link/connect an account first.")
            return
        if self._bot_thread is not None and self._bot_thread.is_alive():
            return

        self._bot_stop_event.clear()
        poll_sec = max(5.0, float(self.poll_var.get() or 60.0))
        symbols = list(self.controller.specs.keys())
        self.status_var.set(
            f"Account: Connected ({self.controller.broker_type.upper()})  |  Bot: INITIALIZING..."
        )
        self._log("Booting Hybrid AI Bot: Step 1/2 initializing Qwen3:8B Market Researcher...")

        def loop() -> None:
            try:
                active_llm = self._ollama_mgr.initialize()
                if active_llm:
                    self.controller.sentiment_scorer.model = active_llm
                    self._log(f"Qwen Market Researcher ready ({active_llm}).")
                else:
                    self._log("Ollama not available; using API/lexicon fallback.")

                self._log(
                    f"Booting Hybrid AI Bot: Step 2/2 loading/training ML models for {symbols}..."
                )
                agent = self._build_live_agent()
                self._ui_queue.put(
                    (
                        "status",
                        f"Account: Connected ({self.controller.broker_type.upper()})  |  Bot: RUNNING",
                    )
                )
                self._log(f"Hybrid AI Bot READY & ACTIVE for {symbols} (poll={poll_sec}s)")
            except Exception as exc:  # noqa: BLE001
                self._log(f"Startup error: {exc}")
                return

            while not self._bot_stop_event.is_set():
                try:
                    orders = agent.run_once(symbols)
                    if orders:
                        for o in orders:
                            self._log(
                                f"ORDER {o.symbol} {o.side.value} qty={o.quantity} SL={o.stop_loss_price} TP={o.take_profit_price}"
                            )
                    else:
                        self._log(f"Scanned {symbols} — no new setups.")
                    self._ui_queue.put(("refresh", None))
                except Exception as exc:  # noqa: BLE001
                    self._log(f"Bot error: {exc}")
                self._bot_stop_event.wait(poll_sec)

        self._bot_thread = threading.Thread(target=loop, daemon=True)
        self._bot_thread.start()

    def _on_stop_bot(self) -> None:
        self._bot_stop_event.set()
        if self.controller.broker is not None:
            self.status_var.set(
                f"Account: Connected ({self.controller.broker_type.upper()})  |  Bot: Stopped"
            )
        self._log("Bot stopped.")

    def _refresh_dashboard(self) -> None:
        try:
            equity, positions = self.controller.get_snapshot()
        except Exception as exc:  # noqa: BLE001
            self._log(f"Dashboard refresh error: {exc}")
            return

        self.equity_kpi.set(f"${equity:,.2f}")
        self.pos_count_kpi.set(str(len(positions)))
        total_pnl = sum(p.unrealized_pnl for p in positions)
        self.pnl_kpi.set(f"${total_pnl:+,.2f}")

        for item in self.pos_tree.get_children():
            self.pos_tree.delete(item)
        for p in positions:
            self.pos_tree.insert(
                "",
                "end",
                values=(
                    p.symbol,
                    p.side.value,
                    f"{p.quantity:.4f}",
                    f"{p.average_entry_price:.5f}",
                    f"{p.current_price:.5f}",
                    f"{p.stop_loss_price:.5f}" if p.stop_loss_price else "--",
                    f"${p.unrealized_pnl:+,.2f}",
                ),
            )

    def _on_run_backtest(self) -> None:
        sym = self.bt_symbol_var.get()
        days = int(self.bt_days_var.get() or 59)
        tf = self.bt_tf_var.get()
        cash = float(self.bt_cash_var.get() or 10_000.0)
        use_news = self.bt_news_var.get()
        self.bt_output.insert("end", f"Running backtest for {sym} ({days}d, {tf})...\n")

        def worker() -> None:
            try:
                m = self.controller.run_backtest(sym, days, tf, cash, use_news)
                report = (
                    f"\n=== BACKTEST REPORT: {m.symbol} ===\n"
                    f"Bars: {m.total_bars} | Fills: {m.total_fills} | Closed Trades: {m.closed_trades}\n"
                    f"Win Rate: {m.win_rate:.1%} ({m.winning_trades}W / {m.losing_trades}L)\n"
                    f"Initial: ${m.initial_equity:,.2f} -> Final: ${m.final_equity:,.2f}\n"
                    f"Net Profit: ${m.net_profit:+,.2f} ({m.return_pct:+.2f}%)\n"
                    f"Max Drawdown: {m.max_drawdown_pct:.2f}% | Sharpe: {m.sharpe_ratio:.2f}\n\n"
                )
                self._ui_queue.put(("bt_out", report))
            except Exception as exc:  # noqa: BLE001
                self._ui_queue.put(("bt_out", f"Backtest error: {exc}\n"))

        threading.Thread(target=worker, daemon=True).start()

    def _on_run_optimize(self) -> None:
        sym = self.bt_symbol_var.get()
        days = int(self.bt_days_var.get() or 59)
        tf = self.bt_tf_var.get()
        trials = int(self.bt_trials_var.get() or 15)
        self.bt_output.insert(
            "end", f"Running Optuna optimization ({trials} trials) for {sym}...\n"
        )

        def worker() -> None:
            try:
                r = self.controller.run_optimization(sym, days, tf, trials)
                report = (
                    f"\n=== OPTUNA WALK-FORWARD RESULT: {sym} ===\n"
                    f"Best Params: {r.best_params}\n"
                    f"In-Sample Return:  {r.in_sample_metrics.return_pct:+.2f}% (DD={r.in_sample_metrics.max_drawdown_pct:.2f}%)\n"
                    f"Out-Sample Return: {r.out_of_sample_metrics.return_pct:+.2f}% (DD={r.out_of_sample_metrics.max_drawdown_pct:.2f}%)\n\n"
                )
                self._ui_queue.put(("bt_out", report))
            except Exception as exc:  # noqa: BLE001
                self._ui_queue.put(("bt_out", f"Optimization error: {exc}\n"))

        threading.Thread(target=worker, daemon=True).start()

    def _on_fetch_news(self) -> None:
        sym = self.news_symbol_var.get()

        def worker() -> None:
            try:
                res, articles = self.controller.fetch_and_score_news(sym)
                self._ui_queue.put(("news", (res, articles)))
            except Exception as exc:  # noqa: BLE001
                self._log(f"News error: {exc}")

        threading.Thread(target=worker, daemon=True).start()

    def _process_ui_queue(self) -> None:
        while not self._ui_queue.empty():
            kind, payload = self._ui_queue.get_nowait()
            if kind == "log":
                self.log_box.insert("end", payload)
                self.log_box.see("end")
            elif kind == "status":
                self.status_var.set(payload)
            elif kind == "refresh":
                self._refresh_dashboard()
            elif kind == "bt_out":
                self.bt_output.insert("end", payload)
                self.bt_output.see("end")
            elif kind == "news":
                res, articles = payload
                self.news_score_var.set(
                    f"Sentiment: {res.score:+.2f} ({res.article_count} articles: {res.positive_count}+ / {res.negative_count}-)"
                )
                for item in self.news_tree.get_children():
                    self.news_tree.delete(item)
                for a in articles:
                    self.news_tree.insert(
                        "",
                        "end",
                        values=(a.published_at.strftime("%Y-%m-%d %H:%M"), a.publisher, a.title),
                    )
        self.root.after(200, self._process_ui_queue)

    def _on_close(self) -> None:
        self._on_stop_bot()
        self.controller.disconnect()
        self._ollama_mgr.shutdown()
        self.root.destroy()


def main() -> int:
    root = tk.Tk()
    TradingBotApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
