"""Cross-platform Web Dashboard (Windows, macOS, Linux, Mobile Browser) for Hybrid AI Trading Agent."""

import hmac
import json
import os
import secrets
import threading
import webbrowser
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from hybrid_agent.app.desktop import AccountLinkParams, BotController
from hybrid_agent.app.observability import (
    get_experiment_overview,
    get_experiment_strategies,
    get_strategy_decisions,
    list_experiments,
)
from hybrid_agent.config.settings import AppSettings
from hybrid_agent.core.models import Position, Timeframe
from hybrid_agent.execution.fx import currency_converter_for
from hybrid_agent.execution.live_runner import LiveTradingAgent
from hybrid_agent.models import (
    ExperienceStore,
    LightGBMSignalModel,
    OllamaLifecycleManager,
    SymbolModelManager,
)
from hybrid_agent.risk.policy import RiskEngine
from hybrid_agent.strategy import HybridAIStrategy, TrendMomentumStrategy

_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Hybrid AI Trading Agent</title>
  <style>
    :root { --bg:#0f172a; --card:#1e293b; --fg:#f8fafc; --muted:#94a3b8; --accent:#38bdf8; --green:#22c55e; --red:#ef4444; }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, sans-serif; }
    body { margin:0; background:var(--bg); color:var(--fg); padding:16px; }
    .wrap { max-width:1160px; margin:0 auto; }
    header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:16px; }
    h1 { margin:0; color:var(--accent); font-size:1.35rem; }
    .badge { background:var(--card); padding:6px 12px; border-radius:8px; color:var(--muted); font-size:0.9rem; }
    .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap:14px; margin-bottom:14px; }
    .card { background:var(--card); border-radius:12px; padding:16px; }
    .card h2 { margin:0 0 12px; font-size:1.05rem; color:var(--accent); }
    label { display:block; font-size:0.85rem; color:var(--muted); margin:8px 0 4px; }
    input, select { width:100%; padding:8px 10px; border-radius:6px; border:1px solid #334155; background:#0f172a; color:var(--fg); }
    .row { display:flex; gap:8px; flex-wrap:wrap; margin-top:12px; }
    button { padding:9px 14px; border:none; border-radius:6px; cursor:pointer; font-weight:600; background:var(--accent); color:#0f172a; }
    button.sec { background:#334155; color:var(--fg); }
    button.danger { background:var(--red); color:#fff; }
    button.ok { background:var(--green); color:#0f172a; }
    .kpis { display:grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap:10px; margin-bottom:14px; }
    .kpi { background:var(--card); padding:14px; border-radius:10px; }
    .kpi span { color:var(--muted); font-size:0.85rem; }
    .kpi strong { display:block; font-size:1.4rem; color:var(--green); margin-top:4px; }
    table { width:100%; border-collapse:collapse; font-size:0.9rem; }
    th, td { text-align:left; padding:8px; border-bottom:1px solid #334155; }
    pre { background:#0b1220; padding:12px; border-radius:8px; max-height:220px; overflow:auto; font-size:0.82rem; white-space:pre-wrap; }
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Hybrid AI Trading Agent (Cross-Platform)</h1>
    <div class="badge" id="statusBadge">Account: Disconnected | Bot: Idle</div>
    <div class="badge" style="border:1px solid #f59e0b; color:#fbbf24;">PAPER TRADING ONLY (Live Disabled)</div>
    <div class="badge" id="healthBadge">Health: Checking...</div>
  </header>
  <div id="errBanner" style="display:none; background:#7f1d1d; color:#fecaca; padding:10px 14px; border-radius:8px; margin-bottom:12px; font-size:0.9rem;"></div>

  <div class="kpis">
    <div class="kpi"><span>Account Equity</span><strong id="kpiEq">$0.00</strong></div>
    <div class="kpi"><span>Open Positions</span><strong id="kpiPos">0</strong></div>
    <div class="kpi"><span>Unrealized P&amp;L</span><strong id="kpiPnl">$0.00</strong></div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>1. Link Trading Platform</h2>
      <label>Platform / Broker</label>
      <select id="broker" onchange="suggestSymbols()">
        <option value="paper">Local Paper Simulator (Any OS)</option>
        <option value="mt5">XM MetaTrader 5 (Windows Demo)</option>
        <option value="alpaca">Alpaca US Stocks (Paper/Live)</option>
        <option value="ccxt">CCXT Crypto Futures (Sandbox)</option>
      </select>
      <label>Symbols (comma-separated)</label>
      <input id="symbols" value="EURUSD, XAUUSD" />
      <label>MT5 Login / Exchange ID (default: bybit)</label>
      <input id="loginOrEx" placeholder="MT5 Login ID or CCXT exchange_id" />
      <label>API Key / MT5 Password</label>
      <input id="secret1" type="password" placeholder="Password or API Key" />
      <label>API Secret / MT5 Server</label>
      <input id="secret2" placeholder="XMGlobal-MT5 5 or API Secret" />
      <div class="row">
        <button onclick="connectAccount()">Link &amp; Connect</button>
        <button class="ok" onclick="startBot()">Start Hybrid Bot</button>
        <button class="danger" onclick="stopBot()">Stop Bot</button>
      </div>
    </div>

    <div class="card">
      <h2>2. Backtest &amp; News Research</h2>
      <label>Symbol / Timeframe / Days</label>
      <div class="row" style="margin-top:0">
        <input id="btSym" value="XAUUSD" style="flex:1" />
        <select id="btTf" style="flex:1"><option value="1h">1h</option><option value="1d">1d</option><option value="15m">15m</option></select>
        <input id="btDays" value="59" style="flex:1" />
      </div>
      <div class="row">
        <button onclick="runBacktest()">Run Backtest</button>
        <button class="sec" onclick="fetchNews()">Fetch &amp; Score News</button>
      </div>
      <pre id="btOut">Ready.</pre>
    </div>
  </div>

  <div class="card" style="margin-bottom:14px">
    <h2>Open Positions</h2>
    <table>
      <thead><tr><th>Symbol</th><th>Side</th><th>Qty</th><th>Entry</th><th>Current</th><th>Unrealized P&amp;L</th></tr></thead>
      <tbody id="posBody"><tr><td colspan="6">No open positions</td></tr></tbody>
    </table>
  </div>

  <div class="card" style="margin-bottom:14px">
    <h2>Live Execution &amp; Qwen3:8B Research Log</h2>
    <pre id="logBox"></pre>
  </div>

  <div class="card" style="margin-bottom:14px">
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
      <h2 style="margin:0">Forward Paper-Trading Experiment (Strategy A vs B vs C)</h2>
      <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
        <select id="expSelect" style="width:auto; min-width:190px;" onchange="refreshExperiment()"></select>
        <button class="sec" onclick="refreshExperimentsList()">Refresh</button>
      </div>
    </div>
    <div id="expOverview" class="badge" style="display:block; margin-bottom:12px;">No experiment selected.</div>
    <div id="symStatusRow" class="row" style="margin-top:0; margin-bottom:12px;"></div>
    <div id="expGrid" class="grid"></div>
    <div style="margin-top:10px;">
      <div style="display:flex; gap:8px; align-items:center; margin-bottom:6px;">
        <span style="color:var(--muted); font-size:0.85rem;">Recent Decisions:</span>
        <select id="decStrat" style="width:auto;" onchange="refreshDecisions()">
          <option value="strategy_a_technical">Strategy A (Technical)</option>
          <option value="strategy_b_intel">Strategy B (Tech + Intel)</option>
          <option value="strategy_c_hybrid">Strategy C (Hybrid AI)</option>
        </select>
      </div>
      <pre id="decOut">No decisions loaded.</pre>
    </div>
  </div>
</div>

<script>
const HYBRID_TOKEN = "__HYBRID_TOKEN__";
async function api(path, body) {
  const res = await fetch(path, body ? {method:'POST', headers:{'Content-Type':'application/json','X-Hybrid-Token':HYBRID_TOKEN}, body:JSON.stringify(body)} : {});
  return res.json();
}
const DEFAULT_SYMBOLS = 'EURUSD, XAUUSD';
const CRYPTO_SYMBOLS = 'BTC/USDT:USDT';
function suggestSymbols() {
  const el = document.getElementById('symbols');
  const isCrypto = document.getElementById('broker').value === 'ccxt';
  if (isCrypto && el.value === DEFAULT_SYMBOLS) el.value = CRYPTO_SYMBOLS;
  else if (!isCrypto && el.value === CRYPTO_SYMBOLS) el.value = DEFAULT_SYMBOLS;
}
async function connectAccount() {
  const b = document.getElementById('broker').value;
  const v1 = document.getElementById('loginOrEx').value.trim();
  const res = await api('/api/connect', {
    broker_type: b,
    symbols: document.getElementById('symbols').value.split(','),
    login: b === 'mt5' && v1 ? parseInt(v1, 10) : null,
    exchange_id: b === 'ccxt' && v1 ? v1 : 'bybit',
    password: document.getElementById('secret1').value,
    api_key: document.getElementById('secret1').value,
    server: document.getElementById('secret2').value,
    api_secret: document.getElementById('secret2').value,
    require_demo: true,
    sandbox: true
  });
  if (res.error) alert(res.error);
  refreshState();
}
async function startBot() {
  const res = await api('/api/start', {timeframe: document.getElementById('btTf').value, poll_seconds: 60});
  if (res.error) alert(res.error);
  refreshState();
}
async function stopBot() { await api('/api/stop', {}); refreshState(); }
async function runBacktest() {
  document.getElementById('btOut').textContent = 'Running backtest...';
  const res = await api('/api/backtest', {
    symbol: document.getElementById('btSym').value,
    days: parseInt(document.getElementById('btDays').value || '59', 10),
    timeframe: document.getElementById('btTf').value
  });
  document.getElementById('btOut').textContent = res.report || res.error;
}
async function fetchNews() {
  document.getElementById('btOut').textContent = 'Fetching & scoring news...';
  const res = await api('/api/news', {symbol: document.getElementById('btSym').value});
  document.getElementById('btOut').textContent = res.report || res.error;
}
async function refreshState() {
  try {
    const [st, hl] = await Promise.all([api('/api/state'), api('/health')]);
    document.getElementById('errBanner').style.display = 'none';
    document.getElementById('statusBadge').textContent = st.status;
    document.getElementById('healthBadge').textContent = `Process: ${hl.status.toUpperCase()} | Data: ${hl.market_data_health}`;
    document.getElementById('kpiEq').textContent = '$' + Number(st.equity || 0).toFixed(2);
    document.getElementById('kpiPos').textContent = String((st.positions || []).length);
    document.getElementById('kpiPnl').textContent = '$' + Number(st.unrealized_pnl || 0).toFixed(2);
    document.getElementById('logBox').textContent = (st.logs || []).join('\\n');
    const tb = document.getElementById('posBody');
    if (!st.positions || !st.positions.length) {
      tb.innerHTML = '<tr><td colspan="6">No open positions</td></tr>';
    } else {
      tb.innerHTML = st.positions.map(p => `<tr><td>${p.symbol}</td><td>${p.side}</td><td>${p.quantity}</td><td>${p.entry}</td><td>${p.current}</td><td>$${p.pnl.toFixed(2)}</td></tr>`).join('');
    }
  } catch (e) {
    const eb = document.getElementById('errBanner');
    eb.style.display = 'block';
    eb.textContent = 'Backend unavailable: ' + e;
    document.getElementById('healthBadge').textContent = 'Process: UNREACHABLE';
  }
}
async function refreshExperimentsList() {
  try {
    const data = await api('/api/v1/experiments');
    const sel = document.getElementById('expSelect');
    const prev = sel.value;
    const exps = data.experiments || [];
    if (!exps.length) {
      sel.innerHTML = '<option value="">(no experiments found)</option>';
      document.getElementById('expOverview').textContent = 'No persisted forward experiments in data/experiments yet.';
      document.getElementById('expGrid').innerHTML = '';
      return;
    }
    sel.innerHTML = exps.map(e => `<option value="${e.experiment_id}">${e.experiment_id} (${e.runtime_status})</option>`).join('');
    if (prev && exps.some(e => e.experiment_id === prev)) sel.value = prev;
    await refreshExperiment();
  } catch (e) {
    document.getElementById('expOverview').textContent = 'Failed to load experiments: ' + e;
  }
}
async function refreshExperiment() {
  const expId = document.getElementById('expSelect').value;
  if (!expId) return;
  try {
    const [ov, stData] = await Promise.all([
      api(`/api/v1/experiments/${encodeURIComponent(expId)}`),
      api(`/api/v1/experiments/${encodeURIComponent(expId)}/strategies`)
    ]);
    if (ov.error) {
      document.getElementById('expOverview').textContent = ov.error;
      return;
    }
    const cfg = ov.config || {};
    document.getElementById('expOverview').textContent =
      `ID: ${ov.experiment_id} | Status: ${ov.runtime_status} | Mode: ${ov.data_mode} | Provider: ${ov.data_provider} | TF: ${cfg.timeframe || '-'} | Symbols: ${(cfg.symbols || []).join(', ')} | Last Obs: ${ov.last_observation_at || 'never'} | Saved: ${ov.saved_at || '-'}`;
    const symRow = document.getElementById('symStatusRow');
    const symMap = ov.symbol_status || {};
    symRow.innerHTML = Object.entries(symMap).map(([sym, info]) => {
      const st = info.status || 'UNKNOWN';
      const color = st === 'HEALTHY' || st === 'NO_NEW_BAR' ? '#22c55e' : (st === 'DELAYED' ? '#f59e0b' : '#ef4444');
      return `<span class="badge" style="border:1px solid ${color}">${sym}: ${st} (lag=${info.lag_seconds ?? '-'}s, ${info.source_type || 'N/A'})</span>`;
    }).join('');
    const strats = stData.strategies || {};
    document.getElementById('expGrid').innerHTML = Object.values(strats).map(s => {
      const latest = s.latest_decision ? `${s.latest_decision.decision} (${s.latest_decision.symbol || ''})` : 'None';
      return `<div class="card" style="background:#0f172a; border:1px solid #334155;">
        <h2 style="font-size:0.98rem;">${s.strategy_name}</h2>
        <div style="font-size:0.8rem; color:var(--muted); margin-bottom:8px;">${s.description}</div>
        <div style="font-size:0.85rem; line-height:1.55;">
          <div>Equity: <strong>$${Number(s.current_equity).toFixed(2)}</strong> (${Number(s.net_return_pct).toFixed(2)}%)</div>
          <div>Cash: $${Number(s.cash_balance).toFixed(2)} | Avail: $${Number(s.available_cash).toFixed(2)} | Reserved: $${Number(s.reserved_cash).toFixed(2)}</div>
          <div>Realized: $${Number(s.realized_pnl).toFixed(2)} | Unrealized: $${Number(s.unrealized_pnl).toFixed(2)} | MaxDD: ${Number(s.max_drawdown_pct).toFixed(2)}%</div>
          <div>Fills: ${s.total_fills} | Closed Trades: ${s.closed_trades_count} | Pending Orders: ${(s.pending_orders || []).length} | Open Pos: ${(s.open_positions || []).length}</div>
          <div>Latest: ${latest} | Stale Skips: ${s.stale_skips} | Risk Rejects: ${(s.risk_status || {}).risk_rejected_count || 0}</div>
        </div>
      </div>`;
    }).join('');
    await refreshDecisions();
  } catch (e) {
    document.getElementById('expOverview').textContent = 'Error loading experiment: ' + e;
  }
}
async function refreshDecisions() {
  const expId = document.getElementById('expSelect').value;
  const sid = document.getElementById('decStrat').value;
  if (!expId || !sid) return;
  try {
    const res = await api(`/api/v1/experiments/${encodeURIComponent(expId)}/strategies/${encodeURIComponent(sid)}/decisions?limit=10`);
    if (res.error) { document.getElementById('decOut').textContent = res.error; return; }
    const rows = (res.decisions || []).map(d => `[${d.ts || ''}] ${d.symbol || ''} -> ${d.decision || ''} (eq=$${Number(d.equity || 0).toFixed(2)}${d.reason ? ', ' + d.reason : ''})`);
    document.getElementById('decOut').textContent = rows.length ? rows.join('\\n') : 'No decisions recorded yet.';
  } catch (e) {
    document.getElementById('decOut').textContent = 'Error loading decisions: ' + e;
  }
}
setInterval(() => { if (!document.hidden) { refreshState(); refreshExperiment(); } }, 5000);
refreshState();
refreshExperimentsList();
</script>
</body>
</html>
"""


class WebBotRuntime:
    """Thread-safe runtime state backing the cross-platform HTTP API and Web UI."""

    def __init__(
        self,
        api_token: str | None = None,
        experiments_dir: Path | str = Path("data/experiments"),
    ) -> None:
        self.controller = BotController()
        self.ollama_mgr = OllamaLifecycleManager()
        self.api_token = api_token or os.getenv("HYBRID_WEB_TOKEN") or secrets.token_urlsafe(24)
        self.experiments_dir = Path(experiments_dir)
        self.logs: list[str] = []
        self.bot_status = "Account: Disconnected | Bot: Idle"
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def log(self, msg: str) -> None:
        ts = datetime.now(UTC).strftime("%H:%M:%S UTC")
        with self._lock:
            self.logs.append(f"[{ts}] {msg}")
            if len(self.logs) > 200:
                self.logs = self.logs[-200:]

    def state_dict(self) -> dict[str, Any]:
        eq: float = 0.0
        positions: list[Position] = []
        try:
            eq, positions = self.controller.get_snapshot()
        except Exception as exc:  # noqa: BLE001
            self.log(f"Snapshot error: {exc}")
        return {
            "status": self.bot_status,
            "equity": eq,
            "unrealized_pnl": sum(p.unrealized_pnl for p in positions),
            "positions": [
                {
                    "symbol": p.symbol,
                    "side": p.side.value,
                    "quantity": p.quantity,
                    "entry": p.average_entry_price,
                    "current": p.current_price,
                    "pnl": p.unrealized_pnl,
                }
                for p in positions
            ],
            "logs": list(self.logs),
        }

    def connect(self, payload: dict[str, Any]) -> dict[str, Any]:
        params = AccountLinkParams(
            broker_type=str(payload.get("broker_type", "paper")),
            login=payload.get("login"),
            password=str(payload.get("password") or ""),
            server=str(payload.get("server") or ""),
            api_key=str(payload.get("api_key") or ""),
            api_secret=str(payload.get("api_secret") or ""),
            exchange_id=str(payload.get("exchange_id") or "bybit"),
            require_demo=bool(payload.get("require_demo", True)),
            sandbox=bool(payload.get("sandbox", True)),
        )
        symbols = [str(s).strip().upper() for s in (payload.get("symbols") or []) if str(s).strip()]
        equity = self.controller.link_account(params, symbols)
        self.bot_status = f"Account: Connected ({params.broker_type.upper()}) | Bot: Ready"
        self.log(f"Connected to {params.broker_type.upper()} (${equity:,.2f})")
        return {"ok": True, "equity": equity}

    def start_bot(self, timeframe_str: str = "1h", poll_seconds: float = 60.0) -> dict[str, Any]:
        if self.controller.broker is None:
            return {"error": "Connect an account first."}
        if self._thread is not None and self._thread.is_alive():
            return {"ok": True}

        self._stop_event.clear()
        self.bot_status = (
            f"Account: Connected ({self.controller.broker_type.upper()}) | Bot: INITIALIZING"
        )
        symbols = list(self.controller.specs.keys())

        def loop() -> None:
            active_llm = self.ollama_mgr.initialize()
            if active_llm:
                self.controller.sentiment_scorer.model = active_llm
                self.log(f"Qwen Market Researcher active ({active_llm}).")

            mgr = SymbolModelManager()
            ml_model: LightGBMSignalModel | None = None
            tf_enum = Timeframe.from_string(timeframe_str)
            if symbols:
                try:
                    ml_model, rep = mgr.get_or_train(symbols[0], timeframe=tf_enum)
                    if rep is not None:
                        self.log(
                            f"Trained {symbols[0]} ({tf_enum.value}) model ({rep.device_used}): val={rep.val_accuracy:.1%}"
                        )
                except Exception as exc:  # noqa: BLE001
                    self.log(f"Auto-train skipped: {exc}")

            settings = AppSettings()
            assert self.controller.broker is not None
            risk = RiskEngine(
                settings=settings,
                converter=currency_converter_for(self.controller.broker, settings.account_currency),
            )
            strat = HybridAIStrategy(base_strategy=TrendMomentumStrategy(), ml_model=ml_model)
            agent = LiveTradingAgent(
                broker=self.controller.broker,
                strategy=strat,
                risk_engine=risk,
                specs=self.controller.specs,
                news_provider=self.controller.news_provider,
                sentiment_scorer=self.controller.sentiment_scorer,
                experience_store=ExperienceStore(),
                timeframe=Timeframe.from_string(timeframe_str),
            )
            self.bot_status = (
                f"Account: Connected ({self.controller.broker_type.upper()}) | Bot: RUNNING"
            )
            self.log(f"Hybrid Bot RUNNING on {symbols}")
            while not self._stop_event.is_set():
                try:
                    orders = agent.run_once(symbols)
                    self.log(f"Scanned {symbols}: {len(orders)} order(s) submitted.")
                except Exception as exc:  # noqa: BLE001
                    self.log(f"Cycle error: {exc}")
                self._stop_event.wait(max(5.0, poll_seconds))

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return {"ok": True}

    def stop_bot(self) -> dict[str, Any]:
        self._stop_event.set()
        if self.controller.broker is not None:
            self.bot_status = (
                f"Account: Connected ({self.controller.broker_type.upper()}) | Bot: Stopped"
            )
        self.log("Bot stopped.")
        return {"ok": True}


def make_handler(runtime: WebBotRuntime) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, data: dict[str, Any]) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/health":
                exps = list_experiments(runtime.experiments_dir)
                md_health = "EXPERIMENTS_PRESENT" if exps else "NO_EXPERIMENTS"
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "timestamp": datetime.now(UTC).isoformat(),
                        "paper_only": True,
                        "enable_live_trading": False,
                        "market_data_health": md_health,
                        "experiment_count": len(exps),
                    },
                )
                return
            if path == "/api/state":
                self._send_json(200, runtime.state_dict())
                return
            if path == "/api/v1/experiments":
                self._send_json(
                    200,
                    {"experiments": list_experiments(runtime.experiments_dir)},
                )
                return
            if path.startswith("/api/v1/experiments/"):
                parts = [unquote(p) for p in path[len("/api/v1/experiments/") :].split("/") if p]
                if len(parts) == 1:
                    ov = get_experiment_overview(runtime.experiments_dir, parts[0])
                    if ov is None:
                        self._send_json(404, {"error": f"Experiment '{parts[0]}' not found"})
                        return
                    self._send_json(200, ov)
                    return
                if len(parts) == 2 and parts[1] == "strategies":
                    st = get_experiment_strategies(runtime.experiments_dir, parts[0])
                    if st is None:
                        self._send_json(404, {"error": f"Experiment '{parts[0]}' not found"})
                        return
                    self._send_json(200, st)
                    return
                if len(parts) == 4 and parts[1] == "strategies" and parts[3] == "decisions":
                    qs = parse_qs(parsed.query)
                    limit = int((qs.get("limit") or ["50"])[0])
                    offset = int((qs.get("offset") or ["0"])[0])
                    status_code, res = get_strategy_decisions(
                        runtime.experiments_dir,
                        parts[0],
                        parts[2],
                        limit=limit,
                        offset=offset,
                    )
                    if status_code == "missing_experiment":
                        self._send_json(404, {"error": f"Experiment '{parts[0]}' not found"})
                        return
                    if status_code == "invalid_strategy":
                        self._send_json(404, {"error": f"Invalid strategy '{parts[2]}'"})
                        return
                    assert res is not None
                    self._send_json(200, res)
                    return
                self._send_json(404, {"error": "Not found"})
                return
            html = _DASHBOARD_HTML.replace("__HYBRID_TOKEN__", runtime.api_token).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)

        def do_POST(self) -> None:
            provided = self.headers.get("X-Hybrid-Token", "")
            if not provided or not hmac.compare_digest(provided, runtime.api_token):
                self._send_json(401, {"error": "Unauthorized: missing or invalid X-Hybrid-Token"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            payload: dict[str, Any] = json.loads(raw)
            try:
                if self.path == "/api/connect":
                    self._send_json(200, runtime.connect(payload))
                elif self.path == "/api/start":
                    self._send_json(
                        200,
                        runtime.start_bot(
                            timeframe_str=str(payload.get("timeframe", "1h")),
                            poll_seconds=float(payload.get("poll_seconds", 60.0)),
                        ),
                    )
                elif self.path == "/api/stop":
                    self._send_json(200, runtime.stop_bot())
                elif self.path == "/api/backtest":
                    m = runtime.controller.run_backtest(
                        str(payload.get("symbol", "XAUUSD")),
                        int(payload.get("days", 59)),
                        str(payload.get("timeframe", "1h")),
                        10_000.0,
                        True,
                    )
                    rep = (
                        f"{m.symbol}: Bars={m.total_bars} Trades={m.closed_trades} "
                        f"Win={m.win_rate:.1%} Net=${m.net_profit:+,.2f} ({m.return_pct:+.2f}%) "
                        f"DD={m.max_drawdown_pct:.2f}% Sharpe={m.sharpe_ratio:.2f}"
                    )
                    self._send_json(200, {"report": rep})
                elif self.path == "/api/news":
                    res, arts = runtime.controller.fetch_and_score_news(
                        str(payload.get("symbol", "XAUUSD"))
                    )
                    lines = [
                        f"Sentiment={res.score:+.2f} (conf={res.confidence:.2f}, n={res.article_count})"
                    ]
                    lines.extend(f"- {a.title}" for a in arts[:8])
                    self._send_json(200, {"report": "\n".join(lines)})
                else:
                    self._send_json(404, {"error": "Not found"})
            except Exception as exc:  # noqa: BLE001
                self._send_json(400, {"error": str(exc)})

    return Handler


def serve_web(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True) -> int:
    """Start the cross-platform web dashboard server."""
    runtime = WebBotRuntime()
    server = ThreadingHTTPServer((host, port), make_handler(runtime))
    url = f"http://{host}:{port}"
    print(f"Hybrid AI Trading Web Dashboard running at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        runtime.stop_bot()
        runtime.controller.disconnect()
        runtime.ollama_mgr.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve_web())
