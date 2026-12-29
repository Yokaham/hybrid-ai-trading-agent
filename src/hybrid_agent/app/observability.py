"""Read-only experiment observability readers for the web API and dashboard."""

import json
import math
from pathlib import Path
from typing import Any

from hybrid_agent.core.constants import OrderSide

_STRATEGY_DESCRIPTIONS: dict[str, str] = {
    "strategy_a_technical": "Strategy A — Pure Technical Analysis (no news/intel, no ML)",
    "strategy_b_intel": "Strategy B — Technical Analysis + Market Intelligence (no ML)",
    "strategy_c_hybrid": "Strategy C — Hybrid AI (Technical + Market Intelligence + Per-Symbol ML)",
}
_VALID_STRATEGY_IDS = tuple(_STRATEGY_DESCRIPTIONS.keys())


def _safe_read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def read_decisions_jsonl(
    path: Path, *, limit: int = 50, offset: int = 0
) -> tuple[list[dict[str, Any]], int, bool]:
    """Read bounded decision log entries, safely ignoring an incomplete final JSONL line."""
    if not path.exists():
        return [], 0, False
    bounded_limit = max(1, min(int(limit), 200))
    bounded_offset = max(0, int(offset))

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    parsed: list[dict[str, Any]] = []
    truncated_tail = False
    last_idx = len(lines) - 1
    for idx, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                parsed.append(obj)
        except json.JSONDecodeError:
            if idx == last_idx:
                truncated_tail = True
            continue

    total = len(parsed)
    newest_first = list(reversed(parsed))
    page = newest_first[bounded_offset : bounded_offset + bounded_limit]
    return page, total, truncated_tail


def list_experiments(experiments_dir: Path) -> list[dict[str, Any]]:
    """List available experiment directories with summary metadata."""
    if not experiments_dir.exists():
        return []
    out: list[dict[str, Any]] = []
    for child in sorted(experiments_dir.iterdir()):
        if not child.is_dir():
            continue
        state = _safe_read_json(child / "state.json")
        report = _safe_read_json(child / "report.json")
        if state is None and report is None:
            continue
        cfg = (state or {}).get("config") or {}
        out.append(
            {
                "experiment_id": child.name,
                "runtime_status": (state or report or {}).get("runtime_status", "UNKNOWN"),
                "timeframe": cfg.get("timeframe") or (report or {}).get("timeframe"),
                "symbols": cfg.get("symbols") or (report or {}).get("symbols") or [],
                "data_provider": (report or {}).get(
                    "data_provider", "YahooFinanceHistoricalProvider"
                ),
                "data_mode": (report or {}).get("data_mode", "HISTORICAL_POLLING_PAPER"),
                "last_observation_at": (state or report or {}).get("last_observation_at"),
                "saved_at": (state or {}).get("saved_at"),
                "has_state": state is not None,
                "has_report": report is not None,
            }
        )
    return out


def get_experiment_overview(experiments_dir: Path, experiment_id: str) -> dict[str, Any] | None:
    """Return read-only overview for a single experiment, or None if not found."""
    exp_dir = experiments_dir / experiment_id
    if not exp_dir.is_dir():
        return None
    state = _safe_read_json(exp_dir / "state.json")
    report = _safe_read_json(exp_dir / "report.json")
    if state is None and report is None:
        return None

    cfg = (state or {}).get("config") or {}
    return {
        "experiment_id": experiment_id,
        "paper_only": True,
        "enable_live_trading": False,
        "runtime_status": (state or report or {}).get("runtime_status", "UNKNOWN"),
        "shutdown_reason": (state or {}).get("shutdown_reason"),
        "shutdown_at": (state or {}).get("shutdown_at"),
        "software_version": (state or report or {}).get("software_version"),
        "schema_version": (state or {}).get("schema_version"),
        "saved_at": (state or {}).get("saved_at"),
        "generated_at": (report or {}).get("generated_at"),
        "data_provider": (report or {}).get("data_provider", "YahooFinanceHistoricalProvider"),
        "data_mode": (report or {}).get("data_mode", "HISTORICAL_POLLING_PAPER"),
        "last_observation_at": (state or report or {}).get("last_observation_at"),
        "symbol_status": (state or report or {}).get("symbol_status") or {},
        "config": cfg,
        "model_registry": (state or report or {}).get("model_registry") or {},
        "strategies": (report or {}).get("strategies") or {},
    }


def _or_none(value: float) -> float | None:
    """NaN is not valid JSON; an amount without a known exchange rate is reported as null."""
    return None if math.isnan(value) else value


def _rate_to_account(broker_state: dict[str, Any], currency: str, account_currency: str) -> float:
    """Look up the exchange rate PaperBroker saved with its state."""
    if currency == account_currency:
        return 1.0
    for r in broker_state.get("fx_rates") or []:
        if (r["base"], r["quote"]) == (currency, account_currency):
            return float(r["rate"])
        if (r["base"], r["quote"]) == (account_currency, currency):
            return 1.0 / float(r["rate"])
    return math.nan


def _position_details(p: dict[str, Any], fx_rate: float) -> dict[str, Any]:
    """Convert a saved position (decimal strings) to numbers with P&L in the account currency."""
    quantity = float(p["quantity"])
    entry = float(p["average_entry_price"])
    current = float(p["current_price"])
    direction = 1.0 if p.get("side") == OrderSide.BUY.value else -1.0
    return {
        "symbol": p.get("symbol"),
        "side": p.get("side"),
        "quantity": quantity,
        "average_entry_price": entry,
        "current_price": current,
        "unrealized_pnl": _or_none(
            (current - entry) * quantity * float(p.get("contract_size", 1.0)) * direction * fx_rate
        ),
        "realized_pnl": _or_none(float(p.get("realized_pnl", 0.0)) * fx_rate),
    }


def _extract_slot_details(
    exp_dir: Path,
    sid: str,
    sdata: dict[str, Any],
    report_strat: dict[str, Any],
    model_registry: dict[str, Any],
    account_currency: str = "USD",
) -> dict[str, Any]:
    # Keys below mirror PaperBroker.snapshot_paper_state()
    broker_state = sdata.get("broker_state") or {}
    cash_balances = broker_state.get("cashbook_balances") or {}

    def rate(currency: str | None) -> float:
        return _rate_to_account(broker_state, currency or account_currency, account_currency)

    cash_bal = float(report_strat.get("cash_balance", cash_balances.get(account_currency, 0.0)))

    reservations = broker_state.get("risk_reservations") or []
    reserved_cash = sum(
        float(r.get("reserved_principal", 0.0))
        + (_or_none(float(r.get("reserved_fee", 0.0)) * rate(r.get("fee_currency"))) or 0.0)
        for r in reservations
    )
    reserved_risk = sum(float(r.get("monetary_risk", 0.0)) for r in reservations)
    avail_cash = max(0.0, cash_bal - reserved_cash)

    pending_orders = [
        {
            "id": o.get("id"),
            "symbol": o.get("symbol"),
            "side": o.get("side"),
            "order_type": o.get("order_type"),
            "quantity": o.get("quantity"),
            "limit_price": o.get("limit_price"),
            "stop_loss_price": o.get("stop_loss_price"),
            "take_profit_price": o.get("take_profit_price"),
            "status": o.get("status"),
        }
        for o in broker_state.get("active_orders") or []
    ]
    open_positions = [
        _position_details(p, rate(p.get("profit_currency")))
        for p in (broker_state.get("positions") or {}).values()
        if float(p.get("quantity", 0.0)) > 0.0
    ]

    closed_trades = list(broker_state.get("closed_trades") or [])[-50:]
    recent_decisions, _, _ = read_decisions_jsonl(
        exp_dir / sid / "decisions.jsonl", limit=5, offset=0
    )
    latest_decision = recent_decisions[0] if recent_decisions else None
    latest_rejection = next(
        (d for d in recent_decisions if str(d.get("decision", "")).endswith("REJECTED")),
        None,
    )

    decision_counts = sdata.get("decision_counts") or report_strat.get("decision_counts") or {}
    return {
        "strategy_id": sid,
        "strategy_name": report_strat.get("strategy_name", sid),
        "description": _STRATEGY_DESCRIPTIONS.get(sid, sid),
        "model_availability": model_registry
        if sid == "strategy_c_hybrid"
        else {"mode": "NOT_USED"},
        "intelligence_enabled": sid != "strategy_a_technical",
        "decision_counts": decision_counts,
        "latest_decision": latest_decision,
        "pending_orders": pending_orders,
        "open_positions": open_positions,
        "completed_trades": closed_trades,
        "closed_trades_count": int(
            report_strat.get("closed_trades", len(broker_state.get("closed_trades") or []))
        ),
        "total_fills": int(sdata.get("total_fills", report_strat.get("total_fills", 0))),
        "cash_balance": cash_bal,
        "available_cash": avail_cash,
        "reserved_cash": reserved_cash,
        "reserved_risk": reserved_risk,
        "realized_pnl": float(report_strat.get("realized_pnl", 0.0)),
        "unrealized_pnl": float(report_strat.get("unrealized_pnl", 0.0)),
        "current_equity": float(report_strat.get("current_equity", cash_bal)),
        "net_return_pct": float(report_strat.get("net_return_pct", 0.0)),
        "max_drawdown_pct": float(
            sdata.get("max_drawdown_pct", report_strat.get("max_drawdown_pct", 0.0))
        ),
        "win_rate": float(report_strat.get("win_rate", 0.0)),
        "profit_factor": float(report_strat.get("profit_factor", 0.0)),
        "delayed_observations": int(sdata.get("delayed_observations", 0)),
        "stale_skips": int(sdata.get("stale_skips", 0)),
        "risk_status": {
            "risk_rejected_count": int(decision_counts.get("RISK_REJECTED", 0)),
            "reservation_rejected_count": int(decision_counts.get("RESERVATION_REJECTED", 0)),
            "latest_rejection_reason": latest_rejection.get("reason") if latest_rejection else None,
        },
    }


def get_experiment_strategies(experiments_dir: Path, experiment_id: str) -> dict[str, Any] | None:
    """Return detailed read-only strategy telemetry for all 3 slots."""
    exp_dir = experiments_dir / experiment_id
    if not exp_dir.is_dir():
        return None
    state = _safe_read_json(exp_dir / "state.json")
    report = _safe_read_json(exp_dir / "report.json")
    if state is None and report is None:
        return None

    saved_slots = (state or {}).get("slots") or {}
    report_strats = (report or {}).get("strategies") or {}
    model_registry = (state or report or {}).get("model_registry") or {}

    config = (state or {}).get("config") or {}
    account_currency = str(config.get("account_currency") or "USD").upper()

    strategies: dict[str, Any] = {}
    for sid in _VALID_STRATEGY_IDS:
        strategies[sid] = _extract_slot_details(
            exp_dir,
            sid,
            saved_slots.get(sid) or {},
            report_strats.get(sid) or {},
            model_registry,
            account_currency,
        )
    return {"experiment_id": experiment_id, "strategies": strategies}


def get_strategy_decisions(
    experiments_dir: Path,
    experiment_id: str,
    strategy_id: str,
    *,
    limit: int = 50,
    offset: int = 0,
) -> tuple[str, dict[str, Any] | None]:
    """Return ('ok', payload), ('missing_experiment', None), or ('invalid_strategy', None)."""
    exp_dir = experiments_dir / experiment_id
    if not exp_dir.is_dir():
        return "missing_experiment", None
    if strategy_id not in _VALID_STRATEGY_IDS:
        return "invalid_strategy", None
    decisions, total, truncated_tail = read_decisions_jsonl(
        exp_dir / strategy_id / "decisions.jsonl",
        limit=limit,
        offset=offset,
    )
    return "ok", {
        "experiment_id": experiment_id,
        "strategy_id": strategy_id,
        "total": total,
        "limit": max(1, min(int(limit), 200)),
        "offset": max(0, int(offset)),
        "truncated_tail_ignored": truncated_tail,
        "decisions": decisions,
    }
