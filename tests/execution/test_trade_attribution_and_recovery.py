"""Tests for PaperBroker 7-case trade-level attribution and full crash recovery."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from hybrid_agent.core.constants import OrderSide, OrderStatus, OrderType
from hybrid_agent.core.models import (
    Bar,
    DataProvenance,
    DataSourceType,
    InstrumentSpecification,
    Order,
    Timeframe,
    VolumeType,
)
from hybrid_agent.execution.backtest.portfolio import AccountingClassification
from hybrid_agent.execution.backtest.portfolio.currency import FXRateObservation
from hybrid_agent.execution.brokers.paper import PaperBroker


def _bar(symbol: str, idx: int, px: float, t0: datetime) -> Bar:
    s = t0 + timedelta(hours=idx)
    e = s + timedelta(hours=1)
    return Bar(
        symbol=symbol,
        start_time=s,
        end_time=e,
        open=px,
        high=px + 1.0,
        low=px - 1.0,
        close=px,
        volume=10_000.0,
        volume_type=VolumeType.REAL_TRADED,
        timeframe=Timeframe.H1,
        provenance=DataProvenance(
            source_name="trade_test",
            source_type=DataSourceType.HISTORICAL,
            retrieved_at=t0,
            is_synthetic=False,
        ),
    )


def _submit(
    broker: PaperBroker,
    oid: str,
    sym: str,
    side: OrderSide,
    qty: float,
    ts: datetime,
    sl: float | None = None,
    tp: float | None = None,
) -> None:
    o = Order(
        id=oid,
        symbol=sym,
        side=side,
        order_type=OrderType.MARKET,
        quantity=qty,
        stop_loss_price=sl,
        take_profit_price=tp,
        status=OrderStatus.APPROVED,
        created_at=ts,
        updated_at=ts,
    )
    broker.submit_order(o)


def test_seven_case_trade_lifecycle_with_commission_and_fx() -> None:
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    spec = InstrumentSpecification(
        symbol="DAXEUR",
        tick_size=0.01,
        contract_size=1.0,
        min_volume=1.0,
        volume_step=1.0,
        price_precision=2,
        profit_currency="EUR",
        quote_currency="EUR",
        base_currency="DAX",
    )
    broker = PaperBroker(
        initial_cash=100_000.0,
        account_currency="USD",
        accounting_classification=AccountingClassification.LINEAR_CFD,
        specs={"DAXEUR": spec},
        commission_rate=0.001,
        spread_bps=0.0,
    )
    # Seed EUR -> USD FX rate = 1.10 across simulation window
    for h in range(-1, 12):
        broker.converter.add_rate(
            FXRateObservation(
                base_currency="EUR",
                quote_currency="USD",
                rate=Decimal("1.10"),
                timestamp=t0 + timedelta(hours=h),
            )
        )

    # Seed reference market price at t0 - 1h
    broker.process_bar(_bar("DAXEUR", -1, 100.0, t0))

    # 1. Open LONG 10 @ 100
    _submit(broker, "o1", "DAXEUR", OrderSide.BUY, 10.0, t0)
    broker.process_bar(_bar("DAXEUR", 0, 100.0, t0))
    assert len(broker.get_closed_trades()) == 0

    # 2. Add +10 @ 110 -> avg entry = 105, qty = 20
    _submit(broker, "o2", "DAXEUR", OrderSide.BUY, 10.0, t0 + timedelta(hours=1))
    broker.process_bar(_bar("DAXEUR", 1, 110.0, t0))
    assert len(broker.get_closed_trades()) == 0

    # 3. Partial close SELL 5 @ 120 -> still open 15, 0 completed trades yet
    _submit(broker, "o3", "DAXEUR", OrderSide.SELL, 5.0, t0 + timedelta(hours=2))
    broker.process_bar(_bar("DAXEUR", 2, 120.0, t0))
    assert len(broker.get_closed_trades()) == 0

    # 4. Close remaining 15 LONG @ 130 -> 1st completed trade
    _submit(broker, "o4a", "DAXEUR", OrderSide.SELL, 15.0, t0 + timedelta(hours=3))
    broker.process_bar(_bar("DAXEUR", 3, 130.0, t0))
    trades = broker.get_closed_trades()
    assert len(trades) == 1
    t1 = trades[0]
    assert t1["side"] == "BUY"
    assert t1["quantity"] == pytest.approx(20.0)
    assert t1["entry_price"] == pytest.approx(105.01, abs=0.02)
    assert t1["exit_price"] == pytest.approx(129.99, abs=0.02)
    assert t1["gross_pnl"] > 0.0
    assert t1["commission"] > 0.0
    assert t1["pnl"] == pytest.approx(t1["gross_pnl"] - t1["commission"])

    # 5. Open SHORT 10 @ 130, then close 10 SHORT @ 140 (losing trade) -> 2nd completed trade
    _submit(
        broker, "o4b", "DAXEUR", OrderSide.SELL, 10.0, t0 + timedelta(hours=4), sl=150.0, tp=50.0
    )
    broker.process_bar(_bar("DAXEUR", 4, 130.0, t0))
    _submit(broker, "o5", "DAXEUR", OrderSide.BUY, 10.0, t0 + timedelta(hours=5))
    broker.process_bar(_bar("DAXEUR", 5, 140.0, t0))
    trades = broker.get_closed_trades()
    assert len(trades) == 2
    assert trades[1]["side"] == "SELL"
    assert trades[1]["pnl"] < 0.0

    # 6. Snapshot & restore preserves brackets, seq_counter, fill_engine counts, and closed trades
    snap = broker.snapshot_paper_state()
    broker2 = PaperBroker(
        initial_cash=100_000.0,
        account_currency="USD",
        accounting_classification=AccountingClassification.LINEAR_CFD,
        specs={"DAXEUR": spec},
        commission_rate=0.001,
        spread_bps=0.0,
    )
    broker2.restore_paper_state(snap)
    assert len(broker2.get_closed_trades()) == 2
    assert broker2.order_manager._seq_counter == broker.order_manager._seq_counter
    assert broker2.fill_engine._event_fill_counts == broker.fill_engine._event_fill_counts
    # Re-processing bar 5 must be a complete no-op
    assert broker2.process_bar(_bar("DAXEUR", 5, 140.0, t0)) == 0


def test_forward_experiment_runner_crash_recovery_complete(tmp_path: Path) -> None:
    from hybrid_agent.config.settings import AppSettings
    from hybrid_agent.execution.experiment import ExperimentConfig, ForwardExperimentRunner

    now_utc = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    bars = [
        _bar("AAPL", idx, 100.0 + idx * 0.5, now_utc - timedelta(hours=65)) for idx in range(65)
    ]

    class _StubData:
        def __init__(self, seq: list[Bar]) -> None:
            self._seq = seq

        def get_historical_bars(
            self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime
        ) -> list[Bar]:
            return [b for b in self._seq if b.end_time <= end]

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
    cfg = ExperimentConfig(
        experiment_id="exp-recovery-test",
        symbols=("AAPL",),
        timeframe=Timeframe.H1,
        initial_cash=10_000.0,
        output_dir=tmp_path,
    )
    settings = AppSettings(enable_live_trading=False)
    r1 = ForwardExperimentRunner(
        cfg,
        specs={"AAPL": spec},
        data_provider=_StubData(bars),  # type: ignore[arg-type]
        settings=settings,
    )
    snaps1 = r1.run_once()
    saved_last_bar = dict(r1.slots["strategy_a_technical"].last_bar_end)
    assert saved_last_bar["AAPL"] == bars[-1].end_time
    r1.slots["strategy_a_technical"].strategy._order_counter = 42
    r1.close()

    # Resume with same data: already-evaluated bar must NOT be reprocessed
    r2 = ForwardExperimentRunner(
        cfg,
        specs={"AAPL": spec},
        data_provider=_StubData(bars),  # type: ignore[arg-type]
        settings=settings,
    )
    assert r2.slots["strategy_a_technical"].last_bar_end == saved_last_bar
    assert r2.slots["strategy_a_technical"].strategy._order_counter == 42
    snaps2 = r2.run_once()
    assert snaps2["strategy_a_technical"].total_fills == snaps1["strategy_a_technical"].total_fills
    assert (
        snaps2["strategy_a_technical"].decision_counts
        == snaps1["strategy_a_technical"].decision_counts
    )
    r2.close()
    r2.close()

    # Mismatched timeframe on existing state file must fail-closed
    bad_cfg = ExperimentConfig(
        experiment_id="exp-recovery-test",
        symbols=("AAPL",),
        timeframe=Timeframe.M15,
        initial_cash=10_000.0,
        output_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="Timeframe mismatch"):
        ForwardExperimentRunner(
            bad_cfg,
            specs={"AAPL": spec},
            data_provider=_StubData(bars[:35]),  # type: ignore[arg-type]
            settings=settings,
        )
