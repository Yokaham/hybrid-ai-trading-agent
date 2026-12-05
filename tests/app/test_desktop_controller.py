"""Unit tests for Desktop BotController (account linking, backtesting, news)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from hybrid_agent.app.desktop import AccountLinkParams, BotController


def test_bot_controller_links_mt5_demo_and_paper_accounts() -> None:
    ctrl = BotController()

    # 1. Link local PaperBroker
    eq_paper = ctrl.link_account(
        AccountLinkParams(broker_type="paper", initial_paper_cash=15_000.0),
        symbols=["EURUSD", "XAUUSD"],
    )
    assert eq_paper == 15_000.0
    assert "EURUSD" in ctrl.specs
    assert "XAUUSD" in ctrl.specs

    # 2. Link mocked XM MT5 Demo account
    mock_mt5 = MagicMock()
    mock_mt5.ACCOUNT_TRADE_MODE_DEMO = 0
    mock_mt5.initialize.return_value = True
    mock_mt5.account_info.return_value = SimpleNamespace(login=1001, trade_mode=0, equity=25_000.0)
    mock_mt5.symbol_info.return_value = SimpleNamespace(
        trade_tick_size=0.01,
        trade_contract_size=100.0,
        volume_min=0.01,
        volume_step=0.01,
        digits=2,
        currency_profit="USD",
        currency_base="XAU",
    )

    eq_mt5 = ctrl.link_account(
        AccountLinkParams(
            broker_type="mt5", login=1001, server="XMGlobal-MT5 5", require_demo=True
        ),
        symbols=["XAUUSD"],
        mt5_client=mock_mt5,
    )
    assert eq_mt5 == 25_000.0
    assert ctrl.specs["XAUUSD"].contract_size == 100.0
    ctrl.disconnect()
