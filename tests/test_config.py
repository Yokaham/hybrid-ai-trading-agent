"""Unit tests for configuration and safety invariants."""

import unittest
from pathlib import Path

from pydantic import ValidationError

from hybrid_agent.config.settings import AppSettings, ExecutionMode


class TestConfig(unittest.TestCase):
    def test_default_settings(self) -> None:
        """Verifies default settings initialize in safe RESEARCH mode."""
        settings = AppSettings()
        self.assertEqual(settings.app_env, ExecutionMode.RESEARCH)
        self.assertFalse(settings.enable_live_trading)
        self.assertEqual(settings.max_daily_loss_pct, 0.02)
        self.assertEqual(settings.max_drawdown_limit_pct, 0.05)
        self.assertEqual(settings.max_risk_per_trade_pct, 0.01)
        self.assertEqual(settings.max_position_size_pct, 0.10)
        self.assertEqual(settings.account_currency, "USD")

    def test_live_trading_prohibition_rejected(self) -> None:
        """Asserts that attempting to enable live trading raises a ValidationError."""
        with self.assertRaises(ValidationError):
            AppSettings(enable_live_trading=True)

    def test_live_env_mode_rejected(self) -> None:
        """Asserts that setting app_env to LIVE raises a ValidationError."""
        with self.assertRaises(ValidationError):
            AppSettings(app_env=ExecutionMode.LIVE)

    def test_env_example_matches_default_risk_limits(self) -> None:
        """Copying .env.example to .env must not change the documented risk limits."""
        example = Path(__file__).resolve().parents[1] / ".env.example"
        text = example.read_text(encoding="utf-8")
        settings = AppSettings(_env_file=example)  # type: ignore[call-arg]
        for name in (
            "max_daily_loss_pct",
            "max_drawdown_limit_pct",
            "max_risk_per_trade_pct",
            "max_position_size_pct",
        ):
            with self.subTest(name=name):
                self.assertIn(f"{name.upper()}=", text)
                self.assertEqual(getattr(settings, name), AppSettings.model_fields[name].default)


if __name__ == "__main__":
    unittest.main()
