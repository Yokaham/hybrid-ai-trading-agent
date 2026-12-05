"""Automatic lifecycle management for local Ollama Qwen3:8B Market Researcher LLM."""

import json
import logging
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_RESEARCHER_MODEL = "hybrid-market-researcher"
FALLBACK_QWEN_MODEL = "qwen3:8b"


class OllamaLifecycleManager:
    """Auto-starts Ollama, registers the custom Market Researcher model, and warms VRAM."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model_name: str = DEFAULT_RESEARCHER_MODEL,
        modelfile_path: str | Path | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.modelfile_path = (
            Path(modelfile_path)
            if modelfile_path is not None
            else Path(__file__).resolve().parents[1] / "prompts" / "Modelfile.market_researcher"
        )
        self._proc: subprocess.Popen[bytes] | None = None

    def is_running(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags")
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                return bool(resp.status == 200)
        except Exception:  # noqa: BLE001
            return False

    def list_models(self) -> list[str]:
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags")
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            return [str(m.get("name", "")) for m in data.get("models", [])]
        except Exception:  # noqa: BLE001
            return []

    def ensure_running(self, wait_seconds: float = 15.0) -> bool:
        """Start `ollama serve` in the background if not already running."""
        if self.is_running():
            return True

        try:
            self._proc = subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            logger.warning("Could not launch ollama serve: %s", exc)
            return False

        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if self.is_running():
                return True
            time.sleep(0.5)
        return False

    def ensure_researcher_model(self) -> str:
        """Ensure `hybrid-market-researcher` is created from Modelfile, else return fallback."""
        installed = self.list_models()
        if any(m.startswith(self.model_name) for m in installed):
            return self.model_name

        if self.modelfile_path.exists() and any(m.startswith("qwen3:8b") for m in installed):
            try:
                res = subprocess.run(
                    ["ollama", "create", self.model_name, "-f", str(self.modelfile_path)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                if res.returncode == 0:
                    return self.model_name
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to create %s: %s", self.model_name, exc)

        return FALLBACK_QWEN_MODEL

    def warmup(self, model_name: str | None = None) -> bool:
        """Load the model into RTX 4050 VRAM with a minimal 1-token request."""
        target = model_name or self.model_name
        body = json.dumps(
            {
                "model": target,
                "messages": [{"role": "user", "content": "ok"}],
                "stream": False,
                "think": False,
                "keep_alive": "10m",
                "options": {"num_ctx": 2048, "num_predict": 1},
            }
        ).encode("utf-8")
        try:
            req = urllib.request.Request(
                f"{self.base_url}/api/chat",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                return bool(resp.status == 200)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Ollama warmup failed for %s: %s", target, exc)
            return False

    def initialize(self) -> str | None:
        """Full startup sequence: ensure server running -> register researcher model -> warm VRAM."""
        if not self.ensure_running():
            return None
        active_model = self.ensure_researcher_model()
        self.warmup(active_model)
        return active_model

    def shutdown(self) -> None:
        """Terminate spawned `ollama serve` process if this manager started it."""
        if self._proc is not None:
            self._proc.terminate()
            self._proc = None
