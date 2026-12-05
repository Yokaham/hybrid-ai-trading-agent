"""Unit tests for OllamaLifecycleManager."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from hybrid_agent.models.ollama_manager import (
    DEFAULT_RESEARCHER_MODEL,
    FALLBACK_QWEN_MODEL,
    OllamaLifecycleManager,
)


def test_ollama_manager_registers_and_warms_researcher_model(tmp_path: Path) -> None:
    modelfile = tmp_path / "Modelfile.market_researcher"
    modelfile.write_text("FROM qwen3:8b\n", encoding="utf-8")

    mgr = OllamaLifecycleManager(modelfile_path=modelfile)

    tags_resp = MagicMock()
    tags_resp.status = 200
    tags_resp.read.return_value = b'{"models": [{"name": "qwen3:8b"}]}'
    tags_resp.__enter__.return_value = tags_resp

    chat_resp = MagicMock()
    chat_resp.status = 200
    chat_resp.__enter__.return_value = chat_resp

    with (
        patch(
            "hybrid_agent.models.ollama_manager.urllib.request.urlopen",
            side_effect=[tags_resp, tags_resp, chat_resp],
        ),
        patch("hybrid_agent.models.ollama_manager.subprocess.run") as mock_run,
    ):
        mock_run.return_value = MagicMock(returncode=0)
        selected = mgr.initialize()

    assert selected == DEFAULT_RESEARCHER_MODEL
    mock_run.assert_called_once()


def test_ollama_manager_falls_back_to_qwen3_if_modelfile_missing(tmp_path: Path) -> None:
    mgr = OllamaLifecycleManager(modelfile_path=tmp_path / "missing.modelfile")
    with patch.object(mgr, "list_models", return_value=["qwen3:8b"]):
        assert mgr.ensure_researcher_model() == FALLBACK_QWEN_MODEL
