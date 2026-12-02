from pathlib import Path

import httpx
import numpy as np

from src.llm_explainer import (
    build_explanation_prompt,
    detect_provider,
    generate_multilingual_explanation,
    is_llm_configured,
)


def test_detect_provider_by_prefix():
    assert detect_provider("gsk_abc123") == "groq"
    assert detect_provider("sk-ant-abc123") == "anthropic"
    assert detect_provider("AIzaSy123") == "gemini"
    assert detect_provider("sk-proj-123") == "openai"


def test_is_llm_configured_from_env_file(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_API_KEY=\n", encoding="utf-8")
    assert not is_llm_configured(env_file)

    env_file.write_text("LLM_API_KEY=gsk_test_key_123\n", encoding="utf-8")
    assert is_llm_configured(env_file)


def test_generate_multilingual_explanation_groq(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_API_KEY=gsk_test_key_123\n", encoding="utf-8")

    prediction = {
        "grade": 2,
        "grade_label": "Moderate DR",
        "probabilities": np.asarray([0.05, 0.10, 0.60, 0.15, 0.10], dtype=float),
        "referable_probability": 0.85,
        "binary_label": "Referable DR",
        "binary_threshold": 0.5,
    }
    quality = {"status": "PASS"}

    captured = {}

    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "Mock Telugu explanation."}}]}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return FakeResponse()

    monkeypatch.setattr(httpx, "post", fake_post)
    text = generate_multilingual_explanation(prediction, quality, "Telugu", env_path=env_file)
    assert text == "Mock Telugu explanation."
    assert "api.groq.com" in captured["url"]
    assert "Telugu" in build_explanation_prompt(prediction, quality, "Telugu")
