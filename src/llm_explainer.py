"""Multilingual screening explanation generator backed by an external LLM API."""

from __future__ import annotations

import os
from pathlib import Path

import httpx

from .config import PROJECT_ROOT


def load_llm_settings(env_path: Path | None = None) -> dict[str, str]:
    """Read LLM configuration from environment variables or a local .env file."""
    file_values: dict[str, str] = {}
    target = env_path or (PROJECT_ROOT / ".env")
    if target.is_file():
        for raw_line in target.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            file_values[key.strip()] = val.strip().strip('"').strip("'")

    def _get(name: str, default: str = "") -> str:
        return (os.environ.get(name) or file_values.get(name) or default).strip()

    return {
        "api_key": _get("LLM_API_KEY"),
        "provider": _get("LLM_PROVIDER").lower(),
        "model": _get("LLM_MODEL"),
    }


def detect_provider(api_key: str, explicit_provider: str = "") -> str:
    """Infer the LLM provider from an explicit setting or API key prefix."""
    if explicit_provider in {"groq", "openai", "anthropic", "gemini"}:
        return explicit_provider
    if api_key.startswith("gsk_"):
        return "groq"
    if api_key.startswith("sk-ant-"):
        return "anthropic"
    if api_key.startswith("AIza"):
        return "gemini"
    if api_key.startswith("sk-"):
        return "openai"
    return "groq"


def is_llm_configured(env_path: Path | None = None) -> bool:
    """Return True when a non-empty LLM_API_KEY is available."""
    return bool(load_llm_settings(env_path)["api_key"])


def build_explanation_prompt(prediction: dict, quality: dict, language: str) -> str:
    """Build a concise, plain-language prompt from structured screening outputs."""
    grade = int(prediction["grade"])
    grade_label = prediction["grade_label"]
    confidence = float(prediction["probabilities"][grade])
    referable_prob = float(prediction["referable_probability"])
    binary_label = prediction["binary_label"]
    quality_status = quality.get("status", "PASS")

    return (
        f"You are a helpful medical communication assistant for an academic Diabetic Retinopathy (DR) screening prototype.\n"
        f"Explain the following automated retinal screening result in {language} (use the native script for {language} when applicable, e.g., Hindi/Telugu/Tamil/Kannada/Bengali).\n"
        f"Keep the explanation clear, calm, and easy for a patient or non-specialist to understand (4-6 short sentences).\n\n"
        f"Structured screening output:\n"
        f"- Image quality check: {quality_status}\n"
        f"- Predicted DR severity: Grade {grade} ({grade_label})\n"
        f"- Model confidence for predicted grade: {confidence:.1%}\n"
        f"- Binary referral screening: {binary_label} (referable probability for Grades 2-4: {referable_prob:.1%})\n"
        f"- Visual explainability: Grad-CAM highlights retinal regions that influenced the AI model.\n\n"
        f"Include:\n"
        f"1. What the predicted grade and referral status mean in simple terms.\n"
        f"2. A brief note on what the Grad-CAM heatmap shows.\n"
        f"3. A clear reminder that this is an AI screening aid, not a clinical diagnosis, and a qualified eye specialist (ophthalmologist) should review the result."
    )


def generate_multilingual_explanation(
    prediction: dict,
    quality: dict,
    language: str = "English",
    *,
    env_path: Path | None = None,
    timeout: float = 30.0,
) -> str:
    """Call the configured LLM provider to generate a multilingual explanation."""
    settings = load_llm_settings(env_path)
    api_key = settings["api_key"]
    if not api_key:
        raise RuntimeError("LLM_API_KEY is not configured in the environment or .env file.")

    provider = detect_provider(api_key, settings["provider"])
    prompt = build_explanation_prompt(prediction, quality, language)

    if provider in {"groq", "openai"}:
        url = (
            "https://api.groq.com/openai/v1/chat/completions"
            if provider == "groq"
            else "https://api.openai.com/v1/chat/completions"
        )
        if settings["model"]:
            candidate_models = [settings["model"]]
        elif provider == "groq":
            candidate_models = [
                "openai/gpt-oss-120b",
                "openai/gpt-oss-20b",
                "llama-3.3-70b-versatile",
            ]
        else:
            candidate_models = ["gpt-4o-mini"]

        last_response = None
        for model in candidate_models:
            response = httpx.post(
                url,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.3,
                    "max_tokens": 1500,
                },
                timeout=timeout,
            )
            if getattr(response, "status_code", 200) != 404:
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"].strip()
            last_response = response
        if last_response is not None:
            last_response.raise_for_status()

    if provider == "gemini":
        model = settings["model"] or "gemini-2.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        response = httpx.post(
            url,
            params={"key": api_key},
            headers={"Content-Type": "application/json"},
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=timeout,
        )
        response.raise_for_status()
        data = response.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    if provider == "anthropic":
        model = settings["model"] or "claude-3-5-haiku-latest"
        response = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "max_tokens": 450,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=timeout,
        )
        response.raise_for_status()
        data = response.json()
        return data["content"][0]["text"].strip()

    raise ValueError(f"Unsupported LLM provider: {provider}")
