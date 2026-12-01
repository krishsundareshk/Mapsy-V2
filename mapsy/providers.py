"""Thin LLM provider interface for MAPSY and model benchmarks.

Keeps the existing Ollama path unchanged while allowing hosted providers
(OpenAI-compatible, Gemini) behind the same generate(messages, params) contract.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class ProviderResult:
    text: str
    input_tokens: int
    output_tokens: int
    finish_reason: str
    latency_ms: float
    error: str | None = None


class LLMProvider:
    def generate(self, messages: list[dict[str, str]], params: dict[str, Any]) -> ProviderResult:
        raise NotImplementedError


class OllamaProvider(LLMProvider):
    """Exact baseline Ollama /api/chat provider."""

    def __init__(self, base_url: str | None = None) -> None:
        self.base_url = (base_url or os.getenv("OLLAMA_URL", "http://localhost:11434")).rstrip("/")

    def generate(self, messages: list[dict[str, str]], params: dict[str, Any]) -> ProviderResult:
        options: dict[str, Any] = {
            "temperature": params.get("temperature", 0.2),
            "num_ctx": params.get("num_ctx", 8192),
        }
        if params.get("num_predict") is not None:
            options["num_predict"] = params["num_predict"]
        if params.get("seed") is not None:
            options["seed"] = params["seed"]

        body: dict[str, Any] = {
            "model": params["model"],
            "format": params.get("format", "json"),
            "stream": False,
            "options": options,
            "messages": messages,
        }
        timeout_s = float(params.get("timeout_s", 180.0))
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=timeout_s) as client:
                resp = client.post(f"{self.base_url}/api/chat", json=body)
                resp.raise_for_status()
                data = resp.json()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            content = (data.get("message") or {}).get("content") or ""
            in_tok = int(data.get("prompt_eval_count") or 0)
            out_tok = int(data.get("eval_count") or 0)
            finish_reason = str(data.get("done_reason") or ("stop" if data.get("done") else "length"))
            return ProviderResult(
                text=content,
                input_tokens=in_tok,
                output_tokens=out_tok,
                finish_reason=finish_reason,
                latency_ms=latency_ms,
            )
        except httpx.TimeoutException:
            return ProviderResult("", 0, 0, "timeout", (time.perf_counter() - t0) * 1000.0, error="timeout")
        except Exception as exc:
            return ProviderResult(
                "", 0, 0, "error", (time.perf_counter() - t0) * 1000.0, error=f"{type(exc).__name__}: {exc}"
            )


class OpenAICompatibleProvider(LLMProvider):
    """Hosted OpenAI / OpenRouter / Together / Groq chat-completions provider."""

    def __init__(self, base_url: str = "https://api.openai.com/v1", api_key_env: str = "OPENAI_API_KEY") -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env

    def generate(self, messages: list[dict[str, str]], params: dict[str, Any]) -> ProviderResult:
        api_key = os.getenv(self.api_key_env)
        if not api_key:
            return ProviderResult("", 0, 0, "error", 0.0, error=f"Missing env var {self.api_key_env}")

        body: dict[str, Any] = {
            "model": params["model"],
            "messages": messages,
            "temperature": params.get("temperature", 0.2),
        }
        if params.get("num_predict") is not None:
            body["max_tokens"] = params["num_predict"]
        if params.get("format") == "json":
            body["response_format"] = {"type": "json_object"}
        if params.get("seed") is not None:
            body["seed"] = params["seed"]

        timeout_s = float(params.get("timeout_s", 180.0))
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=timeout_s) as client:
                resp = client.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=body,
                )
                resp.raise_for_status()
                data = resp.json()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            choice = (data.get("choices") or [{}])[0]
            content = (choice.get("message") or {}).get("content") or ""
            usage = data.get("usage") or {}
            fr = str(choice.get("finish_reason") or "stop")
            return ProviderResult(
                text=content,
                input_tokens=int(usage.get("prompt_tokens") or 0),
                output_tokens=int(usage.get("completion_tokens") or 0),
                finish_reason="length" if fr == "length" else fr,
                latency_ms=latency_ms,
            )
        except httpx.TimeoutException:
            return ProviderResult("", 0, 0, "timeout", (time.perf_counter() - t0) * 1000.0, error="timeout")
        except Exception as exc:
            return ProviderResult(
                "", 0, 0, "error", (time.perf_counter() - t0) * 1000.0, error=f"{type(exc).__name__}: {exc}"
            )


class GeminiProvider(LLMProvider):
    """Hosted Google Gemini REST provider."""

    def __init__(self, api_key_env: str = "GEMINI_API_KEY") -> None:
        self.api_key_env = api_key_env

    def generate(self, messages: list[dict[str, str]], params: dict[str, Any]) -> ProviderResult:
        api_key = os.getenv(self.api_key_env)
        if not api_key:
            return ProviderResult("", 0, 0, "error", 0.0, error=f"Missing env var {self.api_key_env}")

        sys_parts = [m["content"] for m in messages if m["role"] == "system"]
        user_parts = [m["content"] for m in messages if m["role"] != "system"]
        gen_cfg: dict[str, Any] = {"temperature": params.get("temperature", 0.2)}
        if params.get("num_predict") is not None:
            gen_cfg["maxOutputTokens"] = params["num_predict"]
        if params.get("format") == "json":
            gen_cfg["responseMimeType"] = "application/json"

        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": "\n\n".join(user_parts)}]}],
            "generationConfig": gen_cfg,
        }
        if sys_parts:
            body["systemInstruction"] = {"parts": [{"text": "\n\n".join(sys_parts)}]}

        model_id = params["model"]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
        timeout_s = float(params.get("timeout_s", 180.0))
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=timeout_s) as client:
                resp = client.post(url, json=body)
                resp.raise_for_status()
                data = resp.json()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            cand = (data.get("candidates") or [{}])[0]
            parts = (cand.get("content") or {}).get("parts") or []
            content = "".join(p.get("text", "") for p in parts)
            usage = data.get("usageMetadata") or {}
            fr_raw = str(cand.get("finishReason") or "STOP").upper()
            fr = "length" if fr_raw == "MAX_TOKENS" else ("stop" if fr_raw == "STOP" else fr_raw.lower())
            return ProviderResult(
                text=content,
                input_tokens=int(usage.get("promptTokenCount") or 0),
                output_tokens=int(usage.get("candidatesTokenCount") or 0),
                finish_reason=fr,
                latency_ms=latency_ms,
            )
        except httpx.TimeoutException:
            return ProviderResult("", 0, 0, "timeout", (time.perf_counter() - t0) * 1000.0, error="timeout")
        except Exception as exc:
            return ProviderResult(
                "", 0, 0, "error", (time.perf_counter() - t0) * 1000.0, error=f"{type(exc).__name__}: {exc}"
            )


def get_provider(provider_name: str = "ollama", **kwargs: Any) -> LLMProvider:
    name = provider_name.lower()
    if name == "ollama":
        return OllamaProvider(base_url=kwargs.get("base_url"))
    if name in {"openai", "openai_compatible", "openrouter", "together", "groq"}:
        return OpenAICompatibleProvider(
            base_url=kwargs.get("base_url", "https://api.openai.com/v1"),
            api_key_env=kwargs.get("api_key_env", "OPENAI_API_KEY"),
        )
    if name == "gemini":
        return GeminiProvider(api_key_env=kwargs.get("api_key_env", "GEMINI_API_KEY"))
    raise ValueError(f"Unknown provider: {provider_name}")
