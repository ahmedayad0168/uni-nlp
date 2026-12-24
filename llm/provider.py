"""
llm/provider.py
OpenRouter LLM provider configured with free-tier models and automatic fallback.
"""

from typing import Any
from openai import OpenAI
from schemas import get_settings

FREE_OPENROUTER_MODELS: tuple[str, ...] = (
    "openrouter/free",
    "nvidia/nemotron-3.5-lightning:free",
    "google/gemma-4-26b-a4b-it:free",
    "liquid/lfm-3-1.7b:free",
)


class OpenRouterProvider:
    """Wrapper around OpenRouter chat completions (with tool calling) for free models."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        fallback_models: tuple[str, ...] = FREE_OPENROUTER_MODELS[1:],
        base_url: str | None = None,
        site_url: str = "https://ahmedayad0168.github.io",
        app_name: str = "Bilingual Search Agent",
        timeout: float | None = None,
    ) -> None:
        settings = get_settings()
        resolved_key = (api_key or settings.openrouter_api_key or "").strip()
        if not resolved_key:
            raise ValueError(
                "OPENROUTER_API_KEY is missing. Set it in your environment or pass api_key."
            )

        self.model = model or settings.default_model
        self.fallback_models = tuple(m for m in fallback_models if m != self.model)
        self.default_headers = {
            "HTTP-Referer": site_url,
            "X-Title": app_name,
        }
        self.client = OpenAI(
            api_key=resolved_key,
            base_url=base_url or settings.openrouter_base_url,
            timeout=settings.llm_timeout_seconds if timeout is None else timeout,
            default_headers=self.default_headers,
        )

    def candidate_models(self, override_model: str | None = None) -> list[str]:
        primary = (override_model or self.model).strip()
        models = [primary] if primary else []
        for m in self.fallback_models:
            if m not in models:
                models.append(m)
        return models

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> tuple[Any, str]:
        """
        Send a chat completion request across primary and fallback free OpenRouter models.
        Returns (response_object, model_used).
        """
        last_error: Exception | None = None

        for candidate in self.candidate_models(model):
            kwargs: dict[str, Any] = {
                "model": candidate,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = tool_choice or "auto"

            try:
                response = self.client.chat.completions.create(**kwargs)
                return response, candidate
            except Exception as exc:
                last_error = exc
                continue

        raise RuntimeError(f"All OpenRouter free models failed. Last error: {last_error}")