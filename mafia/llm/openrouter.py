"""OpenRouter LLM provider implementation."""

import asyncio
from typing import Any, Optional

import httpx
from lmnr import observe

from .base import LLMProvider, LLMResponse


class OpenRouterError(Exception):
    """Error from OpenRouter API."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


class OpenRouterProvider(LLMProvider):
    """LLM provider using OpenRouter API."""

    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(
        self,
        api_key: str,
        timeout: float = 120.0,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ):
        """
        Initialize OpenRouter provider.

        Args:
            api_key: OpenRouter API key.
            timeout: Request timeout in seconds.
            max_retries: Maximum number of retries on failure.
            retry_delay: Base delay between retries (exponential backoff).
        """
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.BASE_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://github.com/llm-mafia",
                    "X-Title": "LLM Mafia",
                },
                timeout=self.timeout,
            )
        return self._client

    @observe(name="openrouter_completion", span_type="LLM")
    async def complete(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        response_format: Optional[dict] = None,
        **kwargs,
    ) -> LLMResponse:
        """Generate completion via OpenRouter."""
        client = await self._get_client()

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **kwargs,
        }

        # Ask OpenRouter to include usage accounting (including billed cost, if available).
        # Callers can override by explicitly passing `usage=...` in kwargs.
        if "usage" not in payload:
            payload["usage"] = {"include": True}

        if response_format:
            payload["response_format"] = response_format

        last_error: Optional[Exception] = None

        for attempt in range(self.max_retries):
            try:
                response = await client.post("/chat/completions", json=payload)

                if response.status_code == 429:
                    # Rate limited - wait and retry
                    retry_after = float(response.headers.get("Retry-After", 5))
                    await asyncio.sleep(retry_after)
                    continue

                if response.status_code >= 400:
                    error_data = response.json() if response.content else {}
                    error_msg = error_data.get("error", {}).get(
                        "message", f"HTTP {response.status_code}"
                    )
                    raise OpenRouterError(error_msg, response.status_code)

                data = response.json()
                choice = data["choices"][0]
                message = choice["message"]
                usage: dict[str, Any] = data.get("usage") or {}

                prompt_details = usage.get("prompt_tokens_details") or {}
                cached_tokens = prompt_details.get("cached_tokens")

                # OpenRouter usage accounting can include billed cost in USD credits.
                cost = usage.get("cost")
                try:
                    cost_usd = float(cost) if cost is not None else None
                except (TypeError, ValueError):
                    cost_usd = None

                # Capture reasoning content if present (for models like Claude extended
                # thinking, DeepSeek R1, etc.). Different providers use different field names.
                reasoning = message.get("reasoning_content") or message.get("reasoning")

                return LLMResponse(
                    content=message["content"],
                    model=data.get("model", model),
                    input_tokens=usage.get("prompt_tokens"),
                    output_tokens=usage.get("completion_tokens"),
                    cost_usd=cost_usd,
                    cached_tokens=cached_tokens,
                    request_id=data.get("id"),
                    reasoning=reasoning,
                )

            except httpx.TimeoutException as e:
                last_error = e
                await asyncio.sleep(self.retry_delay * (2**attempt))
            except httpx.RequestError as e:
                last_error = e
                await asyncio.sleep(self.retry_delay * (2**attempt))

        raise OpenRouterError(f"Failed after {self.max_retries} retries: {last_error}")

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> "OpenRouterProvider":
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()
