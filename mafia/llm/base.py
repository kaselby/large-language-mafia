"""Abstract LLM provider interface."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class LLMResponse:
    """Response from an LLM completion."""

    content: str
    model: str
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cost_usd: Optional[float] = None
    cached_tokens: Optional[int] = None
    request_id: Optional[str] = None
    reasoning: Optional[str] = None  # Reasoning/thinking content (for models that support it)

    @property
    def total_tokens(self) -> Optional[int]:
        if self.input_tokens is not None and self.output_tokens is not None:
            return self.input_tokens + self.output_tokens
        return None


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    async def complete(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        response_format: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Generate a completion from a message history.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.
                      Roles are typically 'system', 'user', 'assistant'.
            model: Model identifier (provider-specific format).
            temperature: Sampling temperature (0.0 - 2.0).
            max_tokens: Maximum tokens to generate.
            response_format: Optional JSON schema for structured output.
                            Format: {"type": "json_schema", "json_schema": {...}}
            **kwargs: Additional provider-specific parameters.

        Returns:
            LLMResponse with the generated content and metadata.
        """
        pass

    @abstractmethod
    async def close(self) -> None:
        """Close any open connections."""
        pass
