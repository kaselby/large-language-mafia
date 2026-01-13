"""Model pricing information for cost tracking."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelPricing:
    """Pricing per million tokens."""
    input: float  # $/M input tokens
    output: float  # $/M output tokens


# Pricing as of January 2026 (via OpenRouter)
# Format: "provider/model" -> ModelPricing(input_$/M, output_$/M)
MODEL_PRICING: dict[str, ModelPricing] = {
    # Anthropic
    "anthropic/claude-opus-4.5": ModelPricing(5.00, 25.00),
    "anthropic/claude-sonnet-4.5": ModelPricing(3.00, 15.00),
    "anthropic/claude-sonnet-4": ModelPricing(3.00, 15.00),
    "anthropic/claude-3.5-sonnet": ModelPricing(3.00, 15.00),
    "anthropic/claude-3-5-sonnet": ModelPricing(3.00, 15.00),
    "anthropic/claude-haiku-4.5": ModelPricing(1.00, 5.00),
    "anthropic/claude-3-haiku": ModelPricing(0.25, 1.25),

    # OpenAI
    "openai/gpt-5.2": ModelPricing(1.75, 14.00),
    "openai/gpt-5": ModelPricing(1.25, 10.00),
    "openai/gpt-4o": ModelPricing(2.50, 10.00),
    "openai/gpt-4o-mini": ModelPricing(0.15, 0.60),
    "openai/gpt-4-turbo": ModelPricing(10.00, 30.00),

    # Google
    "google/gemini-2.5-pro": ModelPricing(1.25, 10.00),
    "google/gemini-2.5-flash": ModelPricing(0.30, 2.50),
    "google/gemini-2.5-flash-lite": ModelPricing(0.10, 0.40),
    "google/gemini-pro-1.5": ModelPricing(1.25, 5.00),
    "google/gemini-flash-1.5": ModelPricing(0.075, 0.30),

    # DeepSeek
    "deepseek/deepseek-chat": ModelPricing(0.14, 0.28),
    "deepseek/deepseek-v3": ModelPricing(0.28, 0.42),
    "deepseek/deepseek-r1": ModelPricing(0.55, 2.19),

    # Moonshot (Kimi)
    "moonshotai/kimi-k2": ModelPricing(0.60, 2.50),
    "moonshot/kimi-k2": ModelPricing(0.60, 2.50),

    # Meta Llama (via various providers)
    "meta-llama/llama-3.3-70b-instruct": ModelPricing(0.40, 0.40),
    "meta-llama/llama-3.1-405b-instruct": ModelPricing(2.00, 2.00),

    # Mistral
    "mistralai/mistral-large": ModelPricing(2.00, 6.00),
    "mistralai/mistral-medium": ModelPricing(2.70, 8.10),
}

# Default fallback pricing (conservative estimate)
DEFAULT_PRICING = ModelPricing(1.00, 5.00)

# Display names for models (friendly names for UI)
MODEL_DISPLAY_NAMES: dict[str, str] = {
    # Anthropic
    "anthropic/claude-opus-4.5": "Claude Opus 4.5",
    "anthropic/claude-sonnet-4.5": "Claude Sonnet 4.5",
    "anthropic/claude-sonnet-4": "Claude Sonnet 4",
    "anthropic/claude-3.5-sonnet": "Claude Sonnet 3.5",
    "anthropic/claude-3-5-sonnet": "Claude Sonnet 3.5",
    "anthropic/claude-haiku-4.5": "Claude Haiku 4.5",
    "anthropic/claude-3-haiku": "Claude Haiku 3",

    # OpenAI
    "openai/gpt-5.2": "GPT-5.2",
    "openai/gpt-5": "GPT-5",
    "openai/gpt-4o": "GPT-4o",
    "openai/gpt-4o-mini": "GPT-4o Mini",
    "openai/gpt-4-turbo": "GPT-4 Turbo",

    # Google
    "google/gemini-2.5-pro": "Gemini 2.5 Pro",
    "google/gemini-2.5-pro-preview": "Gemini 2.5 Pro",
    "google/gemini-2.5-flash": "Gemini 2.5 Flash",
    "google/gemini-2.5-flash-preview": "Gemini 2.5 Flash",
    "google/gemini-2.5-flash-lite": "Gemini 2.5 Flash Lite",
    "google/gemini-2.5-flash-lite-preview": "Gemini 2.5 Flash Lite",
    "google/gemini-3-flash-preview": "Gemini 3 Flash",
    "google/gemini-pro-1.5": "Gemini Pro 1.5",
    "google/gemini-flash-1.5": "Gemini Flash 1.5",

    # DeepSeek
    "deepseek/deepseek-chat": "DeepSeek Chat",
    "deepseek/deepseek-v3": "DeepSeek V3",
    "deepseek/deepseek-r1": "DeepSeek R1",

    # Moonshot (Kimi)
    "moonshotai/kimi-k2": "Kimi K2",
    "moonshot/kimi-k2": "Kimi K2",

    # Meta Llama
    "meta-llama/llama-3.3-70b-instruct": "Llama 3.3 70B",
    "meta-llama/llama-3.1-405b-instruct": "Llama 3.1 405B",

    # Mistral
    "mistralai/mistral-large": "Mistral Large",
    "mistralai/mistral-medium": "Mistral Medium",
}


def get_pricing(model: str) -> ModelPricing:
    """Get pricing for a model, with fallback to default."""
    # Try exact match
    if model in MODEL_PRICING:
        return MODEL_PRICING[model]

    # Try without version suffixes (e.g., "anthropic/claude-3.5-sonnet:beta")
    base_model = model.split(":")[0]
    if base_model in MODEL_PRICING:
        return MODEL_PRICING[base_model]

    # Try partial match (for model variants)
    model_lower = model.lower()
    for key, pricing in MODEL_PRICING.items():
        if key.lower() in model_lower or model_lower in key.lower():
            return pricing

    return DEFAULT_PRICING


def calculate_cost(input_tokens: int, output_tokens: int, model: str) -> float:
    """Calculate cost in USD for given token counts."""
    pricing = get_pricing(model)
    input_cost = (input_tokens / 1_000_000) * pricing.input
    output_cost = (output_tokens / 1_000_000) * pricing.output
    return input_cost + output_cost


def format_cost(cost: float) -> str:
    """Format cost for display."""
    if cost < 0.01:
        return f"${cost:.4f}"
    elif cost < 1.00:
        return f"${cost:.3f}"
    else:
        return f"${cost:.2f}"


def get_model_display_name(model: str) -> str:
    """Get a friendly display name for a model."""
    # Try exact match
    if model in MODEL_DISPLAY_NAMES:
        return MODEL_DISPLAY_NAMES[model]

    # Try without version suffixes (e.g., ":beta", ":free")
    base_model = model.split(":")[0]
    if base_model in MODEL_DISPLAY_NAMES:
        return MODEL_DISPLAY_NAMES[base_model]

    # Unknown model - return as-is
    return model
