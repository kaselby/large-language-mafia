"""Pydantic schemas for structured LLM outputs."""

from pydantic import BaseModel, Field
from typing import Optional


class DayResponseOutput(BaseModel):
    """Structured output schema for day phase responses.

    Used by priority strategies that need next_priority piggybacked
    on the day response to reduce API calls.
    """

    message: str = Field(
        description="Your message to the group. Include discussion, analysis, and optionally a vote using **VOTE: PlayerName** format."
    )
    next_priority: Optional[float] = Field(
        default=None,
        ge=0,
        le=10,
        description="Set this value (0-10) to change your speaking priority. Omit to keep your current priority."
    )
