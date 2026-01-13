"""LLM-backed player implementation."""

import json
import re
from typing import Any, Optional

from ..game.actions import ActionType
from ..game.context import GameContext
from ..game.roles import Role
from ..game.state import GameState
from ..llm.base import LLMProvider, LLMResponse
from ..llm.pricing import calculate_cost
from ..prompts.system import (
    get_mafia_chat_prompt,
    get_night_action_prompt,
    get_priority_prompt,
    get_system_prompt,
)
from .base import DayResponse, MafiaChatResponse, NightResponse, Player
from .schemas import DayResponseOutput


class LLMPlayer(Player):
    """A player backed by an LLM."""

    def __init__(
        self,
        llm: LLMProvider,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 512,
        strategic_level: str = "medium",
        reveal_on_death: bool = False,
        open_setup: bool = True,
        role_counts: dict[str, int] | None = None,
        priority_strategy: str = "llm",
    ):
        """
        Initialize an LLM player.

        Args:
            llm: The LLM provider to use.
            model: Model identifier.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens for responses.
            strategic_level: "low", "medium", or "high" - controls competitive framing.
            reveal_on_death: Whether player alignments are revealed on death.
            open_setup: Whether players know the role distribution.
            role_counts: Role distribution (for open setup).
            priority_strategy: Priority strategy name ("llm", "trigger", "heuristic").
        """
        super().__init__()
        self.llm = llm
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.strategic_level = strategic_level
        self.reveal_on_death = reveal_on_death
        self.open_setup = open_setup
        self.role_counts = role_counts
        self.priority_strategy = priority_strategy

        # Token tracking
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cached_tokens = 0

        # Cost tracking
        self.total_cost_usd_actual = 0.0
        self.total_cost_usd_estimated = 0.0

    def _get_system_prompt(self) -> str:
        """Get the system prompt (static for prefix caching)."""
        return get_system_prompt(
            player_name=self.name,
            role=self.role,
            mafia_partners=self.mafia_partners if self.role == Role.MAFIA else None,
            strategic_level=self.strategic_level,
            reveal_on_death=self.reveal_on_death,
            open_setup=self.open_setup,
            role_counts=self.role_counts,
            priority_strategy=self.priority_strategy,
        )

    def _render_context(self, context: GameContext) -> str:
        """Render the game context for this player."""
        return context.render_for(self.name, self.role)

    def _current_state_section(self, state: GameState) -> str:
        """Build current game state section (appended at end for cache efficiency)."""
        lines = ["=== CURRENT STATE ==="]

        # Alive players
        alive = state.get_alive_player_names()
        lines.append(f"Alive ({len(alive)}): {', '.join(alive)}")

        # Cop investigation results
        if self.role == Role.COP and self.investigation_results:
            lines.append("")
            lines.append("Your investigation results:")
            for target, alignment in self.investigation_results.items():
                lines.append(f"  {target}: {alignment.upper()}")

        # Vote counts (day phase only)
        if state.phase.value == "day":
            lines.append("")
            votes = state.count_votes()
            majority = state.get_majority_threshold()
            lines.append(f"Votes to hammer: {majority}")

            if votes:
                lines.append("Current votes:")
                for target, count in sorted(votes.items(), key=lambda x: -x[1]):
                    voters = [v for v, t in state.votes.items() if t == target]
                    votes_to_lynch = majority - count
                    if votes_to_lynch <= 2:
                        lines.append(f"  {target}: {count} (L-{votes_to_lynch}) ({', '.join(voters)})")
                    else:
                        lines.append(f"  {target}: {count} ({', '.join(voters)})")
            else:
                lines.append("No votes cast yet.")

            # Posts this day
            lines.append(f"Posts this day: {state.turns_this_day}/{state.max_turns_per_day}")

        return "\n".join(lines)

    async def _complete(
        self,
        messages: list[dict[str, str]],
        max_tokens: Optional[int] = None,
        response_format: Optional[dict[str, Any]] = None,
    ) -> LLMResponse:
        """Make an LLM completion and track tokens.

        Args:
            messages: Message history.
            max_tokens: Override default max tokens.
            response_format: Optional JSON schema for structured output.
                           Format: {"type": "json_schema", "json_schema": {...}}
                           Only used if the model/provider supports it.

        Returns the full LLMResponse so callers can access reasoning if available.
        """
        response = await self.llm.complete(
            messages=messages,
            model=self.model,
            temperature=self.temperature,
            max_tokens=max_tokens or self.max_tokens,
            response_format=response_format,
        )

        if response.input_tokens:
            self.total_input_tokens += response.input_tokens
        if response.output_tokens:
            self.total_output_tokens += response.output_tokens
        if response.cached_tokens:
            self.total_cached_tokens += response.cached_tokens

        if response.cost_usd is not None:
            self.total_cost_usd_actual += response.cost_usd
        else:
            # Fallback: estimate using local price table when OpenRouter doesn't return billed cost.
            if response.input_tokens is not None and response.output_tokens is not None:
                self.total_cost_usd_estimated += calculate_cost(
                    response.input_tokens, response.output_tokens, response.model
                )

        return response

    async def _complete_with_validation(
        self,
        messages: list[dict[str, str]],
        validator: callable,
        retry_prompt: str,
        max_tokens: int = 32,
        max_retries: int = 2,
    ):
        """
        Complete with validation and retry.

        Args:
            messages: Initial message list.
            validator: Function that takes response content string and returns parsed value or None.
            retry_prompt: Prompt to send on validation failure.
            max_tokens: Max tokens for completion.
            max_retries: Number of attempts.

        Returns:
            Parsed value from validator, or None if all retries fail.
        """
        for attempt in range(max_retries):
            response = await self._complete(messages, max_tokens=max_tokens)
            result = validator(response.content)

            if result is not None:
                return result

            # Add retry message
            if attempt < max_retries - 1:
                messages.append({"role": "assistant", "content": response.content})
                messages.append({"role": "user", "content": retry_prompt})

        return None

    def _parse_priority(self, response: str) -> Optional[float]:
        """Parse a priority number from response. Returns None if invalid."""
        try:
            match = re.search(r'\d+(?:\.\d+)?', response.strip())
            if match:
                priority = float(match.group())
                if 0 <= priority <= 10:
                    return priority
        except (ValueError, AttributeError):
            pass
        return None

    def _looks_like_json(self, response: str) -> bool:
        """Check if response appears to be an attempted JSON response.

        Used to distinguish between:
        - Attempted JSON that's malformed (should retry)
        - Intentional plain text response (should accept as-is)

        Args:
            response: Raw response string from LLM.

        Returns:
            True if it looks like the model tried to output JSON.
        """
        content = response.strip()
        # Check for JSON object start or markdown code block
        return content.startswith("{") or content.startswith("```")

    def _parse_structured_response(
        self, response: str
    ) -> Optional[DayResponseOutput]:
        """Parse and validate a structured JSON response.

        Attempts to parse JSON from the response and validate it against
        the DayResponseOutput schema. Handles common issues like markdown
        code blocks around JSON.

        Args:
            response: Raw response string from LLM.

        Returns:
            Validated DayResponseOutput if successful, None otherwise.
        """
        content = response.strip()

        # Strip markdown code blocks if present
        if content.startswith("```"):
            # Remove opening fence (with optional language tag)
            first_newline = content.find("\n")
            if first_newline != -1:
                content = content[first_newline + 1:]
            # Remove closing fence
            if content.endswith("```"):
                content = content[:-3].rstrip()

        try:
            data = json.loads(content)
            # Ensure message field exists (required)
            if "message" not in data:
                return None
            return DayResponseOutput.model_validate(data)
        except (json.JSONDecodeError, ValueError):
            return None

    def _make_target_parser(self, valid_targets: list[str]):
        """Create a target parser for the given valid targets."""
        def parser(response: str) -> Optional[str]:
            response_clean = response.strip()
            # Try exact match first
            for target in valid_targets:
                if response_clean.lower() == target.lower():
                    return target
            # Try finding target name in response
            for target in valid_targets:
                if target.lower() in response_clean.lower():
                    return target
            return None
        return parser

    async def get_speaking_priority(
        self, context: GameContext, state: GameState
    ) -> float:
        """Get speaking priority from the LLM with validation retry."""
        game_context = self._render_context(context)
        current_state = self._current_state_section(state)
        priority_prompt = get_priority_prompt(strategic_level=self.strategic_level)

        messages = [
            {"role": "system", "content": self._get_system_prompt()},
            {"role": "user", "content": f"{game_context}\n\n{current_state}\n\n{priority_prompt}"},
        ]

        result = await self._complete_with_validation(
            messages=messages,
            validator=self._parse_priority,
            retry_prompt="Invalid response. Reply with ONLY a single number from 0-10, nothing else.",
            max_tokens=16,
        )

        return result if result is not None else 0.0

    async def get_day_response(
        self,
        context: GameContext,
        state: GameState,
        use_structured_output: bool = False,
    ) -> DayResponse:
        """Get day phase response from the LLM.

        Args:
            context: Game context with player-specific view.
            state: Current game state.
            use_structured_output: If True, request JSON output with next_priority.
        """
        game_context = self._render_context(context)
        current_state = self._current_state_section(state)

        # Add turn prompt
        turn_prompt = (
            f"=== YOUR TURN ===\n"
            f"You are {self.name}. Respond to the discussion above.\n"
            f"To vote, use exactly: **VOTE: PlayerName** (or **VOTE: no_lynch**)"
        )

        # D1 framing for high strategic level
        if self.strategic_level == "high" and state.day_number == 1:
            turn_prompt += "\n\nD1: No flips yet. Reads come from pressure, reactions, and positioning."

        # Add structured output instructions if needed
        if use_structured_output:
            turn_prompt += """

If you want to update your speaking priority, respond with JSON:
{
  "message": "your message (sent to other players, include your vote here)",
  "next_priority": 0-10 (your urgency to speak next turn)
}

Otherwise, respond normally with just your message."""

        messages = [
            {"role": "system", "content": self._get_system_prompt()},
            {"role": "user", "content": f"{game_context}\n\n{current_state}\n\n{turn_prompt}"},
        ]

        if use_structured_output:
            return await self._get_day_response_structured(messages, state)
        else:
            return await self._get_day_response_plain(messages, state)

    async def _get_day_response_plain(
        self, messages: list[dict[str, str]], state: GameState
    ) -> DayResponse:
        """Get day response without structured output."""
        response = await self._complete(messages)
        vote = self._extract_vote(response.content, state)
        return DayResponse(message=response.content, vote=vote)

    async def _get_day_response_structured(
        self, messages: list[dict[str, str]], state: GameState, max_retries: int = 2
    ) -> DayResponse:
        """Get day response with optional structured JSON output.

        The model can either:
        - Return JSON with message + next_priority (to update speaking priority)
        - Return plain text (no priority update, treated as normal response)

        Only retries if the response looks like attempted JSON that's malformed.
        Plain text responses are accepted immediately.

        Args:
            messages: Message history for the LLM.
            state: Current game state (for vote validation).
            max_retries: Number of retry attempts for malformed JSON.

        Returns:
            DayResponse with message, vote, and optionally next_priority.
        """
        retry_prompt = (
            "Your JSON was malformed. Please respond with valid JSON:\n"
            '{"message": "your message", "next_priority": 0-10}\n'
            "Or respond with plain text if you don't want to update your priority."
        )

        response = await self._complete(messages)

        for attempt in range(max_retries):
            parsed = self._parse_structured_response(response.content)

            if parsed is not None:
                # Successfully parsed JSON - extract vote from message
                vote = self._extract_vote(parsed.message, state)
                return DayResponse(
                    message=parsed.message,
                    vote=vote,
                    next_priority=parsed.next_priority,
                )

            # Parsing failed - check if it looks like attempted JSON
            if not self._looks_like_json(response.content):
                # Plain text response - accept as-is, no priority update
                break

            # Looks like malformed JSON - retry if we have attempts left
            if attempt < max_retries - 1:
                messages.append({"role": "assistant", "content": response.content})
                messages.append({"role": "user", "content": retry_prompt})
                response = await self._complete(messages)

        # Either plain text or exhausted retries - use raw response
        vote = self._extract_vote(response.content, state)
        return DayResponse(message=response.content, vote=vote, next_priority=None)

    def _extract_vote(self, message: str, state: GameState) -> Optional[str]:
        """Extract a vote or unvote from a message if present.

        Returns:
            Player name if voting for a player
            "no_lynch" if voting for no elimination
            "unvote" if retracting vote
            None if no vote action found
        """
        # Prefer a standalone line to avoid accidentally parsing quoted text.
        # Accept either strict markdown form (**VOTE: Name**) or plain text (VOTE: Name).
        vote_target: Optional[str] = None
        found_unvote = False

        for line in message.splitlines():
            # Check for unvote first
            if re.match(r"^\s*(?:\*\*)?UNVOTE(?:\*\*)?\s*$", line, re.IGNORECASE):
                found_unvote = True
                vote_target = None  # Unvote supersedes any earlier vote in same message

            # Check for vote
            m = re.match(r"^\s*(?:\*\*)?VOTE:\s*([A-Za-z_]\w*)(?:\*\*)?\s*$", line, re.IGNORECASE)
            if m:
                vote_target = m.group(1)
                found_unvote = False  # Vote supersedes any earlier unvote in same message

        # If we found an unvote (and no subsequent vote), return the sentinel
        if found_unvote:
            return "unvote"

        if not vote_target:
            return None

        target = vote_target

        # Handle no_lynch
        if target.lower() in {"no_lynch", "nolynch", "no lynch"}:
            return "no_lynch"

        # Validate target is alive player (case-insensitive match)
        for alive_name in state.get_alive_player_names():
            if alive_name.lower() == target.lower():
                return alive_name

        return None

    async def get_night_action(
        self,
        context: GameContext,
        state: GameState,
        action_type: ActionType,
        valid_targets: list[str],
    ) -> Optional[NightResponse]:
        """Get night action target from the LLM with validation retry."""
        game_context = self._render_context(context)
        action_prompt = get_night_action_prompt(self.role, valid_targets)

        messages = [
            {"role": "system", "content": self._get_system_prompt()},
            {"role": "user", "content": f"{game_context}\n\n=== NIGHT ACTION ===\n{action_prompt}"},
        ]

        # Manual retry loop to capture reasoning from the final successful response
        target_parser = self._make_target_parser(valid_targets)
        max_retries = 2

        for attempt in range(max_retries):
            response = await self._complete(messages, max_tokens=32)
            target = target_parser(response.content)

            if target is not None:
                return NightResponse(target=target, reasoning=response.reasoning)

            # Add retry message
            if attempt < max_retries - 1:
                messages.append({"role": "assistant", "content": response.content})
                messages.append({
                    "role": "user",
                    "content": f"Invalid target. Reply with ONLY one of these names, nothing else: {', '.join(valid_targets)}",
                })

        return None

    def _extract_kill_vote(self, message: str, valid_targets: list[str]) -> Optional[str]:
        """Extract a kill vote from a mafia chat message.

        Returns:
            Target player name if voting to kill
            "nokill" if voting for no kill
            None if no vote found
        """
        for line in message.splitlines():
            # Check for nokill
            if re.match(r"^\s*(?:\*\*)?NOKILL(?:\*\*)?\s*$", line, re.IGNORECASE):
                return "nokill"

            # Check for kill vote
            m = re.match(r"^\s*(?:\*\*)?KILL:\s*([A-Za-z_]\w*)(?:\*\*)?\s*$", line, re.IGNORECASE)
            if m:
                target = m.group(1)
                # Validate target
                for valid_name in valid_targets:
                    if valid_name.lower() == target.lower():
                        return valid_name
        return None

    async def get_mafia_chat_response(
        self, context: GameContext, state: GameState, godfather: str, valid_targets: list[str]
    ) -> Optional[MafiaChatResponse]:
        """Get mafia chat response from the LLM."""
        if self.role != Role.MAFIA:
            return None

        game_context = self._render_context(context)

        prompt = get_mafia_chat_prompt(
            valid_targets,
            godfather,
            night_number=state.day_number,
            strategic_level=self.strategic_level,
        )

        messages = [
            {"role": "system", "content": self._get_system_prompt()},
            {"role": "user", "content": f"{game_context}\n\n=== MAFIA CHAT ===\n{prompt}"},
        ]

        response = await self._complete(messages, max_tokens=self.max_tokens)
        content = response.content.strip() if response.content else ""

        if not content:
            return None

        kill_vote = self._extract_kill_vote(content, valid_targets)
        return MafiaChatResponse(message=content, kill_vote=kill_vote)
