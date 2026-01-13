"""Priority/turn order strategies for speaker selection.

This module provides pluggable strategies for determining which player speaks next
during the day phase. Different strategies trade off between intelligence (LLM-driven
decisions) and cost (API calls).

Strategies:
- LLMPriorityStrategy: Query every player every turn (current, expensive)
- TriggerBasedStrategy: Persistent priorities updated on game events (cheaper) [TODO]
- HeuristicStrategy: Purely deterministic based on game state (free) [TODO]
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Optional
import random

if TYPE_CHECKING:
    from .context import GameContext
    from .state import GameState, PlayerState
    from ..players.base import Player
    from ..config import TurnOrderConfig


class PriorityEvent(Enum):
    """Events that can trigger priority updates."""
    DAY_START = "day_start"
    PLAYER_SPOKE = "player_spoke"
    PLAYER_VOTED = "player_voted"
    PLAYER_MENTIONED = "player_mentioned"
    PLAYER_ACCUSED = "player_accused"
    VOTE_RECEIVED = "vote_received"
    TURN_PASSED = "turn_passed"


class PriorityStrategy(ABC):
    """Abstract base class for speaker selection strategies."""

    def __init__(self, config: "TurnOrderConfig"):
        self.config = config

    @abstractmethod
    async def select_next_speaker(
        self,
        context: "GameContext",
        state: "GameState",
        players: dict[str, "Player"],
        alive_players: list["PlayerState"],
    ) -> Optional["PlayerState"]:
        """
        Select the next player to speak.

        Args:
            context: Game context with conversation history.
            state: Current game state.
            players: Dict mapping player names to Player instances.
            alive_players: List of alive PlayerState objects.

        Returns:
            The PlayerState of the next speaker, or None if all players pass.
        """
        pass

    def on_event(
        self,
        event: PriorityEvent,
        player_name: str,
        state: "GameState",
        **kwargs,
    ) -> None:
        """
        Handle a game event that might affect priorities.

        Override in subclasses that track persistent state.

        Args:
            event: The type of event.
            player_name: The player involved in the event.
            state: Current game state.
            **kwargs: Event-specific data.
        """
        pass

    def on_day_start(self, state: "GameState") -> None:
        """Called at the start of each day phase. Override to reset/initialize state."""
        pass

    def _apply_activity_modifier(
        self,
        raw_priority: float,
        activity_score: float,
        num_alive: int,
    ) -> float:
        """Apply the activity-based modifier to a raw priority."""
        if raw_priority == 0:
            return 0.0

        decay = self.config.decay
        target_score = 1.0 / (1 - decay ** num_alive)
        raw_modifier = 1 + (target_score - activity_score) * self.config.rebalance_factor
        modifier = max(self.config.min_modifier, min(self.config.max_modifier, raw_modifier))

        noise = random.uniform(0, self.config.noise)
        return raw_priority * modifier + noise

    def _decay_activity_scores(self, alive_players: list["PlayerState"]) -> None:
        """Decay activity scores for all alive players."""
        for player in alive_players:
            player.activity_score *= self.config.decay

    def _update_speaker_activity(self, speaker: "PlayerState") -> None:
        """Update activity score after a player speaks."""
        speaker.activity_score += 1.0


class LLMPriorityStrategy(PriorityStrategy):
    """
    Query every player every turn for their speaking priority.

    This is the most intelligent but most expensive strategy - it makes
    N API calls per turn where N is the number of alive players.
    """

    async def select_next_speaker(
        self,
        context: "GameContext",
        state: "GameState",
        players: dict[str, "Player"],
        alive_players: list["PlayerState"],
    ) -> Optional["PlayerState"]:
        import asyncio

        # Decay activity scores
        self._decay_activity_scores(alive_players)

        # Collect priorities from all players in parallel
        async def get_priority(player_state: "PlayerState") -> tuple[str, float]:
            player = players[player_state.name]
            raw = await player.get_speaking_priority(context, state)
            return player_state.name, max(0, min(10, raw))

        priority_tasks = [get_priority(p) for p in alive_players]
        raw_priorities = await asyncio.gather(*priority_tasks)

        # Calculate effective priorities
        priorities: dict[str, float] = {}
        for player_name, raw_priority in raw_priorities:
            player_state = state.get_player(player_name)
            effective = self._apply_activity_modifier(
                raw_priority,
                player_state.activity_score,
                len(alive_players),
            )
            priorities[player_name] = effective

        # Select highest priority
        if not priorities or all(p == 0 for p in priorities.values()):
            return None

        speaker_name = max(priorities, key=lambda n: priorities[n])
        speaker = state.get_player(speaker_name)

        # Update activity score
        self._update_speaker_activity(speaker)

        return speaker


class TriggerBasedStrategy(PriorityStrategy):
    """
    Maintain persistent priorities that update on game events.

    Priority updates occur when:
    - Player speaks (they set their next priority)
    - Player is voted (defensive urgency)
    - Player is mentioned (conversational relevance)
    - N turns pass without speaking (periodic refresh)

    This dramatically reduces API calls while maintaining some intelligence.

    TODO: Full implementation pending.
    """

    async def select_next_speaker(
        self,
        context: "GameContext",
        state: "GameState",
        players: dict[str, "Player"],
        alive_players: list["PlayerState"],
    ) -> Optional["PlayerState"]:
        raise NotImplementedError(
            "TriggerBasedStrategy is not yet implemented. Use 'llm' strategy for now."
        )


class HeuristicStrategy(PriorityStrategy):
    """
    Purely deterministic priority based on game state.

    No LLM calls at all - priority is calculated from:
    - Votes received (defensive urgency)
    - Mentions in recent messages
    - Time since last spoke
    - Random factor for variety

    This is free but less intelligent.

    TODO: Full implementation pending.
    """

    async def select_next_speaker(
        self,
        context: "GameContext",
        state: "GameState",
        players: dict[str, "Player"],
        alive_players: list["PlayerState"],
    ) -> Optional["PlayerState"]:
        raise NotImplementedError(
            "HeuristicStrategy is not yet implemented. Use 'llm' strategy for now."
        )


# Strategy registry
STRATEGY_CLASSES: dict[str, type[PriorityStrategy]] = {
    "llm": LLMPriorityStrategy,
    "trigger": TriggerBasedStrategy,
    "heuristic": HeuristicStrategy,
}


def create_priority_strategy(strategy_name: str, config: "TurnOrderConfig") -> PriorityStrategy:
    """Factory function to create a priority strategy by name."""
    if strategy_name not in STRATEGY_CLASSES:
        raise ValueError(
            f"Unknown priority strategy: {strategy_name!r}. "
            f"Available: {', '.join(STRATEGY_CLASSES.keys())}"
        )
    return STRATEGY_CLASSES[strategy_name](config)
