"""Base player interface."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from ..game.actions import ActionType
from ..game.roles import Role

if TYPE_CHECKING:
    from ..game.context import GameContext
    from ..game.state import GameState


@dataclass
class DayResponse:
    """Response from a player during the day phase."""

    message: str
    vote: Optional[str] = None  # Player name or "no_lynch"
    next_priority: Optional[float] = None  # Priority for next turn (0-10), used by some strategies


@dataclass
class NightResponse:
    """Response from a player during a night action."""

    target: Optional[str]  # Target player name
    reasoning: Optional[str] = None  # LLM reasoning (for models that support it)


@dataclass
class MafiaChatResponse:
    """Response from a mafia player during night chat."""

    message: Optional[str]  # Chat message content
    kill_vote: Optional[str] = None  # Target name or "nokill"


class Player(ABC):
    """Abstract base class for a mafia player."""

    def __init__(self):
        self.name: Optional[str] = None
        self.role: Optional[Role] = None
        self.mafia_partners: list[str] = []
        self.investigation_results: dict[str, str] = {}

    def set_mafia_partners(self, partners: list[str]) -> None:
        """Set the names of mafia partners (called at game start for mafia)."""
        self.mafia_partners = partners

    def receive_investigation_result(self, target: str, alignment: str) -> None:
        """Receive a cop investigation result."""
        self.investigation_results[target] = alignment

    @abstractmethod
    async def get_speaking_priority(
        self, context: "GameContext", state: "GameState"
    ) -> float:
        """
        Get this player's priority to speak next (0-10).

        0 = pass (don't want to speak)
        10 = highest urgency

        Args:
            context: Game context with player-specific view.
            state: Current game state.

        Returns:
            Priority score from 0-10.
        """
        pass

    @abstractmethod
    async def get_day_response(
        self,
        context: "GameContext",
        state: "GameState",
        use_structured_output: bool = False,
    ) -> DayResponse:
        """
        Get the player's response during the day phase.

        Args:
            context: Game context with player-specific view.
            state: Current game state.
            use_structured_output: If True, use structured output to get next_priority
                                   piggybacked on the response (reduces API calls).

        Returns:
            DayResponse with message, optional vote, and optional next_priority.
        """
        pass

    @abstractmethod
    async def get_night_action(
        self,
        context: "GameContext",
        state: "GameState",
        action_type: ActionType,
        valid_targets: list[str],
    ) -> Optional[NightResponse]:
        """
        Get the player's night action target.

        Args:
            context: Game context with player-specific view.
            state: Current game state.
            action_type: The type of action (kill, investigate, protect).
            valid_targets: List of valid target names.

        Returns:
            NightResponse with target and optional reasoning, or None to skip action.
        """
        pass

    @abstractmethod
    async def get_mafia_chat_response(
        self, context: "GameContext", state: "GameState", godfather: str, valid_targets: list[str]
    ) -> Optional[MafiaChatResponse]:
        """
        Get the player's message during mafia night chat.

        Args:
            context: Game context with player-specific view.
            state: Current game state.
            godfather: Name of the mafia member who breaks ties.
            valid_targets: List of valid kill targets (non-mafia players).

        Returns:
            MafiaChatResponse with message and optional kill vote, or None to skip.
        """
        pass
