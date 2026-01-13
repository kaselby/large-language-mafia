"""Game state management."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from .roles import Role


class Phase(Enum):
    """Game phases."""

    SETUP = "setup"
    DAY = "day"
    NIGHT = "night"
    GAME_OVER = "game_over"


@dataclass
class Message:
    """A message in the game transcript."""

    sender: str  # Player name or "System"
    content: str
    phase: Phase
    day_number: int
    timestamp: datetime = field(default_factory=datetime.now)
    message_type: str = "public"  # "public", "mafia_chat", "system"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "sender": self.sender,
            "content": self.content,
            "phase": self.phase.value,
            "day_number": self.day_number,
            "timestamp": self.timestamp.isoformat(),
            "message_type": self.message_type,
            "metadata": self.metadata,
        }


@dataclass
class PlayerState:
    """State of a single player."""

    name: str
    model: str
    role: Role
    alive: bool = True
    activity_score: float = 0.0  # For turn order priority system

    # Cop results (only relevant for cop role)
    investigation_results: dict[str, str] = field(default_factory=dict)

    # Doctor state
    last_protected: Optional[str] = None  # Can't protect same person twice in a row

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "name": self.name,
            "model": self.model,
            "role": self.role.value,
            "alive": self.alive,
            "activity_score": self.activity_score,
        }


@dataclass
class GameState:
    """Complete game state."""

    players: list[PlayerState]
    phase: Phase = Phase.SETUP
    day_number: int = 0
    message_history: list[Message] = field(default_factory=list)
    votes: dict[str, str] = field(default_factory=dict)  # voter -> target
    night_actions: dict[str, dict] = field(default_factory=dict)  # player -> action

    # Configuration
    reveal_on_death: bool = False
    max_turns_per_day: int = 50
    winner: Optional[str] = None  # "town" or "mafia" when game ends

    # Turn tracking
    turns_this_day: int = 0

    def get_player(self, name: str) -> Optional[PlayerState]:
        """Get a player by name."""
        for player in self.players:
            if player.name == name:
                return player
        return None

    def get_alive_players(self) -> list[PlayerState]:
        """Get all living players."""
        return [p for p in self.players if p.alive]

    def get_alive_player_names(self) -> list[str]:
        """Get names of all living players."""
        return [p.name for p in self.players if p.alive]

    def get_mafia_players(self) -> list[PlayerState]:
        """Get all mafia players (alive or dead)."""
        return [p for p in self.players if p.role == Role.MAFIA]

    def get_alive_mafia(self) -> list[PlayerState]:
        """Get living mafia players."""
        return [p for p in self.players if p.role == Role.MAFIA and p.alive]

    def get_alive_town(self) -> list[PlayerState]:
        """Get living town players."""
        return [p for p in self.players if p.role.alignment == "town" and p.alive]

    def count_votes(self) -> dict[str, int]:
        """Count current votes. Returns target -> vote_count."""
        counts: dict[str, int] = {}
        for target in self.votes.values():
            counts[target] = counts.get(target, 0) + 1
        return counts

    def get_majority_threshold(self) -> int:
        """Get the number of votes needed for majority."""
        alive_count = len(self.get_alive_players())
        return (alive_count // 2) + 1

    def check_majority(self) -> Optional[str]:
        """Check if any player has majority votes. Returns player name or None."""
        threshold = self.get_majority_threshold()
        for target, count in self.count_votes().items():
            if count >= threshold:
                return target
        return None

    def add_message(
        self,
        sender: str,
        content: str,
        message_type: str = "public",
        metadata: Optional[dict] = None,
    ) -> Message:
        """Add a message to the game history."""
        msg = Message(
            sender=sender,
            content=content,
            phase=self.phase,
            day_number=self.day_number,
            message_type=message_type,
            metadata=metadata or {},
        )
        self.message_history.append(msg)
        return msg

    def get_public_messages(self) -> list[Message]:
        """Get all public messages (visible to everyone)."""
        return [m for m in self.message_history if m.message_type == "public"]

    def get_mafia_messages(self) -> list[Message]:
        """Get mafia chat messages."""
        return [m for m in self.message_history if m.message_type == "mafia_chat"]

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "players": [p.to_dict() for p in self.players],
            "phase": self.phase.value,
            "day_number": self.day_number,
            "message_history": [m.to_dict() for m in self.message_history],
            "votes": self.votes,
            "reveal_on_death": self.reveal_on_death,
            "winner": self.winner,
        }
