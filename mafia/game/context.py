"""Game context management for player-specific views."""

from dataclasses import dataclass, field
from typing import Optional

from .roles import Role
from .state import Phase


@dataclass
class GameContext:
    """
    Manages game context with player-specific views.

    Day blocks are public (everyone sees the same content).
    Night blocks are private (per-player or per-group like mafia).
    """

    # Day blocks: day_number -> content string
    day_blocks: dict[int, list[str]] = field(default_factory=dict)

    # Night blocks: night_number -> {player_or_group -> content lines}
    night_blocks: dict[int, dict[str, list[str]]] = field(default_factory=dict)

    # Track current phase for appending
    current_phase: Phase = Phase.SETUP
    current_number: int = 0

    def start_day(self, day_number: int) -> None:
        """Begin a new day phase."""
        self.current_phase = Phase.DAY
        self.current_number = day_number
        if day_number not in self.day_blocks:
            self.day_blocks[day_number] = []

    def start_night(self, night_number: int) -> None:
        """Begin a new night phase."""
        self.current_phase = Phase.NIGHT
        self.current_number = night_number
        if night_number not in self.night_blocks:
            self.night_blocks[night_number] = {}

    def add_day(self, content: str, day_number: Optional[int] = None) -> None:
        """Add content to a day block (visible to everyone)."""
        day = day_number or self.current_number
        if day not in self.day_blocks:
            self.day_blocks[day] = []
        self.day_blocks[day].append(content)

    def add_night(self, recipient: str, content: str, night_number: Optional[int] = None) -> None:
        """
        Add content to a night block for a specific recipient.

        Args:
            recipient: Player name or "mafia" for shared mafia content.
            content: The content to add.
            night_number: Night number (defaults to current).
        """
        night = night_number or self.current_number
        if night not in self.night_blocks:
            self.night_blocks[night] = {}
        if recipient not in self.night_blocks[night]:
            self.night_blocks[night][recipient] = []
        self.night_blocks[night][recipient].append(content)

    def add_mafia(self, content: str, night_number: Optional[int] = None) -> None:
        """Shorthand for adding content visible to all mafia."""
        self.add_night("mafia", content, night_number)

    def render_for(
        self,
        player_name: str,
        role: Role,
        up_to_day: Optional[int] = None,
        include_current_phase: bool = True,
    ) -> str:
        """
        Render the full context for a specific player.

        Args:
            player_name: The player to render for.
            role: The player's role (affects what night content they see).
            up_to_day: Render up to this day (defaults to current).
            include_current_phase: Whether to include the current phase's content.

        Returns:
            Formatted context string.
        """
        up_to_day = up_to_day or self.current_number
        parts = []

        for day_num in range(1, up_to_day + 1):
            # Add day block
            if day_num in self.day_blocks:
                day_content = self.day_blocks[day_num]
                if day_content:
                    parts.append(f"=== Day {day_num} ===\n" + "\n".join(day_content))

            # Add night block (player-specific view)
            # Skip if we're in day phase and this is the current day's night (hasn't happened yet)
            if day_num in self.night_blocks:
                night_content = self._get_night_content(day_num, player_name, role)
                if night_content:
                    parts.append(f"=== Night {day_num} ===\n" + "\n".join(night_content))

        return "\n\n".join(parts)

    def _get_night_content(self, night_number: int, player_name: str, role: Role) -> list[str]:
        """Get night content visible to a specific player."""
        if night_number not in self.night_blocks:
            return []

        night = self.night_blocks[night_number]
        content = []

        # Mafia see shared mafia content
        if role == Role.MAFIA and "mafia" in night:
            content.extend(night["mafia"])

        # Player sees their personal content
        if player_name in night:
            content.extend(night[player_name])

        return content

    def get_day_summary(self, day_number: int) -> str:
        """Get just the day block content."""
        if day_number not in self.day_blocks:
            return ""
        return "\n".join(self.day_blocks[day_number])

    def to_dict(self) -> dict:
        """Serialize context for checkpointing."""
        return {
            "day_blocks": self.day_blocks,
            "night_blocks": self.night_blocks,
            "current_phase": self.current_phase.value,
            "current_number": self.current_number,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GameContext":
        """Restore context from checkpoint."""
        ctx = cls()
        ctx.day_blocks = data["day_blocks"]
        ctx.night_blocks = data["night_blocks"]
        ctx.current_phase = Phase(data["current_phase"])
        ctx.current_number = data["current_number"]
        return ctx
