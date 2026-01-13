"""Role definitions for mafia game."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Role(Enum):
    """Player roles in the game."""

    VILLAGER = "villager"
    MAFIA = "mafia"
    COP = "cop"
    DOCTOR = "doctor"

    @property
    def alignment(self) -> str:
        """Return the alignment (town or mafia) for this role."""
        if self == Role.MAFIA:
            return "mafia"
        return "town"

    @property
    def has_night_action(self) -> bool:
        """Return whether this role has a night action."""
        return self in (Role.MAFIA, Role.COP, Role.DOCTOR)

    @property
    def display_name(self) -> str:
        """Return a display-friendly name."""
        return self.value.title()


@dataclass
class RoleConfig:
    """Configuration for a role in the game setup."""

    role: Role
    count: int

    @classmethod
    def from_dict(cls, role_counts: dict[str, int]) -> list["RoleConfig"]:
        """Create RoleConfig list from a role_name -> count dict."""
        configs = []
        for role_name, count in role_counts.items():
            role = Role(role_name.lower())
            configs.append(cls(role=role, count=count))
        return configs


# Role descriptions for "Your Character" section (given to player with that role)
ROLE_DESCRIPTIONS = {
    Role.VILLAGER: (
        "You are a Villager. You have no special abilities. "
        "Your goal is to identify and eliminate all mafia members through voting."
    ),
    Role.MAFIA: (
        "You are Mafia. During the night, you and your fellow mafia members "
        "choose one player to eliminate. During the day, blend in with the villagers "
        "and avoid suspicion while trying to eliminate town members through voting. "
        "You win when mafia members equal or outnumber the remaining town players."
    ),
    Role.COP: (
        "You are the Cop. Each night, you may investigate one player (not yourself) "
        "to learn their alignment (town or mafia). Use this information carefully during "
        "the day to help town identify mafia members without revealing yourself too early."
    ),
    Role.DOCTOR: (
        "You are the Doctor. Each night, you may choose one player to protect. "
        "If mafia tries to kill that player, they will survive. "
        "You cannot protect yourself, and you cannot protect the same player two nights in a row. "
        "Use your protection wisely to keep key town members alive."
    ),
}

# Short role blurbs for open setup info (shown to all players)
ROLE_BLURBS = {
    "villager": "Vanilla town, no abilities.",
    "mafia": "Factional night kill. Knows teammates.",
    "cop": "Investigates one player per night for alignment.",
    "doctor": "Protects one player per night. Cannot self-protect or repeat target consecutive nights.",
}
