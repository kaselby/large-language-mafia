"""Game actions - voting and night actions."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .roles import Role
from .state import GameState, PlayerState


class ActionType(Enum):
    """Types of night actions."""

    MAFIA_KILL = "mafia_kill"
    COP_INVESTIGATE = "cop_investigate"
    DOCTOR_PROTECT = "doctor_protect"


@dataclass
class NightAction:
    """A night action submitted by a player."""

    actor: str  # Player name
    action_type: ActionType
    target: str  # Target player name


@dataclass
class VoteAction:
    """A vote action during the day."""

    voter: str
    target: str  # Player name or "no_lynch"


@dataclass
class NightResolution:
    """Result of resolving night actions."""

    killed: Optional[str] = None  # Player who was killed (None if saved)
    protected: Optional[str] = None  # Player who was protected
    cop_result: Optional[tuple[str, str]] = None  # (target, alignment)


def resolve_night_actions(state: GameState) -> NightResolution:
    """
    Resolve all night actions and return the results.

    Resolution order:
    1. Doctor protection is applied
    2. Mafia kill is attempted (blocked if target is protected)
    3. Cop investigation result is recorded
    """
    result = NightResolution()

    # Collect actions by type
    mafia_target: Optional[str] = None
    doctor_target: Optional[str] = None
    cop_target: Optional[str] = None
    cop_player: Optional[PlayerState] = None

    for player_name, action_data in state.night_actions.items():
        player = state.get_player(player_name)
        if not player or not player.alive:
            continue

        action_type = ActionType(action_data["action_type"])
        target = action_data["target"]

        if action_type == ActionType.MAFIA_KILL:
            mafia_target = target
        elif action_type == ActionType.DOCTOR_PROTECT:
            doctor_target = target
            # Update doctor's last_protected
            player.last_protected = target
            result.protected = target
        elif action_type == ActionType.COP_INVESTIGATE:
            cop_target = target
            cop_player = player

    # Resolve mafia kill
    if mafia_target:
        target_player = state.get_player(mafia_target)
        if target_player and target_player.alive:
            if mafia_target == doctor_target:
                # Target was protected - they survive
                result.killed = None
            else:
                # Target dies
                result.killed = mafia_target
                target_player.alive = False

    # Resolve cop investigation
    if cop_target and cop_player:
        target_player = state.get_player(cop_target)
        if target_player:
            alignment = target_player.role.alignment
            result.cop_result = (cop_target, alignment)
            # Store result for the cop
            cop_player.investigation_results[cop_target] = alignment

    return result


def apply_vote(state: GameState, voter: str, target: str) -> bool:
    """
    Apply a vote from a player.

    Returns True if the vote was valid and applied.
    """
    voter_player = state.get_player(voter)
    if not voter_player or not voter_player.alive:
        return False

    # Validate target (must be alive player or "no_lynch")
    if target != "no_lynch":
        target_player = state.get_player(target)
        if not target_player or not target_player.alive:
            return False
        if target == voter:
            return False  # Can't vote for yourself

    state.votes[voter] = target
    return True


def apply_unvote(state: GameState, voter: str) -> bool:
    """
    Remove a player's vote.

    Returns True if the unvote was valid (player had a vote to remove).
    """
    voter_player = state.get_player(voter)
    if not voter_player or not voter_player.alive:
        return False

    if voter not in state.votes:
        return False

    del state.votes[voter]
    return True


def execute_lynch(state: GameState, target: str) -> Optional[str]:
    """
    Execute a lynch on the target player.

    Returns the role of the lynched player if reveal_on_death is True,
    otherwise returns None.
    """
    if target == "no_lynch":
        return None

    player = state.get_player(target)
    if not player or not player.alive:
        return None

    player.alive = False

    if state.reveal_on_death:
        return player.role.value
    return None


def check_win_condition(state: GameState) -> Optional[str]:
    """
    Check if the game has ended.

    Returns:
        "town" if town wins
        "mafia" if mafia wins
        None if game continues
    """
    alive_mafia = len(state.get_alive_mafia())
    alive_town = len(state.get_alive_town())

    if alive_mafia == 0:
        return "town"

    if alive_mafia >= alive_town:
        return "mafia"

    return None


def get_valid_targets(state: GameState, player: PlayerState, action_type: ActionType) -> list[str]:
    """Get valid targets for a player's action."""
    alive_names = state.get_alive_player_names()

    if action_type == ActionType.MAFIA_KILL:
        # Mafia can kill any non-mafia player
        return [n for n in alive_names if state.get_player(n).role != Role.MAFIA]

    elif action_type == ActionType.COP_INVESTIGATE:
        # Cop can investigate anyone except themselves
        return [n for n in alive_names if n != player.name]

    elif action_type == ActionType.DOCTOR_PROTECT:
        # Doctor can protect anyone except themselves and who they protected last night
        targets = [n for n in alive_names if n != player.name and n != player.last_protected]
        return targets

    return alive_names
