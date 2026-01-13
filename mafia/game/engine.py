"""Main game engine - orchestrates the game loop."""

import random
from typing import TYPE_CHECKING, Callable, Optional

from ..config import GameConfig
from .actions import (
    ActionType,
    apply_unvote,
    apply_vote,
    check_win_condition,
    execute_lynch,
    get_valid_targets,
    resolve_night_actions,
)
from .context import GameContext
from .roles import Role, RoleConfig
from .state import GameState, Message, Phase, PlayerState

if TYPE_CHECKING:
    from ..players.base import Player


# Player name pool
PLAYER_NAMES = [
    "Alice", "Bob", "Charlie", "Diana", "Eve",
    "Frank", "Grace", "Henry", "Ivy", "Jack",
    "Kate", "Leo", "Maya", "Noah", "Olivia",
]


class GameEngine:
    """Orchestrates a mafia game."""

    def __init__(
        self,
        config: GameConfig,
        on_message: Optional[Callable[[str], None]] = None,
        on_pause: Optional[Callable[[], bool]] = None,
    ):
        """
        Initialize the game engine.

        Args:
            config: Game configuration.
            on_message: Callback for real-time message output.
            on_pause: Callback for interactive pause. Should return True to continue, False to quit.
                     If None and interactive=True, uses console input().
        """
        self.config = config
        self.on_message = on_message or (lambda x: None)
        self.on_pause = on_pause
        self.state: Optional[GameState] = None
        self.context: GameContext = GameContext()
        self.players: dict[str, "Player"] = {}  # name -> Player instance
        self._game_id: Optional[str] = None

    def log(self, message: str) -> None:
        """Log a message to the output callback."""
        self.on_message(message)

    def setup_game(self, player_instances: list["Player"], game_id: Optional[str] = None) -> GameState:
        """
        Set up a new game with the given player instances.

        Args:
            player_instances: List of Player objects to participate.

        Returns:
            The initialized GameState.
        """
        if len(player_instances) != self.config.num_players:
            raise ValueError(
                f"Expected {self.config.num_players} players, got {len(player_instances)}"
            )

        # Set game ID for checkpoints
        if game_id:
            self._game_id = game_id
        else:
            import uuid
            self._game_id = str(uuid.uuid4())[:8]

        # Assign names
        names = random.sample(PLAYER_NAMES, len(player_instances))

        # Create role list and shuffle
        roles: list[Role] = []
        for role_name, count in self.config.role_counts.items():
            role = Role(role_name.lower())
            roles.extend([role] * count)
        random.shuffle(roles)

        # Create player states
        player_states = []
        for i, (player, name, role) in enumerate(zip(player_instances, names, roles)):
            model = self.config.get_model_for_player_index(i)
            ps = PlayerState(name=name, model=model, role=role)
            player_states.append(ps)

            # Register player instance
            player.name = name
            player.role = role
            self.players[name] = player

        # Create game state
        self.state = GameState(
            players=player_states,
            phase=Phase.SETUP,
            reveal_on_death=self.config.reveal_on_death,
            max_turns_per_day=self.config.max_turns_per_day,
        )

        # Inform mafia of each other
        mafia_names = [p.name for p in self.state.get_mafia_players()]
        for name in mafia_names:
            self.players[name].set_mafia_partners(
                [n for n in mafia_names if n != name]
            )

        self.log(f"Game initialized with {len(player_states)} players")
        return self.state

    def save_checkpoint(self, path: str) -> None:
        """Save game state to a checkpoint file."""
        import json
        from pathlib import Path

        checkpoint = {
            "state": self.state.to_dict(),
            "context": self.context.to_dict(),
            "player_data": {
                name: {
                    "investigation_results": p.investigation_results,
                    "mafia_partners": p.mafia_partners,
                }
                for name, p in self.players.items()
            },
        }

        Path(path).write_text(json.dumps(checkpoint, indent=2, default=str))
        self.log(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path: str, player_instances: list["Player"]) -> None:
        """Load game state from a checkpoint file."""
        import json
        from pathlib import Path

        data = json.loads(Path(path).read_text())

        # Restore context
        self.context = GameContext.from_dict(data["context"])

        # Restore state (need to rebuild PlayerState objects)
        state_data = data["state"]
        player_states = []
        for p_data in state_data["players"]:
            ps = PlayerState(
                name=p_data["name"],
                model=p_data["model"],
                role=Role(p_data["role"]),
                alive=p_data["alive"],
                activity_score=p_data.get("activity_score", 0.0),
            )
            player_states.append(ps)

        self.state = GameState(
            players=player_states,
            phase=Phase(state_data["phase"]),
            day_number=state_data["day_number"],
            votes=state_data.get("votes", {}),
            reveal_on_death=state_data.get("reveal_on_death", False),
            winner=state_data.get("winner"),
        )

        # Restore message history
        for m_data in state_data.get("message_history", []):
            from datetime import datetime
            msg = Message(
                sender=m_data["sender"],
                content=m_data["content"],
                phase=Phase(m_data["phase"]),
                day_number=m_data["day_number"],
                timestamp=datetime.fromisoformat(m_data["timestamp"]),
                message_type=m_data.get("message_type", "public"),
                metadata=m_data.get("metadata", {}),
            )
            self.state.message_history.append(msg)

        # Register player instances
        for i, ps in enumerate(player_states):
            player = player_instances[i]
            player.name = ps.name
            player.role = ps.role
            self.players[ps.name] = player

            # Restore player-specific data
            p_extra = data["player_data"].get(ps.name, {})
            player.investigation_results = p_extra.get("investigation_results", {})
            player.mafia_partners = p_extra.get("mafia_partners", [])

        self.log(f"Checkpoint loaded from {path}")

    async def run_game(self) -> str:
        """
        Run the full game loop.

        Returns:
            The winner ("town" or "mafia").
        """
        if self.state is None:
            raise RuntimeError("Game not set up. Call setup_game first.")

        self.state.phase = Phase.DAY
        self.state.day_number = 1

        # Initialize context for day 1
        self.context.start_day(1)
        alive_list = ", ".join(self.state.get_alive_player_names())
        self.context.add_day(f"Alive players: {alive_list}")
        self.context.add_day(f"Day 1 begins. There are {len(self.state.get_alive_players())} players alive.")

        self.state.add_message(
            "System",
            f"Day 1 begins. There are {len(self.state.get_alive_players())} players alive.",
            message_type="system",
        )
        self.log(f"\n=== Day 1 ===")

        while self.state.phase != Phase.GAME_OVER:
            if self.state.phase == Phase.DAY:
                await self._run_day_phase()
            elif self.state.phase == Phase.NIGHT:
                await self._run_night_phase()

            # Check win condition
            winner = check_win_condition(self.state)
            if winner:
                self.state.phase = Phase.GAME_OVER
                self.state.winner = winner
                self.log(f"\n=== Game Over: {winner.upper()} wins! ===")
                self.state.add_message(
                    "System",
                    f"Game Over! {winner.title()} wins!",
                    message_type="system",
                )

        return self.state.winner

    async def _run_day_phase(self) -> None:
        """Run a single day phase."""
        self.state.votes.clear()
        self.state.turns_this_day = 0
        self.state.max_turns_per_day = self.config.get_max_turns_for_day(self.state.day_number)

        alive_players = self.state.get_alive_players()

        while self.state.turns_this_day < self.state.max_turns_per_day:
            # Select next speaker using priority system
            speaker = await self._select_next_speaker(alive_players)

            if speaker is None:
                # Everyone passed
                self.log("All players passed.")
                break

            # Get the player's response
            player_instance = self.players[speaker.name]
            response = await player_instance.get_day_response(self.context, self.state)

            # Update activity score
            self._update_activity_scores(speaker)

            # Add message to context and history
            self.context.add_day(f"[{speaker.name}]: {response.message}")
            self.state.add_message(speaker.name, response.message)
            self.log(f"\n[{speaker.name}]: {response.message}")

            # Process vote if included
            if response.vote:
                if response.vote == "unvote":
                    # Handle unvote
                    if apply_unvote(self.state, speaker.name):
                        self.context.add_day(f"  >> {speaker.name} unvotes")
                        self.log(f"  -> {speaker.name} unvotes")
                elif apply_vote(self.state, speaker.name, response.vote):
                    self.context.add_day(f"  >> {speaker.name} votes for {response.vote}")
                    self.log(f"  -> {speaker.name} votes for {response.vote}")

                    # Check for majority
                    majority_target = self.state.check_majority()
                    if majority_target and self.config.majority_required:
                        self.log(f"\nMajority reached on {majority_target}!")
                        role_reveal = execute_lynch(self.state, majority_target)
                        if role_reveal:
                            self.log(f"{majority_target} was {role_reveal}.")
                            lynch_msg = f"{majority_target} has been lynched. They were {role_reveal}."
                        else:
                            lynch_msg = f"{majority_target} has been lynched."

                        self.context.add_day(lynch_msg)
                        self.state.add_message("System", lynch_msg, message_type="system")

                        # Check win condition immediately after lynch
                        winner = check_win_condition(self.state)
                        if winner:
                            self.state.phase = Phase.GAME_OVER
                            self.state.winner = winner
                            return

                        if not await self._maybe_pause():
                            return
                        self._transition_to_night()
                        return

            self.state.turns_this_day += 1

        # Day ended without majority - no lynch
        self.log("\nDay ended without majority. No lynch.")
        self.context.add_day("Day ended without a lynch.")
        self.state.add_message(
            "System",
            "Day ended without a lynch.",
            message_type="system",
        )
        if not await self._maybe_pause():
            return
        self._transition_to_night()

    async def _run_night_phase(self) -> None:
        """Run a single night phase."""
        self.state.night_actions.clear()
        self.log(f"\n=== Night {self.state.day_number} ===")

        # Start night context
        self.context.start_night(self.state.day_number)

        alive_players = self.state.get_alive_players()

        # Collect night actions from power roles (without logging yet)
        mafia_players = self.state.get_alive_mafia()
        mafia_killer = mafia_players[0] if mafia_players else None
        use_mafia_chat = self.config.mafia_night_chat and len(mafia_players) >= 2

        for player in alive_players:
            if player.role == Role.MAFIA:
                # Single mafia collects action here; multiple mafia use chat voting
                if not use_mafia_chat and player == mafia_killer:
                    await self._collect_night_action(player)
            elif player.role.has_night_action:
                await self._collect_night_action(player)

        # Log reasoning sections for power roles (observer/debug mode)
        # Skip mafia if using chat (chat shows reasoning inline)
        if self.config.ui_mode in ("observer", "debug"):
            self._log_power_role_reasoning(skip_mafia=use_mafia_chat)

        # Mafia chat phase with kill voting (multiple mafia only)
        mafia_kill_target: Optional[str] = None
        if use_mafia_chat:
            mafia_kill_target = await self._run_mafia_chat()

            # Store chat result as the mafia kill action
            if mafia_kill_target and mafia_killer:
                self.state.night_actions[mafia_killer.name] = {
                    "action_type": ActionType.MAFIA_KILL.value,
                    "target": mafia_kill_target,
                    "reasoning": None,  # Reasoning was in the chat
                }

        # Log night actions summary
        self._log_night_actions_summary()

        # Resolve night actions
        result = resolve_night_actions(self.state)

        # Announce results - these go in next day's public block
        # (Night results are revealed at start of day)
        if result.killed:
            killed_player = self.state.get_player(result.killed)
            if self.state.reveal_on_death:
                kill_msg = f"{result.killed} was killed during the night. They were {killed_player.role.value}."
            else:
                kill_msg = f"{result.killed} was killed during the night."
            self.log(f"\n{kill_msg}")
            self.state.add_message("System", kill_msg, message_type="system")
            # This will be added to next day's context in _transition_to_day
            self._night_result_msg = kill_msg
        else:
            kill_msg = "No one was killed during the night."
            self.log(f"\n{kill_msg}")
            self.state.add_message("System", kill_msg, message_type="system")
            self._night_result_msg = kill_msg

        # Add cop investigation result to cop's private night block
        if result.cop_result:
            target, alignment = result.cop_result
            for player in alive_players:
                if player.role == Role.COP:
                    cop_msg = f"Your investigation result: {target} is {alignment.upper()}."
                    self.context.add_night(player.name, cop_msg)
                    self.players[player.name].receive_investigation_result(target, alignment)

        # Add doctor feedback if they saved someone
        if result.protected and result.killed is None:
            # Doctor's target was attacked but saved
            for player in alive_players:
                if player.role == Role.DOCTOR:
                    doc_msg = f"Your protection was successful - you saved someone tonight."
                    self.context.add_night(player.name, doc_msg)

        # Check win condition after night kill
        winner = check_win_condition(self.state)
        if winner:
            self.state.phase = Phase.GAME_OVER
            self.state.winner = winner
            return

        self._transition_to_day()

    async def _run_mafia_chat(self) -> Optional[str]:
        """Run the mafia night chat phase with kill voting.

        Returns:
            The kill target name, "nokill" for no kill, or None if no majority reached.
        """
        mafia_players = self.state.get_alive_mafia()
        if not mafia_players:
            return None

        godfather = mafia_players[0].name

        # Get valid kill targets (non-mafia alive players)
        valid_targets = [
            p.name for p in self.state.get_alive_players()
            if p.role != Role.MAFIA
        ]

        # Single mafia - no chat, just get kill decision
        if len(mafia_players) == 1:
            return None  # Will fall through to normal night action collection

        self.log("\n[Mafia Chat]")
        self.context.add_mafia("[Mafia Night Chat]")

        # Track kill votes: player_name -> target (or "nokill")
        kill_votes: dict[str, str] = {}
        majority_needed = len(mafia_players) // 2 + 1

        # Round-robin chat until majority reached or max rounds
        max_rounds = 5
        for round_num in range(max_rounds):
            for player in mafia_players:
                player_instance = self.players[player.name]
                response = await player_instance.get_mafia_chat_response(
                    self.context, self.state, godfather, valid_targets
                )

                if response and response.message:
                    self.context.add_mafia(f"[{player.name}]: {response.message}")
                    self.state.add_message(
                        player.name,
                        response.message,
                        message_type="mafia_chat",
                    )
                    self.log(f"  [{player.name}]: {response.message}")

                    # Track vote if present
                    if response.kill_vote:
                        kill_votes[player.name] = response.kill_vote
                        self.log(f"    >> {player.name} votes: {response.kill_vote}")

                        # Check for majority
                        vote_counts: dict[str, int] = {}
                        for target in kill_votes.values():
                            vote_counts[target] = vote_counts.get(target, 0) + 1

                        for target, count in vote_counts.items():
                            if count >= majority_needed:
                                self.log(f"  [Majority reached: {target}]")
                                return target if target != "nokill" else None

        # No majority reached - godfather breaks tie
        if kill_votes:
            vote_counts: dict[str, int] = {}
            for target in kill_votes.values():
                vote_counts[target] = vote_counts.get(target, 0) + 1

            # Find max votes
            max_votes = max(vote_counts.values())
            tied_targets = [t for t, c in vote_counts.items() if c == max_votes]

            if len(tied_targets) == 1:
                result = tied_targets[0]
            else:
                # Godfather's vote breaks tie, or first tied if godfather didn't vote
                if godfather in kill_votes and kill_votes[godfather] in tied_targets:
                    result = kill_votes[godfather]
                else:
                    result = tied_targets[0]

            self.log(f"  [Godfather decides: {result}]")
            return result if result != "nokill" else None

        return None

    async def _collect_night_action(self, player: PlayerState) -> None:
        """Collect a night action from a player (no logging - done separately)."""
        player_instance = self.players[player.name]

        if player.role == Role.MAFIA:
            action_type = ActionType.MAFIA_KILL
        elif player.role == Role.COP:
            action_type = ActionType.COP_INVESTIGATE
        elif player.role == Role.DOCTOR:
            action_type = ActionType.DOCTOR_PROTECT
        else:
            return

        valid_targets = get_valid_targets(self.state, player, action_type)
        if not valid_targets:
            return

        response = await player_instance.get_night_action(
            self.context, self.state, action_type, valid_targets
        )

        if response and response.target in valid_targets:
            self.state.night_actions[player.name] = {
                "action_type": action_type.value,
                "target": response.target,
                "reasoning": response.reasoning,
            }

    def _log_power_role_reasoning(self, skip_mafia: bool = False) -> None:
        """Log reasoning sections for power roles in chat format.

        Args:
            skip_mafia: If True, skip mafia reasoning (used when mafia chat handles it).
        """
        roles_to_log = (Role.COP, Role.DOCTOR) if skip_mafia else (Role.COP, Role.DOCTOR, Role.MAFIA)

        for role in roles_to_log:
            role_reasoning = []
            for player_name, action_data in self.state.night_actions.items():
                player = self.state.get_player(player_name)
                if player and player.role == role and action_data.get("reasoning"):
                    role_reasoning.append((player_name, action_data["reasoning"]))

            if role_reasoning:
                # Use "Mafia Chat" for single mafia to match multi-mafia format
                header = "[Mafia Chat]" if role == Role.MAFIA else f"[{role.display_name}]"
                self.log(f"\n{header}")
                for player_name, reasoning in role_reasoning:
                    self.log(f"  [{player_name}]: {reasoning}")

    def _log_night_actions_summary(self) -> None:
        """Log summary of all night actions (observer/debug mode only)."""
        if not self.state.night_actions:
            return

        # Only show in observer/debug mode - reveals hidden info
        if self.config.ui_mode not in ("observer", "debug"):
            return

        self.log("\n[Night Actions]")
        for player_name, action_data in self.state.night_actions.items():
            player = self.state.get_player(player_name)
            if player:
                self.log(f"  {player_name} ({player.role.value}) -> {action_data['target']}")

    async def _select_next_speaker(
        self, alive_players: list[PlayerState]
    ) -> Optional[PlayerState]:
        """
        Select the next speaker using the activity-weighted priority system.

        Returns None if all players pass (submit priority 0).
        """
        # Decay all activity scores
        decay = self.config.turn_order.decay
        for player in alive_players:
            player.activity_score *= decay

        # Collect priority bids from all players simultaneously
        import asyncio

        async def get_priority(player: PlayerState) -> tuple[str, float]:
            player_instance = self.players[player.name]
            raw = await player_instance.get_speaking_priority(self.context, self.state)
            return player.name, max(0, min(10, raw))

        priority_tasks = [get_priority(p) for p in alive_players]
        raw_priorities = await asyncio.gather(*priority_tasks)

        # Calculate effective priorities with activity modifiers
        priorities: dict[str, float] = {}
        target_score = 1.0 / (1 - decay ** len(alive_players))

        for player_name, raw_priority in raw_priorities:
            if raw_priority == 0:
                priorities[player_name] = 0
                continue

            player = self.state.get_player(player_name)
            raw_modifier = 1 + (target_score - player.activity_score) * self.config.turn_order.rebalance_factor
            modifier = max(
                self.config.turn_order.min_modifier,
                min(self.config.turn_order.max_modifier, raw_modifier),
            )

            # Add noise for tie-breaking
            noise = random.uniform(0, self.config.turn_order.noise)
            effective_priority = raw_priority * modifier + noise
            priorities[player_name] = effective_priority

        # Find highest priority
        if not priorities or all(p == 0 for p in priorities.values()):
            return None

        max_priority = max(priorities.values())
        if max_priority == 0:
            return None

        # Select the player with highest effective priority
        speaker_name = max(priorities, key=lambda n: priorities[n])
        return self.state.get_player(speaker_name)

    def _update_activity_scores(self, speaker: PlayerState) -> None:
        """Update activity score after a player speaks."""
        speaker.activity_score += 1.0

    async def _maybe_pause(self) -> bool:
        """
        Pause for user input if in interactive mode. Also saves checkpoint.

        Returns:
            True to continue, False to abort the game.
        """
        if not self.config.interactive:
            return True

        # Save checkpoint if configured
        if self.config.checkpoint_dir and self._game_id:
            from pathlib import Path
            checkpoint_path = Path(self.config.checkpoint_dir) / f"{self._game_id}_day{self.state.day_number}.json"
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            self.save_checkpoint(str(checkpoint_path))

        # Use callback if provided (TUI mode)
        if self.on_pause is not None:
            self.log("\n[Paused for review. Use the TUI: 'p' to continue, 'q' to quit.]")
            if not self.on_pause():
                self.log("Game paused by user.")
                self.state.phase = Phase.GAME_OVER
                return False
            return True

        # Fallback to console input (headless mode)
        import asyncio
        self.log("\n[Press Enter to continue to night phase, or 'q' to quit]")

        loop = asyncio.get_event_loop()
        user_input = await loop.run_in_executor(None, input)

        if user_input.strip().lower() == 'q':
            self.log("Game aborted by user.")
            self.state.phase = Phase.GAME_OVER
            return False

        return True

    def _transition_to_night(self) -> None:
        """Transition from day to night phase."""
        self.state.phase = Phase.NIGHT
        # Keep final day votes visible during the night for review; votes are cleared on day start.
        self.state.add_message(
            "System",
            f"Night {self.state.day_number} begins.",
            message_type="system",
        )
        # Night context is started in _run_night_phase

    def _transition_to_day(self) -> None:
        """Transition from night to day phase."""
        self.state.day_number += 1
        self.state.phase = Phase.DAY
        self.state.turns_this_day = 0
        self.state.votes.clear()

        # Start new day context
        self.context.start_day(self.state.day_number)

        alive_count = len(self.state.get_alive_players())
        alive_list = ", ".join(self.state.get_alive_player_names())

        # Add night result (stored from night phase)
        if hasattr(self, "_night_result_msg"):
            self.context.add_day(self._night_result_msg)
            delattr(self, "_night_result_msg")

        self.context.add_day(f"Alive players: {alive_list}")
        self.context.add_day(f"Day {self.state.day_number} begins. {alive_count} players remain.")

        self.log(f"\n=== Day {self.state.day_number} ===")
        self.log(f"{alive_count} players remain.")
        self.state.add_message(
            "System",
            f"Day {self.state.day_number} begins. {alive_count} players remain.",
            message_type="system",
        )
