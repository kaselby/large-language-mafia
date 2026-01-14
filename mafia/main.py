"""Main entry point for running mafia games."""

import argparse
import asyncio
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load .env file from current directory or parents
load_dotenv()

from lmnr import observe

from .config import GameConfig
from .game.engine import GameEngine
from .game.state import GameState, Phase
from .llm.openrouter import OpenRouterProvider
from .players.llm_player import LLMPlayer
from .transcript import TranscriptLogger
from .ui.app import MafiaApp


def _init_laminar_if_enabled(config: GameConfig) -> bool:
    """Initialize Laminar tracing if enabled in config and API key is present.

    Returns True if Laminar was initialized, False otherwise.
    """
    if not config.laminar_tracing:
        return False

    api_key = os.environ.get("LMNR_PROJECT_API_KEY")
    if not api_key:
        return False

    from lmnr import Laminar
    Laminar.initialize()
    return True


class GameRunner:
    """Runs a mafia game with UI integration."""

    def __init__(
        self,
        config: GameConfig,
        app: Optional[MafiaApp] = None,
        output_dir: Optional[Path] = None,
    ):
        self.config = config
        self.app = app
        self.output_dir = output_dir
        self.game_id = str(uuid.uuid4())[:8]
        self.engine: Optional[GameEngine] = None
        self._current_phase: Optional[Phase] = None
        self._current_night_section: Optional[str] = None  # "cop", "doctor", "mafia", or None

    def _update_cost_display(self) -> None:
        """Update the cost tracker in the UI."""
        if not self.app or not self.engine:
            return

        total_input = 0
        total_output = 0
        total_billed_cost = 0.0
        total_estimated_cost = 0.0
        for player in self.engine.players.values():
            if isinstance(player, LLMPlayer):
                total_input += player.total_input_tokens
                total_output += player.total_output_tokens
                total_billed_cost += player.total_cost_usd_actual
                total_estimated_cost += player.total_cost_usd_estimated

        self.app.call_from_thread(
            self.app.update_cost,
            total_input,
            total_output,
            total_billed_cost,
            total_estimated_cost,
        )

    def _ui_allows_hidden_info(self) -> bool:
        """Return whether the UI should show hidden information (roles, mafia chat, debug)."""
        return self.config.ui_mode in ("observer", "debug")

    def _on_priority_update(self, priorities: list) -> None:
        """Handle priority update from engine (for debug UI)."""
        if not self.app or self.config.ui_mode != "debug":
            return

        # Import here to avoid circular imports
        from .ui.app import PriorityInfo

        # Convert PriorityResult to PriorityInfo for the UI
        priority_infos = [
            PriorityInfo(
                name=p.name,
                raw_priority=p.raw_priority,
                effective_priority=p.effective_priority,
                is_selected=p.is_selected,
                was_queried=p.was_queried,
                annotations=p.annotations,
            )
            for p in priorities
        ]

        self.app.call_from_thread(self.app.update_priorities, priority_infos)

    def _on_pause(self) -> bool:
        """
        Handle an interactive pause in TUI mode.

        Returns True to continue, False to abort.
        """
        if not self.app:
            return True

        # Auto-pause for review and wait for user to resume or quit.
        self.app.call_from_thread(self.app.set_paused, True)
        self.app.call_from_thread(
            self.app.log_system,
            "Paused for review. Press 'p' (or SPACE) to continue, 'q' to quit.",
            "yellow",
        )

        return self.app.wait_for_continue_or_quit(timeout=0.25)

    def _on_message(self, message: str) -> None:
        """Handle a message from the game engine."""
        if not self.app:
            print(message)
            return

        # Update cost tracker on every message
        self._update_cost_display()

        # Wait if paused (blocks until unpaused)
        while not self.app.wait_if_paused(timeout=0.5):
            pass  # Keep waiting while paused

        # Detect phase changes
        if message.startswith("\n=== Day"):
            self._current_night_section = None  # Reset night section tracking
            match = re.search(r"Day (\d+)", message)
            if match:
                self.app.call_from_thread(
                    self.app.log_phase_header, "Day", int(match.group(1))
                )
                if self.engine and self.engine.state:
                    self.app.call_from_thread(
                        self.app.update_game_state, self.engine.state
                    )
            return
        elif message.startswith("\n=== Night"):
            match = re.search(r"Night (\d+)", message)
            if match:
                self.app.call_from_thread(
                    self.app.log_phase_header, "Night", int(match.group(1))
                )
                if self.engine and self.engine.state:
                    self.app.call_from_thread(
                        self.app.update_game_state, self.engine.state
                    )
            return
        elif message.startswith("\n=== Game Over"):
            return  # Handled separately

        # Detect night section headers and track current section
        if message.strip() in ("[Cop]", "[Doctor]", "[Mafia Chat]", "[Night Actions]"):
            section_map = {
                "[Cop]": "cop",
                "[Doctor]": "doctor",
                "[Mafia Chat]": "mafia",
                "[Night Actions]": None,  # End of chat sections
            }
            self._current_night_section = section_map.get(message.strip())

            # Hide power role sections in blind mode
            if message.strip() in ("[Cop]", "[Doctor]") and not self._ui_allows_hidden_info():
                return
            # Hide mafia chat header in blind mode
            if message.strip() == "[Mafia Chat]" and not self._ui_allows_hidden_info():
                return

        # Hide content in power role / mafia sections in blind mode
        if self._current_night_section in ("cop", "doctor", "mafia") and not self._ui_allows_hidden_info():
            if message.startswith("  ["):  # Indented chat message
                return

        # Detect player messages (day phase)
        player_match = re.match(r"\n\[(\w+)\]: (.+)", message, re.DOTALL)
        if player_match:
            player_name, content = player_match.groups()
            self.app.call_from_thread(
                self.app.log_player_message, player_name, content.strip()
            )
            return

        # Detect indented chat messages (night phase - cop/doctor/mafia)
        night_chat_match = re.match(r"  \[(\w+)\]: (.+)", message, re.DOTALL)
        if night_chat_match and self._current_night_section:
            player_name, content = night_chat_match.groups()
            if self._current_night_section == "mafia":
                self.app.call_from_thread(
                    self.app.log_player_message, player_name, content.strip(), True
                )
            else:
                # Cop or doctor reasoning
                self.app.call_from_thread(
                    self.app.log_player_message,
                    player_name,
                    content.strip(),
                    False,
                    self._current_night_section,
                )
            return

        # Detect votes
        vote_match = re.match(r"  -> (\w+) votes for (\w+)", message)
        if vote_match:
            voter, target = vote_match.groups()
            self.app.call_from_thread(
                self.app.log_message, f"[dim]  → {voter} votes for {target}[/]"
            )
            # Update state to reflect new vote immediately
            if self.engine and self.engine.state:
                self.app.call_from_thread(
                    self.app.update_game_state, self.engine.state
                )
            return

        # System/other messages
        if message.strip():
            self.app.call_from_thread(self.app.log_message, message)

    @observe(name="mafia_game")
    async def run(self, resume_path: Optional[Path] = None) -> str:
        """Run the game."""
        if not self.config.openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY not set")

        logger = TranscriptLogger(
            game_id=self.game_id,
            output_dir=self.output_dir,
            verbose=self.app is None,
        )

        async with OpenRouterProvider(self.config.openrouter_api_key) as llm:
            # Create players
            players = []
            for i in range(self.config.num_players):
                player = LLMPlayer(
                    llm=llm,
                    model=self.config.get_model_for_player_index(i),
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                    strategic_level=self.config.strategic_level,
                    reveal_on_death=self.config.reveal_on_death,
                    open_setup=self.config.open_setup,
                    role_counts=self.config.role_counts,
                    priority_strategy=self.config.turn_order.strategy,
                )
                players.append(player)

            # Create engine with our message handler
            self.engine = GameEngine(
                self.config,
                on_message=self._on_message,
                on_pause=self._on_pause,
                on_priority_update=self._on_priority_update,
            )

            is_resuming = resume_path and resume_path.exists()

            if is_resuming:
                # Resume from checkpoint
                self.engine.load_checkpoint(str(resume_path), players)
                self._on_message(f"Resumed from checkpoint: {resume_path}")
                self._current_phase = self.engine.state.phase
            else:
                self.engine.setup_game(players, game_id=self.game_id)

                # Initialize state for new game
                self.engine.state.phase = Phase.DAY
                self.engine.state.day_number = 1
                self._current_phase = Phase.DAY

                # Initialize context
                self.engine.context.start_day(1)
                alive_list = ", ".join(self.engine.state.get_alive_player_names())
                self.engine.context.add_day(f"Alive players: {alive_list}")
                self.engine.context.add_day(
                    f"Day 1 begins. There are {len(self.engine.state.get_alive_players())} players alive."
                )

                self.engine.state.add_message(
                    "System",
                    f"Day 1 begins. {len(self.engine.state.get_alive_players())} players alive.",
                    message_type="system",
                )

            # Show role assignments in UI
            if self.app:
                status = "Resumed" if is_resuming else "Starting"
                phase_info = f"{self.engine.state.phase.value.title()} {self.engine.state.day_number}"
                self.app.call_from_thread(
                    self.app.log_system,
                    f"Game {self.game_id} {status.lower()} ({phase_info}) with {self.config.num_players} players",
                )
                self.app.call_from_thread(
                    self.app.log_system,
                    f"Model: {self.config.default_model}",
                )
                if self._ui_allows_hidden_info():
                    self.app.call_from_thread(self.app.log_message, "")
                    self.app.call_from_thread(
                        self.app.log_message, "[dim]Role assignments (hidden from players):[/]"
                    )
                    for p in self.engine.state.players:
                        role_color = "red" if p.role.value == "mafia" else "green"
                        status_icon = "●" if p.alive else "○"
                        self.app.call_from_thread(
                            self.app.log_message,
                            f"[dim]  {status_icon} {p.name}: [{role_color}]{p.role.value}[/][/]",
                        )
                    self.app.call_from_thread(self.app.log_message, "")

                # Initial state update
                self.app.call_from_thread(
                    self.app.update_game_state, self.engine.state
                )

                # Show phase header
                self.app.call_from_thread(
                    self.app.log_phase_header,
                    self.engine.state.phase.value.title(),
                    self.engine.state.day_number,
                )

            while self.engine.state.phase != Phase.GAME_OVER:
                self._current_phase = self.engine.state.phase

                if self.engine.state.phase == Phase.DAY:
                    await self.engine._run_day_phase()
                elif self.engine.state.phase == Phase.NIGHT:
                    await self.engine._run_night_phase()

                # Update UI state after each phase
                if self.app:
                    self.app.call_from_thread(
                        self.app.update_game_state, self.engine.state
                    )
                    self._update_cost_display()

                # Check win condition
                from .game.actions import check_win_condition

                winner = check_win_condition(self.engine.state)
                if winner:
                    self.engine.state.phase = Phase.GAME_OVER
                    self.engine.state.winner = winner

            # Game over
            if self.app:
                self.app.call_from_thread(self.app.set_winner, self.engine.state.winner)
                self.app.call_from_thread(
                    self.app.update_game_state, self.engine.state
                )

            # Collect token usage
            token_usage = {}
            for name, player in self.engine.players.items():
                if isinstance(player, LLMPlayer):
                    token_usage[name] = {
                        "input": player.total_input_tokens,
                        "output": player.total_output_tokens,
                        "cached": player.total_cached_tokens,
                        "cost_usd_billed": player.total_cost_usd_actual,
                        "cost_usd_estimated": player.total_cost_usd_estimated,
                    }

            total_input = sum(t["input"] for t in token_usage.values())
            total_output = sum(t["output"] for t in token_usage.values())
            total_billed_cost = sum(t.get("cost_usd_billed", 0.0) for t in token_usage.values())
            total_estimated_cost = sum(t.get("cost_usd_estimated", 0.0) for t in token_usage.values())

            if self.app:
                self.app.call_from_thread(self.app.log_message, "")
                self.app.call_from_thread(
                    self.app.log_system,
                    f"Token usage: {total_input:,} input + {total_output:,} output = {total_input + total_output:,} total",
                )
                if total_billed_cost > 0 or total_estimated_cost > 0:
                    from .llm.pricing import format_cost

                    billed_str = format_cost(total_billed_cost)
                    if total_estimated_cost > 0:
                        est_str = format_cost(total_estimated_cost)
                        self.app.call_from_thread(
                            self.app.log_system,
                            f"Cost: {billed_str} billed + {est_str} estimated (missing billed cost on some calls)",
                        )
                    else:
                        self.app.call_from_thread(
                            self.app.log_system,
                            f"Cost: {billed_str} billed",
                        )

            # Save transcript
            config_dict = {
                "num_players": self.config.num_players,
                "role_counts": self.config.role_counts,
                "default_model": self.config.default_model,
                "reveal_on_death": self.config.reveal_on_death,
                "max_turns_per_day": self.config.max_turns_per_day,
            }
            path = logger.save_transcript(self.engine.state, config_dict, token_usage)

            if self.app and path:
                self.app.call_from_thread(
                    self.app.log_system, f"Transcript saved: {path}"
                )

            return self.engine.state.winner


class MafiaGameApp(MafiaApp):
    """Extended app that runs the game."""

    def __init__(
        self,
        config: GameConfig,
        output_dir: Optional[Path] = None,
        resume_path: Optional[Path] = None,
    ):
        super().__init__(ui_mode=config.ui_mode, show_models=config.show_models)
        self.config = config
        self.output_dir = output_dir
        self.resume_path = resume_path
        self._runner: Optional[GameRunner] = None

    def on_mount(self) -> None:
        """Start the game when app mounts."""
        super().on_mount()
        self._runner = GameRunner(
            config=self.config,
            app=self,
            output_dir=self.output_dir,
        )
        # thread=True runs the async function in a thread pool,
        # which is required for call_from_thread to work
        self.run_worker(self._run_game, exclusive=True, thread=True)

    async def _run_game(self) -> None:
        """Run the game in a worker thread."""
        try:
            await self._runner.run(resume_path=self.resume_path)
        except Exception as e:
            self.call_from_thread(self.log_system, f"Error: {e}", "red")
            raise


async def run_game_headless(
    config: GameConfig,
    output_dir: Optional[Path] = None,
    resume_path: Optional[Path] = None,
) -> str:
    """Run a game without UI (for scripting/testing)."""
    runner = GameRunner(config=config, output_dir=output_dir)
    return await runner.run(resume_path=resume_path)


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Run an LLM Mafia game",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  mafia --config game.yaml              # Use config file
  mafia --interactive                   # Interactive mode with defaults
  mafia --players 5 --mafia 1           # Quick 5-player game

Config file (game.yaml) example:
  players: 9
  roles:
    mafia: 2
    cop: true
    doctor: true
  models:
    - "anthropic/claude-3.5-sonnet"
    - "openai/gpt-4o"
    - "deepseek/deepseek-chat"
  interactive: true
""",
    )
    parser.add_argument(
        "--config", "-c",
        type=Path,
        default=None,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="LLM model (overrides config file)",
    )
    parser.add_argument(
        "--players",
        type=int,
        default=None,
        help="Number of players (overrides config file)",
    )
    parser.add_argument(
        "--mafia",
        type=int,
        default=None,
        help="Number of mafia (overrides config file)",
    )
    parser.add_argument(
        "--no-cop",
        action="store_true",
        help="Disable cop role",
    )
    parser.add_argument(
        "--no-doctor",
        action="store_true",
        help="Disable doctor role",
    )
    parser.add_argument(
        "--reveal-on-death",
        action="store_true",
        help="Reveal role when player dies",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Maximum turns per day phase",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save transcripts",
    )
    parser.add_argument(
        "--no-ui",
        action="store_true",
        help="Run without TUI (headless mode)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Pause after each day for user confirmation",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory to save checkpoints (enables auto-save after each day)",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume from a checkpoint file",
    )
    parser.add_argument(
        "--laminar",
        action="store_true",
        help="Enable Laminar tracing (requires LMNR_PROJECT_API_KEY env var)",
    )

    args = parser.parse_args()

    # Load config from file or use defaults
    # Check for config file: explicit arg > default_config.yaml > built-in defaults
    config_path = args.config
    if config_path is None:
        default_config = Path("default_config.yaml")
        if default_config.exists():
            config_path = default_config

    if config_path and config_path.exists():
        config = GameConfig.from_yaml(config_path)
    else:
        # Build default config
        num_players = args.players or 9
        mafia_count = args.mafia or 2
        cop_count = 0 if args.no_cop else 1
        doctor_count = 0 if args.no_doctor else 1
        villager_count = num_players - mafia_count - cop_count - doctor_count

        if villager_count < 1:
            parser.error("Not enough players for the specified roles")

        role_counts = {"mafia": mafia_count, "villager": villager_count}
        if cop_count:
            role_counts["cop"] = 1
        if doctor_count:
            role_counts["doctor"] = 1

        config = GameConfig(
            num_players=num_players,
            role_counts=role_counts,
            default_model=args.model or "deepseek/deepseek-chat",
            max_turns_per_day=args.max_turns or 50,
        )

    # CLI overrides for config file settings
    if args.model:
        config.default_model = args.model
        config.models = []  # Clear models list, use default for all
    if args.reveal_on_death:
        config.reveal_on_death = True
    if args.interactive:
        config.interactive = True
    if args.checkpoint_dir:
        config.checkpoint_dir = str(args.checkpoint_dir)
    if args.output_dir:
        config.output_dir = str(args.output_dir)
    if args.max_turns:
        config.max_turns_per_day = args.max_turns
    if args.laminar:
        config.laminar_tracing = True

    # Initialize Laminar tracing if enabled
    _init_laminar_if_enabled(config)

    output_dir = Path(config.output_dir)

    if args.no_ui:
        # Headless mode
        winner = asyncio.run(run_game_headless(config, output_dir, args.resume))
        print(f"\n{'='*40}")
        print(f"GAME OVER: {winner.upper()} WINS!")
        print(f"{'='*40}")
    else:
        # TUI mode
        app = MafiaGameApp(
            config=config,
            output_dir=output_dir,
            resume_path=args.resume,
        )
        app.run()


if __name__ == "__main__":
    main()
