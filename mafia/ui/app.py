"""Textual TUI for mafia games."""

import asyncio
import threading

from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Footer, Header, RichLog, Static
from textual.binding import Binding
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ..game.state import GameState, Phase
from ..llm.pricing import format_cost


# Priority data structure for UI updates
class PriorityInfo:
    """Priority information for a single player."""
    def __init__(
        self,
        name: str,
        raw_priority: float,
        effective_priority: float,
        is_selected: bool = False,
        was_queried: bool = False,
        annotations: list[str] | None = None,
    ):
        self.name = name
        self.raw_priority = raw_priority
        self.effective_priority = effective_priority
        self.is_selected = is_selected
        self.was_queried = was_queried
        self.annotations = annotations or []  # e.g., ["+2 votes", "queried"]


class CostTracker(Static):
    """Widget showing running cost."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._input_tokens = 0
        self._output_tokens = 0
        self._billed_cost = 0.0
        self._estimated_cost = 0.0

    def update_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        billed_cost: float,
        estimated_cost: float = 0.0,
    ) -> None:
        """Update with new totals."""
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens
        self._billed_cost = billed_cost
        self._estimated_cost = estimated_cost
        self.refresh()

    def render(self) -> Panel:
        """Render the cost display."""
        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column("Label")
        table.add_column("Value", justify="right")

        table.add_row("Input", f"{self._input_tokens:,}")
        table.add_row("Output", f"{self._output_tokens:,}")
        table.add_row("", "")
        table.add_row(
            Text("Billed", style="bold"),
            Text(format_cost(self._billed_cost), style="bold green")
        )
        if self._estimated_cost > 0:
            table.add_row(
                Text("Est. (missing)", style="dim"),
                Text(format_cost(self._estimated_cost), style="dim"),
            )

        return Panel(table, title="Tokens")


class PlayerList(Static):
    """Widget showing player status with inline vote tracking."""

    def __init__(self, show_models: bool = False, **kwargs):
        super().__init__(**kwargs)
        self._game_state: GameState | None = None
        self._show_models = show_models

    def update_state(self, state: GameState) -> None:
        """Update with new game state."""
        self._game_state = state
        self.refresh()

    def render(self) -> Panel:
        """Render the player list with inline voters."""
        from ..llm.pricing import get_model_display_name

        if not self._game_state:
            return Panel("Waiting for game...", title="Players")

        # Build voter lookup: target -> list of voters
        voters_for: dict[str, list[str]] = {}
        for voter, target in self._game_state.votes.items():
            if target not in voters_for:
                voters_for[target] = []
            voters_for[target].append(voter)

        # Count votes
        vote_counts = self._game_state.count_votes()

        # Build output as Text for flexible multi-line formatting
        output = Text()

        for i, player in enumerate(self._game_state.players):
            if i > 0:
                output.append("\n")

            # Status indicator
            if player.alive:
                output.append("● ", style="green")
            else:
                output.append("○ ", style="dim red")

            # Player name
            name_style = "dim strike" if not player.alive else ""
            output.append(player.name, style=name_style)

            # Vote count (if any)
            votes = vote_counts.get(player.name, 0)
            if votes > 0:
                output.append(f" ({votes})", style="yellow")

            # Model name right-aligned (if enabled)
            if self._show_models:
                model_name = get_model_display_name(player.model)
                # Calculate left part length: "● " (2) + name + " (N)" if votes
                left_len = 2 + len(player.name) + (len(f" ({votes})") if votes > 0 else 0)
                # Pad to align model names (assuming ~28 char usable width)
                padding = max(1, 28 - left_len - len(model_name))
                output.append(" " * padding + model_name, style="dim")

            # Show voters on indented line below (only if has votes)
            if player.name in voters_for and voters_for[player.name]:
                voter_names = ", ".join(sorted(voters_for[player.name]))
                output.append(f"\n  ← {voter_names}", style="dim")

        # Also show no_lynch votes if any
        if "no_lynch" in voters_for:
            no_lynch_count = len(voters_for["no_lynch"])
            voter_names = ", ".join(sorted(voters_for["no_lynch"]))
            output.append(f"\n\n⊘ no_lynch ({no_lynch_count})", style="dim yellow")
            output.append(f"\n  ← {voter_names}", style="dim")

        # Phase info
        phase_text = f"{self._game_state.phase.value.upper()} {self._game_state.day_number}"
        alive = len(self._game_state.get_alive_players())

        subtitle = f"{alive} alive"
        if self._game_state.phase == Phase.DAY:
            majority = self._game_state.get_majority_threshold()
            subtitle = f"{alive} alive | {majority} to lynch"

        return Panel(output, title=f"[bold]{phase_text}[/]", subtitle=subtitle)


class PriorityPanel(Static):
    """Debug panel showing speaking priorities (visible only in debug mode)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._priorities: list[PriorityInfo] = []

    def update_priorities(self, priorities: list[PriorityInfo]) -> None:
        """Update with new priority data."""
        self._priorities = priorities
        self.refresh()

    def render(self) -> Panel:
        """Render the priority debug panel."""
        if not self._priorities:
            return Panel("No priority data", title="Priorities")

        output = Text()
        # Sort by effective priority descending
        sorted_priorities = sorted(
            self._priorities, key=lambda x: -x.effective_priority
        )

        for i, p in enumerate(sorted_priorities):
            if i > 0:
                output.append("\n")

            # Selection indicator
            if p.is_selected:
                output.append("> ", style="bold green")
            else:
                output.append("  ")

            # Player name (fixed width for alignment)
            output.append(f"{p.name:<10}")

            # Raw -> Effective priority
            output.append(f" {p.raw_priority:>4.1f}", style="dim")
            output.append(" → ")
            output.append(f"{p.effective_priority:>4.1f}", style="bold")

            # Query indicator
            if p.was_queried:
                output.append(" [Q]", style="cyan")

            # Any annotations
            if p.annotations:
                output.append(f" ({', '.join(p.annotations)})", style="dim")

        return Panel(output, title="Priorities")


class MafiaApp(App):
    """Textual app for mafia game display."""

    CSS = """
    #main-container {
        layout: horizontal;
    }

    #log-container {
        width: 3fr;
        height: 100%;
    }

    #sidebar {
        width: 1fr;
        min-width: 24;
        max-width: 36;
    }

    #game-log {
        height: 100%;
        border: solid green;
    }

    #player-list {
        height: 2fr;
    }

    #priority-panel {
        height: 1fr;
        max-height: 12;
    }

    #cost-tracker {
        height: 8;
    }

    .phase-day {
        border: solid yellow;
    }

    .phase-night {
        border: solid blue;
    }
    """

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("p", "toggle_pause", "Pause"),
        Binding("space", "toggle_pause", "Pause", show=False),
        Binding("pageup", "scroll_up", "Page Up", show=False),
        Binding("pagedown", "scroll_down", "Page Down", show=False),
        Binding("home", "scroll_home", "Home", show=False),
        Binding("end", "scroll_end", "End", show=False),
    ]

    def __init__(self, ui_mode: str = "observer", show_models: bool = False, **kwargs):
        super().__init__(**kwargs)
        self._game_state: GameState | None = None
        self._auto_scroll = True
        self._paused = False
        self._pause_event = threading.Event()
        self._pause_event.set()  # Start unpaused
        self._quit_event = threading.Event()
        self._ui_mode = ui_mode
        self._show_models = show_models

    def compose(self) -> ComposeResult:
        """Compose the UI."""
        yield Header(show_clock=True)
        with Horizontal(id="main-container"):
            with Vertical(id="log-container"):
                yield RichLog(id="game-log", highlight=True, markup=True, wrap=True)
            with Vertical(id="sidebar"):
                yield PlayerList(id="player-list", show_models=self._show_models)
                if self._ui_mode == "debug":
                    yield PriorityPanel(id="priority-panel")
                yield CostTracker(id="cost-tracker")
        yield Footer()

    def on_mount(self) -> None:
        """Handle mount event."""
        self.title = "LLM Mafia"
        self.sub_title = "Waiting for game..."

    def log_message(self, message: str) -> None:
        """Add a message to the game log."""
        log = self.query_one("#game-log", RichLog)
        log.write(message)

        if self._auto_scroll:
            log.scroll_end(animate=False)

    def log_player_message(
        self,
        player_name: str,
        message: str,
        is_mafia_chat: bool = False,
        night_role: str | None = None,
    ) -> None:
        """Add a player message with formatting.

        Args:
            player_name: The player's name.
            message: The message content.
            is_mafia_chat: Whether this is mafia night chat (red styling).
            night_role: Role for night reasoning - "cop" (blue) or "doctor" (green).
        """
        log = self.query_one("#game-log", RichLog)

        if is_mafia_chat:
            prefix = f"[red]\\[Mafia][/] [bold red]{player_name}[/]"
        elif night_role == "cop":
            prefix = f"[blue]\\[Cop][/] [bold blue]{player_name}[/]"
        elif night_role == "doctor":
            prefix = f"[green]\\[Doctor][/] [bold green]{player_name}[/]"
        else:
            prefix = f"[bold cyan]{player_name}[/]"

        log.write(f"\n{prefix}:")
        # Indent the message content
        for line in message.split("\n"):
            log.write(f"  {line}")

        if self._auto_scroll:
            log.scroll_end(animate=False)

    def log_system(self, message: str, style: str = "yellow") -> None:
        """Add a system message."""
        log = self.query_one("#game-log", RichLog)
        log.write(f"\n[{style}]>>> {message}[/]")

        if self._auto_scroll:
            log.scroll_end(animate=False)

    def log_phase_header(self, phase: str, day_number: int) -> None:
        """Add a phase header."""
        log = self.query_one("#game-log", RichLog)

        if "day" in phase.lower():
            style = "bold yellow on dark_goldenrod"
            border = "═" * 40
        else:
            style = "bold blue on dark_blue"
            border = "─" * 40

        log.write(f"\n[dim]{border}[/]")
        log.write(f"[{style}]  {phase.upper()} {day_number}  [/]")
        log.write(f"[dim]{border}[/]\n")

        if self._auto_scroll:
            log.scroll_end(animate=False)

    def update_game_state(self, state: GameState) -> None:
        """Update the game state display."""
        self._game_state = state

        # Update sidebar widgets
        self.query_one("#player-list", PlayerList).update_state(state)

        # Update subtitle
        phase = state.phase.value.upper()
        alive = len(state.get_alive_players())
        self.sub_title = f"{phase} {state.day_number} | {alive} alive"

    def update_priorities(self, priorities: list[PriorityInfo]) -> None:
        """Update the priority debug panel (only in debug mode)."""
        if self._ui_mode != "debug":
            return
        try:
            self.query_one("#priority-panel", PriorityPanel).update_priorities(priorities)
        except Exception:
            pass  # Panel not present

    def update_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        billed_cost: float,
        estimated_cost: float = 0.0,
    ) -> None:
        """Update the cost tracker."""
        self.query_one("#cost-tracker", CostTracker).update_cost(
            input_tokens, output_tokens, billed_cost, estimated_cost
        )

    def set_winner(self, winner: str) -> None:
        """Display the winner."""
        log = self.query_one("#game-log", RichLog)

        if winner == "town":
            style = "bold green"
            emoji = "🎉"
        else:
            style = "bold red"
            emoji = "💀"

        log.write(f"\n\n[{style}]{'═' * 40}[/]")
        log.write(f"[{style}]  {emoji} GAME OVER: {winner.upper()} WINS! {emoji}  [/]")
        log.write(f"[{style}]{'═' * 40}[/]\n")

        self.sub_title = f"GAME OVER - {winner.upper()} WINS"

        if self._auto_scroll:
            log.scroll_end(animate=False)

    def action_scroll_up(self) -> None:
        """Scroll up and disable auto-scroll."""
        self._auto_scroll = False
        log = self.query_one("#game-log", RichLog)
        log.scroll_page_up()

    def action_scroll_down(self) -> None:
        """Scroll down."""
        log = self.query_one("#game-log", RichLog)
        log.scroll_page_down()

    def action_scroll_home(self) -> None:
        """Scroll to top."""
        self._auto_scroll = False
        log = self.query_one("#game-log", RichLog)
        log.scroll_home()

    def action_scroll_end(self) -> None:
        """Scroll to bottom and re-enable auto-scroll."""
        self._auto_scroll = True
        log = self.query_one("#game-log", RichLog)
        log.scroll_end()

    def action_toggle_pause(self) -> None:
        """Toggle pause state."""
        self._paused = not self._paused
        if self._paused:
            self._pause_event.clear()
            self.sub_title = f"{self.sub_title} [PAUSED]" if "[PAUSED]" not in self.sub_title else self.sub_title
            self.log_system("Game paused. Press 'p' or SPACE to resume.", "yellow")
        else:
            self._pause_event.set()
            self.sub_title = self.sub_title.replace(" [PAUSED]", "")
            self.log_system("Game resumed.", "green")

    def action_quit(self) -> None:
        """Quit the app (and signal the game loop to stop)."""
        self._quit_event.set()
        # Ensure any waits unblock.
        self._pause_event.set()
        self.exit()

    def set_paused(self, paused: bool) -> None:
        """Idempotently set pause state."""
        if paused and not self._paused:
            self.action_toggle_pause()
        elif not paused and self._paused:
            self.action_toggle_pause()

    def wait_if_paused(self, timeout: float = 0.5) -> bool:
        """
        Wait if the game is paused. Call this from the game loop.

        Returns True if not paused (or resumed), False if still paused after timeout.
        """
        return self._pause_event.wait(timeout=timeout)

    def wait_for_continue_or_quit(self, timeout: float = 0.5) -> bool:
        """
        Block until unpaused (continue) or quit requested.

        Returns True to continue, False to quit.
        """
        while True:
            if self._quit_event.is_set():
                return False
            if self._pause_event.wait(timeout=timeout):
                return True

    @property
    def is_paused(self) -> bool:
        """Check if the game is currently paused."""
        return self._paused

    @property
    def quit_requested(self) -> bool:
        """Whether the user requested quit."""
        return self._quit_event.is_set()
