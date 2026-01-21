"""Game configuration."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import os

import yaml


@dataclass
class TurnOrderConfig:
    """Configuration for the activity-weighted priority turn system."""

    # Strategy: "llm" (query all players every turn), "trigger" (event-based updates),
    # "heuristic" (purely deterministic, no LLM calls)
    strategy: str = "llm"

    decay: float = 0.8  # Activity score decay per turn
    rebalance_factor: float = 0.4  # Strength of activity-based modifier
    noise: float = 1.0  # Random factor to break ties
    min_modifier: float = 0.2  # Floor for activity modifier
    max_modifier: float = 2.0  # Ceiling for activity modifier

    # Trigger strategy: re-query after N turns of silence
    refresh_interval: int = 5

    # Trigger strategy: max mentions to ping without filtering
    # If a message mentions more than this many players, filter down to K.
    # Set to 0 to disable mention pings entirely.
    max_mention_pings: int = 3

    # Whether to use LLM to filter mentions (True) or randomly select (False)
    # LLM filtering is smarter but adds latency
    use_llm_mention_filter: bool = True


@dataclass
class GameConfig:
    """Configuration for a mafia game."""

    # Players
    num_players: int = 9

    # Role distribution (role_name -> count)
    # Default: 2 mafia, 1 cop, 1 doctor, 5 villagers
    role_counts: dict[str, int] = field(
        default_factory=lambda: {
            "mafia": 2,
            "cop": 1,
            "doctor": 1,
            "villager": 5,
        }
    )

    # Models - list of models to assign to players by index
    # If fewer models than players, cycles through the list
    # If empty/None, uses default_model for all
    models: list[str] = field(default_factory=list)
    default_model: str = "deepseek/deepseek-chat"

    # LLM generation settings (applies to all LLM players)
    temperature: float = 0.7
    max_tokens: int = 512  # "post length" for day responses (also used for mafia night chat)

    # Day phase
    max_turns_per_day: int = 50
    max_turns_day_1: int | None = None  # If set, overrides max_turns_per_day for D1
    majority_required: bool = True

    # Mechanics
    reveal_on_death: bool = False  # Show alignment when player dies
    mafia_night_chat: bool = True  # Allow mafia to discuss at night
    open_setup: bool = True  # Whether players know the role distribution

    # Strategy level: "low" (basic), "medium" (competitive framing), "high" (full competitive)
    strategic_level: str = "medium"

    # Turn order
    turn_order: TurnOrderConfig = field(default_factory=TurnOrderConfig)

    # API
    openrouter_api_key: Optional[str] = None

    # Interactive mode - pause after each day for user confirmation
    interactive: bool = False

    # UI visibility mode (applies to TUI output)
    # - "blind": do not show any hidden info (roles, mafia chat, debug)
    # - "observer": show role assignments (current default behavior)
    # - "debug": show roles + hidden channels + extra debug info (e.g., priority bids)
    ui_mode: str = "observer"

    # Show model names in player list
    show_models: bool = False

    # Checkpoint directory for saving game state
    checkpoint_dir: Optional[str] = None

    # Output directory for transcripts
    output_dir: str = "transcripts"

    # Laminar observability (requires LMNR_PROJECT_API_KEY in env)
    laminar_tracing: bool = False

    def __post_init__(self):
        # Load API key from environment if not provided
        if self.openrouter_api_key is None:
            self.openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")

        # Validate role counts match num_players
        total_roles = sum(self.role_counts.values())
        if total_roles != self.num_players:
            raise ValueError(
                f"Role counts ({total_roles}) must equal num_players ({self.num_players})"
            )

        if not (0.0 <= self.temperature <= 2.0):
            raise ValueError("temperature must be between 0.0 and 2.0")

        if not isinstance(self.max_tokens, int) or self.max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")

        valid_ui_modes = {"blind", "observer", "debug"}
        if self.ui_mode not in valid_ui_modes:
            raise ValueError(
                f"Invalid ui_mode: {self.ui_mode!r}. Must be one of: {', '.join(sorted(valid_ui_modes))}"
            )

    def get_model_for_player_index(self, index: int) -> str:
        """Get the model to use for a player by their index."""
        if self.models:
            return self.models[index % len(self.models)]
        return self.default_model

    def get_max_turns_for_day(self, day_number: int) -> int:
        """Get the max turns limit for a specific day."""
        if day_number == 1 and self.max_turns_day_1 is not None:
            return self.max_turns_day_1
        return self.max_turns_per_day

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GameConfig":
        """Load configuration from a YAML file."""
        path = Path(path)
        with open(path) as f:
            data = yaml.safe_load(f)

        # Build role_counts from the YAML structure
        role_counts = {}
        roles_config = data.get("roles", {})

        if "mafia" in roles_config:
            role_counts["mafia"] = roles_config["mafia"]
        if roles_config.get("cop", False):
            role_counts["cop"] = 1
        if roles_config.get("doctor", False):
            role_counts["doctor"] = 1

        # Calculate villagers
        num_players = data.get("players", 9)
        special_count = sum(role_counts.values())
        role_counts["villager"] = num_players - special_count

        # Build turn order config
        turn_order_data = data.get("turn_order", {})
        turn_order = TurnOrderConfig(
            strategy=turn_order_data.get("strategy", "llm"),
            decay=turn_order_data.get("decay", 0.8),
            rebalance_factor=turn_order_data.get("rebalance_factor", 0.4),
            noise=turn_order_data.get("noise", 1.0),
            min_modifier=turn_order_data.get("min_modifier", 0.2),
            max_modifier=turn_order_data.get("max_modifier", 2.0),
            refresh_interval=turn_order_data.get("refresh_interval", 5),
            max_mention_pings=turn_order_data.get("max_mention_pings", 3),
            use_llm_mention_filter=turn_order_data.get("use_llm_mention_filter", True),
        )

        # Get models list
        models = data.get("models", [])
        if isinstance(models, str):
            models = [models]  # Single model for all

        return cls(
            num_players=num_players,
            role_counts=role_counts,
            models=models,
            default_model=data.get("default_model", "deepseek/deepseek-chat"),
            temperature=data.get("temperature", 0.7),
            max_tokens=data.get("max_tokens", 512),
            max_turns_per_day=data.get("max_turns_per_day", 50),
            max_turns_day_1=data.get("max_turns_day_1"),
            majority_required=data.get("majority_required", True),
            reveal_on_death=data.get("reveal_on_death", False),
            mafia_night_chat=data.get("mafia_night_chat", True),
            open_setup=data.get("open_setup", True),
            strategic_level=data.get("strategic_level", "medium"),
            turn_order=turn_order,
            interactive=data.get("interactive", False),
            ui_mode=data.get("ui_mode", "observer"),
            show_models=data.get("show_models", False),
            checkpoint_dir=data.get("checkpoint_dir"),
            output_dir=data.get("output_dir", "transcripts"),
            laminar_tracing=data.get("laminar_tracing", False),
        )

    def to_yaml(self, path: str | Path) -> None:
        """Save configuration to a YAML file."""
        data = {
            "players": self.num_players,
            "roles": {
                "mafia": self.role_counts.get("mafia", 2),
                "cop": self.role_counts.get("cop", 0) > 0,
                "doctor": self.role_counts.get("doctor", 0) > 0,
            },
            "models": self.models if self.models else [self.default_model],
            "default_model": self.default_model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "max_turns_per_day": self.max_turns_per_day,
            "max_turns_day_1": self.max_turns_day_1,
            "reveal_on_death": self.reveal_on_death,
            "mafia_night_chat": self.mafia_night_chat,
            "open_setup": self.open_setup,
            "strategic_level": self.strategic_level,
            "interactive": self.interactive,
            "ui_mode": self.ui_mode,
            "show_models": self.show_models,
            "checkpoint_dir": self.checkpoint_dir,
            "output_dir": self.output_dir,
            "laminar_tracing": self.laminar_tracing,
            "turn_order": {
                "strategy": self.turn_order.strategy,
                "decay": self.turn_order.decay,
                "rebalance_factor": self.turn_order.rebalance_factor,
                "noise": self.turn_order.noise,
                "refresh_interval": self.turn_order.refresh_interval,
                "max_mention_pings": self.turn_order.max_mention_pings,
                "use_llm_mention_filter": self.turn_order.use_llm_mention_filter,
            },
        }

        path = Path(path)
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)
