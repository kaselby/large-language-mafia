"""Game transcript logging and export."""

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from .game.state import GameState


@dataclass
class GameTranscript:
    """Complete transcript of a game for analysis."""

    game_id: str
    start_time: datetime
    end_time: Optional[datetime] = None
    winner: Optional[str] = None
    config: dict[str, Any] = field(default_factory=dict)
    players: list[dict[str, Any]] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    token_usage: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "game_id": self.game_id,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "winner": self.winner,
            "config": self.config,
            "players": self.players,
            "messages": self.messages,
            "token_usage": self.token_usage,
        }

    def save(self, path: Path | str) -> None:
        """Save transcript to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_game_state(
        cls,
        state: GameState,
        game_id: str,
        config: dict[str, Any],
        start_time: datetime,
        token_usage: Optional[dict[str, dict[str, int]]] = None,
    ) -> "GameTranscript":
        """Create a transcript from a completed game state."""
        return cls(
            game_id=game_id,
            start_time=start_time,
            end_time=datetime.now(),
            winner=state.winner,
            config=config,
            players=[
                {
                    "name": p.name,
                    "model": p.model,
                    "role": p.role.value,
                    "survived": p.alive,
                }
                for p in state.players
            ],
            messages=[m.to_dict() for m in state.message_history],
            token_usage=token_usage or {},
        )


class TranscriptLogger:
    """Real-time transcript logger with console output."""

    def __init__(
        self,
        game_id: str,
        output_dir: Optional[Path | str] = None,
        verbose: bool = True,
    ):
        """
        Initialize the transcript logger.

        Args:
            game_id: Unique identifier for this game.
            output_dir: Directory to save transcripts (None to skip saving).
            verbose: Whether to print to console.
        """
        self.game_id = game_id
        self.output_dir = Path(output_dir) if output_dir else None
        self.verbose = verbose
        self.start_time = datetime.now()
        self._log_buffer: list[str] = []

    def log(self, message: str) -> None:
        """Log a message."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        formatted = f"[{timestamp}] {message}"
        self._log_buffer.append(formatted)

        if self.verbose:
            print(message)

    def save_transcript(
        self,
        state: GameState,
        config: dict[str, Any],
        token_usage: Optional[dict[str, dict[str, int]]] = None,
    ) -> Optional[Path]:
        """
        Save the game transcript.

        Returns:
            Path to saved file, or None if output_dir not set.
        """
        if not self.output_dir:
            return None

        transcript = GameTranscript.from_game_state(
            state=state,
            game_id=self.game_id,
            config=config,
            start_time=self.start_time,
            token_usage=token_usage,
        )

        filename = f"{self.game_id}_{self.start_time.strftime('%Y%m%d_%H%M%S')}.json"
        path = self.output_dir / filename
        transcript.save(path)

        if self.verbose:
            print(f"\nTranscript saved to: {path}")

        return path
