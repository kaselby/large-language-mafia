"""Priority/turn order strategies for speaker selection.

This module provides pluggable strategies for determining which player speaks next
during the day phase. Different strategies trade off between intelligence (LLM-driven
decisions) and cost (API calls).

Strategies:
- LLMPriorityStrategy: Query every player every turn (current, expensive)
- TriggerBasedStrategy: Persistent priorities updated on game events (cheaper) [TODO]
- HeuristicStrategy: Purely deterministic based on game state (free) [TODO]
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional
import asyncio
import random
import re

from ..prompts import get_mention_filter_prompt

if TYPE_CHECKING:
    from .context import GameContext
    from .state import GameState, PlayerState
    from ..players.base import Player
    from ..config import TurnOrderConfig


class PriorityResult:
    """Result of a speaker selection with debug info."""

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
        self.annotations = annotations or []


class PriorityStrategy(ABC):
    """Abstract base class for speaker selection strategies."""

    def __init__(self, config: "TurnOrderConfig"):
        self.config = config
        # Store last selection results for debug UI
        self._last_priorities: list[PriorityResult] = []

    def get_last_priorities(self) -> list["PriorityResult"]:
        """Get priority info from the last speaker selection (for debug UI)."""
        return self._last_priorities

    @abstractmethod
    async def select_next_speaker(
        self,
        context: "GameContext",
        state: "GameState",
        players: dict[str, "Player"],
        alive_players: list["PlayerState"],
    ) -> Optional["PlayerState"]:
        """
        Select the next player to speak.

        Args:
            context: Game context with conversation history.
            state: Current game state.
            players: Dict mapping player names to Player instances.
            alive_players: List of alive PlayerState objects.

        Returns:
            The PlayerState of the next speaker, or None if all players pass.
        """
        pass

    def on_player_spoke(
        self,
        speaker: str,
        message: str,
        next_priority: Optional[float],
        state: "GameState",
    ) -> None:
        """
        Called after a player speaks.

        Strategies can override to update internal state based on:
        - The speaker's next_priority (if using structured output)
        - Mentions of other players in the message
        - Votes cast in the message
        - etc.

        Args:
            speaker: Name of the player who spoke.
            message: The message content.
            next_priority: The speaker's priority for next turn (if provided).
            state: Current game state (includes current votes, etc.).
        """
        pass

    def on_day_start(self, state: "GameState") -> None:
        """Called at the start of each day phase. Override to reset/initialize state."""
        pass

    @property
    def needs_structured_output(self) -> bool:
        """Whether this strategy needs structured output with next_priority.

        Strategies that use piggybacked priority from day responses should
        return True. The LLMPlayer will then use structured output to get
        the priority along with the message.

        Default is False (no structured output needed).
        """
        return False

    def _apply_activity_modifier(
        self,
        raw_priority: float,
        activity_score: float,
        num_alive: int,
    ) -> float:
        """Apply the activity-based modifier to a raw priority."""
        if raw_priority == 0:
            return 0.0

        decay = self.config.decay
        target_score = 1.0 / (1 - decay ** num_alive)
        raw_modifier = 1 + (target_score - activity_score) * self.config.rebalance_factor
        modifier = max(self.config.min_modifier, min(self.config.max_modifier, raw_modifier))

        noise = random.uniform(0, self.config.noise)
        return raw_priority * modifier + noise

    def _decay_activity_scores(self, alive_players: list["PlayerState"]) -> None:
        """Decay activity scores for all alive players."""
        for player in alive_players:
            player.activity_score *= self.config.decay

    def _update_speaker_activity(self, speaker: "PlayerState") -> None:
        """Update activity score after a player speaks."""
        speaker.activity_score += 1.0


class LLMPriorityStrategy(PriorityStrategy):
    """
    Query every player every turn for their speaking priority.

    This is the most intelligent but most expensive strategy - it makes
    N API calls per turn where N is the number of alive players.
    """

    async def select_next_speaker(
        self,
        context: "GameContext",
        state: "GameState",
        players: dict[str, "Player"],
        alive_players: list["PlayerState"],
    ) -> Optional["PlayerState"]:
        import asyncio

        # Decay activity scores
        self._decay_activity_scores(alive_players)

        # Collect priorities from all players in parallel
        async def get_priority(player_state: "PlayerState") -> tuple[str, float]:
            player = players[player_state.name]
            raw = await player.get_speaking_priority(context, state)
            return player_state.name, max(0, min(10, raw))

        priority_tasks = [get_priority(p) for p in alive_players]
        raw_priorities_list = await asyncio.gather(*priority_tasks)
        raw_priorities = dict(raw_priorities_list)

        # Calculate effective priorities
        priorities: dict[str, float] = {}
        for player_name, raw_priority in raw_priorities.items():
            player_state = state.get_player(player_name)
            effective = self._apply_activity_modifier(
                raw_priority,
                player_state.activity_score,
                len(alive_players),
            )
            priorities[player_name] = effective

        # Select highest priority
        if not priorities or all(p == 0 for p in priorities.values()):
            self._last_priorities = []
            return None

        speaker_name = max(priorities, key=lambda n: priorities[n])
        speaker = state.get_player(speaker_name)

        # Store priority results for debug UI
        self._last_priorities = [
            PriorityResult(
                name=name,
                raw_priority=raw_priorities[name],
                effective_priority=priorities[name],
                is_selected=(name == speaker_name),
                was_queried=True,  # LLM strategy always queries everyone
            )
            for name in priorities
        ]

        # Update activity score
        self._update_speaker_activity(speaker)

        return speaker


class TriggerBasedStrategy(PriorityStrategy):
    """
    Maintain persistent priorities that update when players speak.

    Uses next_priority from structured output to track each player's
    desired speaking urgency. Re-queries players when they're mentioned
    or voted, allowing them to respond to attention.

    This dramatically reduces API calls while maintaining some intelligence.
    """

    def __init__(self, config: "TurnOrderConfig"):
        super().__init__(config)
        # Persistent priorities per player (name -> priority 0-10)
        self._priorities: dict[str, float] = {}
        # Players that need to be re-queried before next selection (votes, refresh)
        self._pending_requery: set[str] = set()
        # Players mentioned in last message (need filtering before requery)
        self._pending_mentions: set[str] = set()
        # Last message text (for LLM filtering of mentions)
        self._last_message: str = ""
        # Track votes from last turn to detect new votes
        self._last_votes: dict[str, str] = {}
        # Track turns since each player spoke (for refresh interval)
        self._turns_since_spoke: dict[str, int] = {}
        # Whether we've initialized priorities this day
        self._initialized: bool = False
        # Track who was queried in the current selection (for debug UI)
        self._queried_this_turn: set[str] = set()

    @property
    def needs_structured_output(self) -> bool:
        """Trigger strategy needs next_priority piggybacked on responses."""
        return True

    def on_day_start(self, state: "GameState") -> None:
        """Reset state for new day - priorities will be queried on first selection."""
        self._priorities.clear()
        self._pending_requery.clear()
        self._pending_mentions.clear()
        self._last_message = ""
        self._last_votes.clear()
        self._turns_since_spoke.clear()
        self._initialized = False
        self._queried_this_turn.clear()

    def on_player_spoke(
        self,
        speaker: str,
        message: str,
        next_priority: Optional[float],
        state: "GameState",
    ) -> None:
        """Update priorities based on speaker's message.

        - Updates speaker's priority from next_priority (if provided)
        - Resets speaker's silence counter
        - Detects mentions of other players -> stores for filtered re-query
        - Detects new votes -> queues vote targets for re-query (always)
        """
        # Update speaker's priority if they provided one
        if next_priority is not None:
            self._priorities[speaker] = max(0, min(10, next_priority))

        # Reset speaker's silence counter
        self._turns_since_spoke[speaker] = 0

        # Store message for potential LLM filtering
        self._last_message = message

        # Detect mentions of other players in the message
        # These go to _pending_mentions for filtering, not directly to requery
        alive_names = state.get_alive_player_names()
        self._pending_mentions.clear()  # Clear previous mentions
        for name in alive_names:
            if name != speaker and self._is_mentioned(name, message):
                self._pending_mentions.add(name)

        # Detect new votes - queue vote targets for re-query (always, no filtering)
        current_votes = dict(state.votes)
        for voter, target in current_votes.items():
            if voter == speaker:
                # Speaker just voted - check if this is new or changed
                old_target = self._last_votes.get(voter)
                if target != old_target and target in alive_names:
                    self._pending_requery.add(target)
                    # Remove from mentions since we're already pinging them
                    self._pending_mentions.discard(target)

        # Update vote tracking
        self._last_votes = current_votes

    def _is_mentioned(self, player_name: str, message: str) -> bool:
        """Check if a player is mentioned in a message."""
        # Word boundary match for the player name (case-insensitive)
        pattern = rf'\b{re.escape(player_name)}\b'
        return bool(re.search(pattern, message, re.IGNORECASE))

    async def _filter_mentions(
        self,
        message: str,
        mentions: set[str],
        players: dict[str, "Player"],
        max_pings: int,
    ) -> set[str]:
        """Filter mentions down to the most relevant K players using an LLM call.

        This is a behind-the-scenes call to decide which mentioned players should
        be prompted to update their speaking priority based on the message content.

        Args:
            message: The message that contained the mentions.
            mentions: Set of player names that were mentioned.
            players: Dict of player instances (to access LLM provider).
            max_pings: Maximum number of players to return.

        Returns:
            Set of up to max_pings player names that are most relevant to ping.
        """
        if not mentions or max_pings <= 0:
            return set()

        # If mentions <= max_pings, no need to filter
        if len(mentions) <= max_pings:
            return mentions

        # Get an LLM provider from one of the players
        # (All LLMPlayers share compatible providers)
        llm_player = None
        for player in players.values():
            if hasattr(player, "llm") and hasattr(player, "model"):
                llm_player = player
                break

        if llm_player is None:
            # Fallback: just take the first max_pings mentions
            return set(list(mentions)[:max_pings])

        # Build the filter prompt
        prompt = get_mention_filter_prompt(
            message=message,
            mentions=list(mentions),
            max_pings=max_pings,
        )

        try:
            response = await llm_player.llm.complete(
                messages=[{"role": "user", "content": prompt}],
                model=llm_player.model,
                temperature=0.3,  # Low temp for consistent filtering
                max_tokens=100,
            )

            # Parse the response
            content = response.content.strip().lower()
            if content == "none" or not content:
                return set()

            # Build lookup map for case-insensitive matching
            mentions_lower = {name.lower(): name for name in mentions}

            # Parse comma-separated names from response
            result = set()
            for part in content.split(","):
                parsed_name = part.strip()
                # Match against known mentions (case-insensitive, exact match)
                if parsed_name in mentions_lower:
                    result.add(mentions_lower[parsed_name])
                    if len(result) >= max_pings:
                        break

            return result

        except Exception:
            # On error, fallback to first max_pings mentions
            return set(list(mentions)[:max_pings])

    async def select_next_speaker(
        self,
        context: "GameContext",
        state: "GameState",
        players: dict[str, "Player"],
        alive_players: list["PlayerState"],
    ) -> Optional["PlayerState"]:
        """Select next speaker based on cached priorities.

        On first call of the day, queries all players for initial priorities.
        On subsequent calls, only re-queries players with pending triggers
        or those who have been silent for REFRESH_INTERVAL turns.
        """
        # Clear queried tracking for this turn
        self._queried_this_turn.clear()

        # Decay activity scores
        self._decay_activity_scores(alive_players)

        alive_names = {p.name for p in alive_players}

        # Initialize priorities on first call of the day
        if not self._initialized:
            await self._initialize_priorities(context, state, players, alive_players)
            self._initialized = True
        else:
            # Increment silence counters and check for refresh
            for name in alive_names:
                self._turns_since_spoke[name] = self._turns_since_spoke.get(name, 0) + 1
                if self._turns_since_spoke[name] >= self.config.refresh_interval:
                    self._pending_requery.add(name)
                    self._turns_since_spoke[name] = 0  # Reset after queuing

            # Filter pending mentions before adding to requery
            if self._pending_mentions and self.config.max_mention_pings > 0:
                alive_mentions = self._pending_mentions & alive_names
                if len(alive_mentions) <= self.config.max_mention_pings:
                    # Few enough mentions - ping all
                    filtered_mentions = alive_mentions
                elif self.config.use_llm_mention_filter:
                    # Too many mentions - use LLM to filter
                    filtered_mentions = await self._filter_mentions(
                        message=self._last_message,
                        mentions=alive_mentions,
                        players=players,
                        max_pings=self.config.max_mention_pings,
                    )
                else:
                    # Too many mentions - randomly select
                    filtered_mentions = set(random.sample(
                        list(alive_mentions),
                        self.config.max_mention_pings,
                    ))
                self._pending_requery.update(filtered_mentions)
                self._pending_mentions.clear()

            # Re-query players with pending triggers
            await self._requery_triggered_players(context, state, players, alive_names)

        # Track who was queried this turn
        queried_this_turn = set(self._queried_this_turn) if hasattr(self, '_queried_this_turn') else set()

        # Calculate effective priorities with activity modifier
        priorities: dict[str, float] = {}
        for player_state in alive_players:
            name = player_state.name
            raw_priority = self._priorities.get(name, 5.0)  # Default to middle priority
            effective = self._apply_activity_modifier(
                raw_priority,
                player_state.activity_score,
                len(alive_players),
            )
            priorities[name] = effective

        # Select highest priority
        if not priorities or all(p == 0 for p in priorities.values()):
            self._last_priorities = []
            return None

        speaker_name = max(priorities, key=lambda n: priorities[n])
        speaker = state.get_player(speaker_name)

        # Store priority results for debug UI
        self._last_priorities = [
            PriorityResult(
                name=name,
                raw_priority=self._priorities.get(name, 5.0),
                effective_priority=priorities[name],
                is_selected=(name == speaker_name),
                was_queried=(name in queried_this_turn),
            )
            for name in priorities
        ]

        # Update activity score
        self._update_speaker_activity(speaker)

        return speaker

    async def _initialize_priorities(
        self,
        context: "GameContext",
        state: "GameState",
        players: dict[str, "Player"],
        alive_players: list["PlayerState"],
    ) -> None:
        """Query all alive players for their initial priorities."""
        async def get_priority(player_state: "PlayerState") -> tuple[str, float]:
            player = players[player_state.name]
            raw = await player.get_speaking_priority(context, state)
            return player_state.name, max(0, min(10, raw))

        priority_tasks = [get_priority(p) for p in alive_players]
        results = await asyncio.gather(*priority_tasks)

        for name, priority in results:
            self._priorities[name] = priority
            self._queried_this_turn.add(name)

    async def _requery_triggered_players(
        self,
        context: "GameContext",
        state: "GameState",
        players: dict[str, "Player"],
        alive_names: set[str],
    ) -> None:
        """Re-query players that have pending triggers."""
        # Only re-query alive players
        to_requery = self._pending_requery & alive_names
        self._pending_requery.clear()

        if not to_requery:
            return

        async def get_priority(name: str) -> tuple[str, float]:
            player = players[name]
            raw = await player.get_speaking_priority(context, state)
            return name, max(0, min(10, raw))

        priority_tasks = [get_priority(name) for name in to_requery]
        results = await asyncio.gather(*priority_tasks)

        for name, priority in results:
            self._priorities[name] = priority
            self._queried_this_turn.add(name)


class HeuristicStrategy(PriorityStrategy):
    """
    Attention-based priority with minimal LLM calls.

    Uses deterministic attention scores based on game events, then queries
    only the top K players for their actual priority. This provides a good
    balance between intelligence and cost.

    Attention score = base_priority + vote_boost + mention_boost + silence_pressure

    LLM calls are made only:
    - At day start (initial priorities for all players)
    - For top K players each turn (to get actual priority)
    - Players can also set next_priority when they speak (no extra call)
    """

    # Tunable parameters (could be moved to config if needed)
    TOP_K = 3  # Number of top players to query each turn
    VOTE_BOOST = 2.0  # Boost per vote received
    MENTION_BOOST = 1.5  # Boost when mentioned
    SILENCE_PRESSURE = 0.5  # Boost per turn since last spoke

    def __init__(self, config: "TurnOrderConfig"):
        super().__init__(config)
        # Base priorities from LLM queries (name -> priority 0-10)
        self._base_priorities: dict[str, float] = {}
        # Attention boosts (reset when player speaks)
        self._vote_boosts: dict[str, float] = {}
        self._mention_boosts: dict[str, float] = {}
        # Track turns since each player spoke
        self._turns_since_spoke: dict[str, int] = {}
        # Track votes from last turn to detect changes
        self._last_votes: dict[str, str] = {}
        # Whether we've initialized this day
        self._initialized: bool = False

    @property
    def needs_structured_output(self) -> bool:
        """Heuristic strategy uses next_priority from responses."""
        return True

    def on_day_start(self, state: "GameState") -> None:
        """Reset state for new day."""
        self._base_priorities.clear()
        self._vote_boosts.clear()
        self._mention_boosts.clear()
        self._turns_since_spoke.clear()
        self._last_votes.clear()
        self._initialized = False

    def on_player_spoke(
        self,
        speaker: str,
        message: str,
        next_priority: Optional[float],
        state: "GameState",
    ) -> None:
        """Update state after a player speaks.

        - Updates speaker's base priority from next_priority
        - Resets speaker's boosts (they addressed the attention)
        - Resets speaker's turns_since_spoke
        - Detects mentions and adds boosts to mentioned players
        """
        # Update speaker's base priority if provided
        if next_priority is not None:
            self._base_priorities[speaker] = max(0, min(10, next_priority))

        # Speaker addressed attention - reset their boosts
        self._vote_boosts[speaker] = 0.0
        self._mention_boosts[speaker] = 0.0
        self._turns_since_spoke[speaker] = 0

        # Detect mentions of other players
        alive_names = state.get_alive_player_names()
        for name in alive_names:
            if name != speaker and self._is_mentioned(name, message):
                self._mention_boosts[name] = self._mention_boosts.get(name, 0.0) + self.MENTION_BOOST

    def _is_mentioned(self, player_name: str, message: str) -> bool:
        """Check if a player is mentioned in a message."""
        pattern = rf'\b{re.escape(player_name)}\b'
        return bool(re.search(pattern, message, re.IGNORECASE))

    def _calculate_attention_score(self, name: str, state: "GameState") -> float:
        """Calculate attention score for a player."""
        base = self._base_priorities.get(name, 5.0)

        # Vote boost: count current votes against this player
        votes_received = sum(1 for target in state.votes.values() if target == name)
        vote_boost = votes_received * self.VOTE_BOOST

        mention_boost = self._mention_boosts.get(name, 0.0)

        turns_silent = self._turns_since_spoke.get(name, 0)
        silence_pressure = turns_silent * self.SILENCE_PRESSURE

        return base + vote_boost + mention_boost + silence_pressure

    async def select_next_speaker(
        self,
        context: "GameContext",
        state: "GameState",
        players: dict[str, "Player"],
        alive_players: list["PlayerState"],
    ) -> Optional["PlayerState"]:
        """Select next speaker using attention scores and top-K queries.

        1. Initialize base priorities on first call (queries all players)
        2. Calculate attention scores for all players
        3. Query top K players for actual priority
        4. Apply activity modifier and select highest
        """
        # Decay activity scores
        self._decay_activity_scores(alive_players)

        # Increment turns_since_spoke for all alive players
        for p in alive_players:
            self._turns_since_spoke[p.name] = self._turns_since_spoke.get(p.name, 0) + 1

        # Initialize on first call of day
        if not self._initialized:
            await self._initialize_priorities(context, state, players, alive_players)
            self._initialized = True

        # Calculate attention scores
        attention_scores: dict[str, float] = {}
        for p in alive_players:
            attention_scores[p.name] = self._calculate_attention_score(p.name, state)

        # Get top K players by attention score
        sorted_players = sorted(attention_scores.keys(), key=lambda n: attention_scores[n], reverse=True)
        top_k_names = sorted_players[:self.TOP_K]

        # Query top K for actual priorities
        queried_priorities = await self._query_priorities(context, state, players, top_k_names)

        # Calculate effective priorities with activity modifier
        priorities: dict[str, float] = {}
        for player_state in alive_players:
            name = player_state.name
            if name in queried_priorities:
                # Use queried priority for top K
                raw_priority = queried_priorities[name]
            else:
                # Use attention score as proxy for others (won't win anyway)
                raw_priority = attention_scores[name]

            effective = self._apply_activity_modifier(
                raw_priority,
                player_state.activity_score,
                len(alive_players),
            )
            priorities[name] = effective

        # Select highest priority
        if not priorities or all(p == 0 for p in priorities.values()):
            self._last_priorities = []
            return None

        speaker_name = max(priorities, key=lambda n: priorities[n])
        speaker = state.get_player(speaker_name)

        # Store priority results for debug UI
        self._last_priorities = [
            PriorityResult(
                name=name,
                raw_priority=queried_priorities.get(name, attention_scores[name]),
                effective_priority=priorities[name],
                is_selected=(name == speaker_name),
                was_queried=(name in queried_priorities),
                annotations=[f"attn:{attention_scores[name]:.1f}"] if name not in queried_priorities else [],
            )
            for name in priorities
        ]

        # Update activity score
        self._update_speaker_activity(speaker)

        return speaker

    async def _initialize_priorities(
        self,
        context: "GameContext",
        state: "GameState",
        players: dict[str, "Player"],
        alive_players: list["PlayerState"],
    ) -> None:
        """Query all players for initial base priorities."""
        async def get_priority(player_state: "PlayerState") -> tuple[str, float]:
            player = players[player_state.name]
            raw = await player.get_speaking_priority(context, state)
            return player_state.name, max(0, min(10, raw))

        priority_tasks = [get_priority(p) for p in alive_players]
        results = await asyncio.gather(*priority_tasks)

        for name, priority in results:
            self._base_priorities[name] = priority
            self._turns_since_spoke[name] = 0

    async def _query_priorities(
        self,
        context: "GameContext",
        state: "GameState",
        players: dict[str, "Player"],
        names: list[str],
    ) -> dict[str, float]:
        """Query specific players for their priorities."""
        if not names:
            return {}

        async def get_priority(name: str) -> tuple[str, float]:
            player = players[name]
            raw = await player.get_speaking_priority(context, state)
            return name, max(0, min(10, raw))

        priority_tasks = [get_priority(name) for name in names]
        results = await asyncio.gather(*priority_tasks)

        return {name: priority for name, priority in results}


# Strategy registry
STRATEGY_CLASSES: dict[str, type[PriorityStrategy]] = {
    "llm": LLMPriorityStrategy,
    "trigger": TriggerBasedStrategy,
    "heuristic": HeuristicStrategy,
}


def create_priority_strategy(strategy_name: str, config: "TurnOrderConfig") -> PriorityStrategy:
    """Factory function to create a priority strategy by name."""
    if strategy_name not in STRATEGY_CLASSES:
        raise ValueError(
            f"Unknown priority strategy: {strategy_name!r}. "
            f"Available: {', '.join(STRATEGY_CLASSES.keys())}"
        )
    return STRATEGY_CLASSES[strategy_name](config)
