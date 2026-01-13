"""Message formatting templates."""

from ..game.state import GameState, Message, Phase


def format_game_state(state: GameState, for_player: str) -> str:
    """
    Format the current game state for a player's context.

    Args:
        state: The current game state.
        for_player: The name of the player receiving this context.

    Returns:
        Formatted string describing the game state.
    """
    lines = []

    # Header
    lines.append(f"=== {state.phase.value.upper()} {state.day_number} ===")
    lines.append("")

    # Player list
    alive = state.get_alive_player_names()
    dead = [p.name for p in state.players if not p.alive]

    lines.append(f"Alive players ({len(alive)}): {', '.join(alive)}")
    if dead:
        lines.append(f"Dead players: {', '.join(dead)}")
    lines.append("")

    # Current votes (during day)
    if state.phase == Phase.DAY and state.votes:
        lines.append("Current votes:")
        vote_counts = state.count_votes()
        for target, count in sorted(vote_counts.items(), key=lambda x: -x[1]):
            voters = [v for v, t in state.votes.items() if t == target]
            lines.append(f"  {target}: {count} ({', '.join(voters)})")
        lines.append(f"Majority needed: {state.get_majority_threshold()}")
        lines.append("")

    return "\n".join(lines)


def format_message(msg: Message, include_metadata: bool = False) -> str:
    """
    Format a single message for display.

    Args:
        msg: The message to format.
        include_metadata: Whether to include timestamp and metadata.

    Returns:
        Formatted message string.
    """
    prefix = ""
    if msg.message_type == "system":
        prefix = "[System] "
    elif msg.message_type == "mafia_chat":
        prefix = "[Mafia] "

    base = f"{prefix}{msg.sender}: {msg.content}"

    if include_metadata:
        base = f"[{msg.timestamp.strftime('%H:%M:%S')}] {base}"

    return base


def format_message_history(
    state: GameState,
    for_player: str,
    include_mafia_chat: bool = False,
    max_messages: int | None = None,
) -> str:
    """
    Format the message history for a player.

    Args:
        state: The current game state.
        for_player: The player receiving this history.
        include_mafia_chat: Whether to include mafia chat (only for mafia).
        max_messages: Maximum number of recent messages to include.

    Returns:
        Formatted message history.
    """
    messages = []

    for msg in state.message_history:
        # Filter mafia chat for non-mafia players
        if msg.message_type == "mafia_chat" and not include_mafia_chat:
            continue

        messages.append(format_message(msg))

    if max_messages and len(messages) > max_messages:
        messages = messages[-max_messages:]
        messages.insert(0, f"[... {len(state.message_history) - max_messages} earlier messages omitted ...]")

    return "\n".join(messages)


def format_day_context(
    state: GameState,
    for_player: str,
    is_mafia: bool = False,
) -> str:
    """
    Format the full context for a day phase response.

    Args:
        state: The current game state.
        for_player: The player receiving this context.
        is_mafia: Whether the player is mafia (affects what they see).

    Returns:
        Complete context string for LLM input.
    """
    parts = [
        format_game_state(state, for_player),
        "=== CONVERSATION ===",
        format_message_history(state, for_player, include_mafia_chat=is_mafia),
        "",
        "=== YOUR TURN ===",
        f"You are {for_player}. Respond to the discussion above.",
        "To vote, use exactly: **VOTE: PlayerName** (or **VOTE: no_lynch**)",
    ]

    return "\n".join(parts)


def format_night_context(state: GameState, for_player: str, is_mafia: bool = False) -> str:
    """
    Format game context for night action decisions.

    Args:
        state: The current game state.
        for_player: The player receiving this context.
        is_mafia: Whether the player is mafia.

    Returns:
        Context string summarizing the day's events.
    """
    parts = []

    # Current game state
    alive = state.get_alive_player_names()
    dead = [p.name for p in state.players if not p.alive]

    parts.append(f"=== Night {state.day_number} ===")
    parts.append(f"Alive players: {', '.join(alive)}")
    if dead:
        parts.append(f"Dead players: {', '.join(dead)}")
    parts.append("")

    # Day's events summary
    parts.append("=== Today's Events ===")

    # Get today's messages
    today_messages = [
        m for m in state.message_history
        if m.day_number == state.day_number and m.message_type in ("public", "system")
    ]

    if today_messages:
        parts.append(format_message_history(
            state, for_player,
            include_mafia_chat=is_mafia,
            max_messages=50  # Limit context size
        ))
    else:
        parts.append("(No discussion today)")

    parts.append("")

    # Vote summary from today
    if state.votes:
        parts.append("=== Final Votes ===")
        vote_counts = state.count_votes()
        for target, count in sorted(vote_counts.items(), key=lambda x: -x[1]):
            voters = [v for v, t in state.votes.items() if t == target]
            parts.append(f"  {target}: {count} ({', '.join(voters)})")
        parts.append("")

    return "\n".join(parts)
