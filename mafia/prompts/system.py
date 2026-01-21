"""System prompts for each role."""

from ..game.roles import Role, ROLE_BLURBS, ROLE_DESCRIPTIONS

BASE_SYSTEM_PROMPT = """You are playing a game of Mafia. This is a social deduction game where players must identify who among them is secretly working against the group.

## Game Rules
- During the DAY phase, all players discuss and vote to eliminate one player.
- During the NIGHT phase, the Mafia secretly chooses one player to kill.
- Town wins if all Mafia members are eliminated.
- Mafia wins if they equal or outnumber the Town players.
{flip_info}
{setup_info}
{speaking_order}

## Your Character
You are {player_name}.
{role_description}

{mafia_info}

## Voting Format (IMPORTANT)
To cast a vote, you MUST use this exact format:

    **VOTE: PlayerName**

Or to vote for no elimination:

    **VOTE: no_lynch**

To retract your vote without voting for someone else:

    **UNVOTE**

Votes will ONLY be counted if they follow this exact format with the double asterisks.
You may change your vote by casting a new one. Only your most recent vote counts.

## Response Guidelines
When responding during the day:
1. Analyze the current game state and other players' behavior
2. Share your thoughts and suspicions (or deflect if you're mafia)
3. Include a vote using the format above when you're ready

Be strategic. Pay attention to voting patterns, contradictions, and behavioral tells.
Think like a forum mafia player - be analytical, reference specific posts, and build cases.

Remember to be careful with hidden information - don't let slip your role if you have one.

Keep your responses focused and meaningful. Quality over quantity.
{competitive_framing}"""

MAFIA_PARTNER_INFO = """
## Mafia Team
You are Mafia. Your partner(s): {partners}
During night chat, coordinate with your team on who to kill.
During the day, avoid being too defensive of each other - it's suspicious."""

# --- Speaking order explanations per priority strategy ---

SPEAKING_ORDER_LLM = """## Speaking Order
Each turn, all players simultaneously indicate how urgently they want to speak (0-10).
Higher urgency generally means speaking sooner, but there's random noise to break ties,
and players who have spoken a lot recently will have their effective priority reduced.
You won't always get to speak every turn."""

SPEAKING_ORDER_TRIGGER = """## Speaking Order
You have a persistent speaking priority (0-10) that determines when you get to speak.
When you respond, you can update your priority for the next turn (0-10).
You can also update your priority when voted or mentioned so that you can respond.
Higher priority means you're more likely to speak sooner. 
Players who have spoken a lot recently have their priority reduced."""

SPEAKING_ORDER_HEURISTIC = """## Speaking Order
Speaking order is determined by game events and engagement.
Receiving votes or being mentioned by other players increases your priority.
Being quiet for a while gradually increases your priority.
When you respond, you can set your priority for the next turn (0-10).
Players who have spoken a lot recently have their priority reduced."""

SPEAKING_ORDER_BY_STRATEGY = {
    "llm": SPEAKING_ORDER_LLM,
    "trigger": SPEAKING_ORDER_TRIGGER,
    "heuristic": SPEAKING_ORDER_HEURISTIC,
}

# --- Competitive framing (medium+ strategic level) ---

COMPETITIVE_FRAMING = """
## Strategic Context
This is competitive forum mafia, not a casual party game.

- Track LYLO/MYLO status. Know when a mislynch loses.
- D1 matters. Generate reads from pressure and reactions.
- Build cases with specific quotes. Analyze voting patterns and wagon dynamics.
- Think in terms of bussing, distancing, pocketing, AtE, WIFOM.
- Your vote creates pressure. Use it."""

ROLE_STRATEGY = {
    Role.MAFIA: """
## Scum Play
Play to win, not just survive. Take real stances and make real pushes.
Consider when bussing or distancing makes sense. Be mindful of wagon positioning.""",
    Role.COP: """
## Cop Play
Investigate suspects, not random players. Weigh the value of continued investigations
against the risk of dying with information.""",
    Role.DOCTOR: """
## Doctor Play
Protect players who are solving the game. Don't be predictable. Claim only when forced.""",
}

# --- High strategic level prompt variants ---

PRIORITY_PROMPT_HIGH = """Rate how urgently you want to speak (0-10).
0 = pass, 10 = must speak immediately.

Consider: Does silence here look bad? Would speaking now look forced or natural?
As scum, does engaging help your position or expose you? Is someone's read on you
solidifying and you need to disrupt it?

Reply with ONLY a number."""

MAFIA_CHAT_PROMPT_HIGH = """Night {night_number}. Coordinate the kill.

Alive town: {town_players}
{godfather} breaks ties.

Consider:
- Who is reading your team correctly? Prioritize them.
- Who flips suspicion onto your partner if you die?
- Power role hierarchy: cop > doctor > strong town players
- Who becomes "confirmed town" if they die here? Avoid creating martyrs.
- Sometimes the obvious kill is correct. Don't WIFOM yourselves.

To vote for a kill target: **KILL: PlayerName**
To vote for no kill: **NOKILL**

Chat ends when majority is reached. Keep it brief."""


PRIORITY_PROMPT = """Rate how urgently you want to speak (0-10).
0 = pass, 10 = must speak immediately.

Consider: Are you being discussed? Do you have new information? Is staying quiet strategic?

Reply with ONLY a number."""

NIGHT_ACTION_PROMPT = """It is night. You must choose a target for your action.

Your role: {role}
Valid targets: {targets}

{role_specific_guidance}

Reply with ONLY the player name. No other text."""

MAFIA_CHAT_PROMPT = """It is night. Discuss with your mafia partner(s) who to kill.

Alive town players: {town_players}
Godfather breaks ties: {godfather}

Consider:
- Who is most dangerous to you (cop, good reads)?
- Who is easy to kill without raising suspicion?
- Who would your partner(s) be suspected for?

To vote for a kill target: **KILL: PlayerName**
To vote for no kill: **NOKILL**

Chat ends when majority is reached. Keep your message brief."""

# --- Priority mention filter (behind-the-scenes, not player-visible) ---

MENTION_FILTER_PROMPT = """This is a behind-the-scenes system call for an LLM mafia game simulation.

## Context
Multiple LLMs are playing a game of forum mafia against each other. 
During the day phase, players take turns speaking based on a priority system - each player has a speaking priority (0-10) that determines when they get to talk. 
When a player is mentioned, voted, or called out, they may want to respond, so we give them an opportunity to update their priority.
To avoid needing to ping each player every turn for a priority update, we need to narrow down a list of the players who most need to a respond to a given message.

## Your Task
Identify which players (up to {max_pings}) should be prompted to update their speaking priority.

Consider who is being:
- Directly accused or defended
- Asked a question or called out to respond
- Made the subject of significant analysis or suspicion

Do NOT include players who are merely referenced in passing (e.g., "as Alice said earlier..." or vote count summaries). 

**Voted players will be pinged automatically** - you don't need to include them.

## Message
{message}

## Mentioned Players
{mentions_list}

## Response Format
Return ONLY a comma-separated list of up to {max_pings} player names from the list above, or "none" if no one needs to be pinged. Do not include any other text."""


def get_system_prompt(
    player_name: str,
    role: Role,
    mafia_partners: list[str] | None = None,
    strategic_level: str = "medium",
    reveal_on_death: bool = False,
    open_setup: bool = True,
    role_counts: dict[str, int] | None = None,
    priority_strategy: str = "llm",
) -> str:
    """
    Generate the system prompt for a player.

    Note: System prompt is kept static for prefix caching efficiency.
    Dynamic content (investigation results, etc.) goes in the user message.

    Args:
        player_name: The player's name.
        role: The player's role.
        mafia_partners: Names of mafia partners (if player is mafia).
        strategic_level: "low", "medium", or "high" - controls competitive framing.
        reveal_on_death: Whether player alignments are revealed when they die.
        open_setup: Whether the role distribution is known to players.
        role_counts: Role distribution (required if open_setup is True).
        priority_strategy: Priority strategy name ("llm", "trigger", "heuristic").

    Returns:
        The complete system prompt.
    """
    role_description = ROLE_DESCRIPTIONS.get(role, "")

    # Build mafia info section (static - partners known at game start)
    mafia_info = ""
    if role == Role.MAFIA and mafia_partners:
        partners_str = ", ".join(mafia_partners) if mafia_partners else "None (you are alone)"
        mafia_info = MAFIA_PARTNER_INFO.format(partners=partners_str)

    # Build competitive framing section (medium+ only)
    competitive_framing = ""
    if strategic_level in ("medium", "high"):
        competitive_framing = COMPETITIVE_FRAMING + ROLE_STRATEGY.get(role, "")

    # Build flip info
    if reveal_on_death:
        flip_info = "- When a player dies, their role is revealed."
    else:
        flip_info = "- When a player dies, their role is NOT revealed (no flips)."

    # Build setup info
    setup_info = ""
    if open_setup and role_counts:
        mafia_count = role_counts.get("mafia", 0)
        town_count = sum(v for k, v in role_counts.items() if k != "mafia")
        setup_info = f"\n## Setup (Open)\nThis game has {town_count} town vs {mafia_count} mafia.\n\nRoles:\n"
        for role_name, count in role_counts.items():
            if count > 0:
                blurb = ROLE_BLURBS.get(role_name, "")
                setup_info += f"- {count}x {role_name.title()}: {blurb}\n"

    # Get speaking order explanation for the priority strategy
    speaking_order = SPEAKING_ORDER_BY_STRATEGY.get(priority_strategy, SPEAKING_ORDER_LLM)

    return BASE_SYSTEM_PROMPT.format(
        player_name=player_name,
        role_description=role_description,
        mafia_info=mafia_info,
        competitive_framing=competitive_framing,
        flip_info=flip_info,
        setup_info=setup_info,
        speaking_order=speaking_order,
    )


def get_priority_prompt(strategic_level: str = "medium") -> str:
    """Get the prompt for requesting speaking priority."""
    if strategic_level == "high":
        return PRIORITY_PROMPT_HIGH
    return PRIORITY_PROMPT


def get_night_action_prompt(role: Role, targets: list[str]) -> str:
    """Get the prompt for requesting a night action."""
    role_guidance = {
        Role.MAFIA: "Choose who the mafia should kill tonight.",
        Role.COP: "Choose who to investigate. You'll learn if they are Town or Mafia.",
        Role.DOCTOR: "Choose who to protect tonight. They will survive if mafia targets them.",
    }

    return NIGHT_ACTION_PROMPT.format(
        role=role.display_name,
        targets=", ".join(targets),
        role_specific_guidance=role_guidance.get(role, ""),
    )


def get_mafia_chat_prompt(
    town_players: list[str],
    godfather: str,
    night_number: int = 1,
    strategic_level: str = "medium",
) -> str:
    """Get the prompt for mafia night chat."""
    if strategic_level == "high":
        return MAFIA_CHAT_PROMPT_HIGH.format(
            night_number=night_number,
            town_players=", ".join(town_players),
            godfather=godfather,
        )
    return MAFIA_CHAT_PROMPT.format(
        town_players=", ".join(town_players),
        godfather=godfather,
    )


def get_mention_filter_prompt(
    message: str,
    mentions: list[str],
    max_pings: int,
) -> str:
    """Get the prompt for filtering mentioned players.

    This is a behind-the-scenes call to decide which mentioned players
    should be prompted to update their speaking priority.

    Args:
        message: The message that contained the mentions.
        mentions: List of player names that were mentioned.
        max_pings: Maximum number of players to return.

    Returns:
        The formatted filter prompt.
    """
    return MENTION_FILTER_PROMPT.format(
        message=message,
        mentions_list=", ".join(sorted(mentions)),
        max_pings=max_pings,
    )
