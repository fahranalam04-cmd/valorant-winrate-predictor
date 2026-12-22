"""Who is in the match right now.

Two phases matter. In **pre-game** (agent select) the roster exists but agents
are still being locked, so it arrives incomplete and fills in. In **core-game**
the match is underway and everything is settled.

`404 RESOURCE_NOT_FOUND` from either endpoint is the normal "not in a match"
answer, not an error -- verified against a live client sitting in the lobby.

Read-only. This module never selects, locks, hovers or dodges an agent; that is
where bans actually happen. See docs/ETHICS-AND-TOS.md.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import httpx

from valwr.live.session import Session, SessionExpired

TIMEOUT = 20.0

# Agents arrive as UUIDs; ref_agents maps them to names.
UNKNOWN_AGENT = "?"


@dataclass(frozen=True)
class LivePlayer:
    puuid: str
    team: str                       # "Blue" | "Red"
    agent_id: str | None            # None while still picking
    agent: str = UNKNOWN_AGENT      # resolved name, filled by resolve_agents
    # Agent select only: "locked", "selected" (hovering, may still change), or
    # None. A client that omits it leaves an agent that is merely "picked".
    selection: str | None = None


# The model is trained on standard 5v5 bomb-defusal matches. Every other mode
# scores rounds differently or has no teams at all, so a prediction on one is
# not wrong so much as meaningless.
STANDARD_MODE = "bomb"

# `ProvisioningFlowID` distinguishes a queued match from a hand-made lobby.
CUSTOM_FLOWS = {"customgame"}


@dataclass(frozen=True)
class LiveMatch:
    match_id: str
    phase: str                      # "pregame" | "coregame"
    map_name: str | None
    mode: str | None
    players: list[LivePlayer] = field(default_factory=list)
    flow: str | None = None         # ProvisioningFlowID, when the client says
    coaches: int = 0                # excluded from `players`, counted here
    queue: str | None = None        # "competitive", "unrated", ...; None in customs

    @property
    def locked_in(self) -> int:
        return sum(1 for p in self.players if p.agent_id)

    def team_of(self, puuid: str) -> str | None:
        for p in self.players:
            if p.puuid == puuid:
                return p.team
        return None

    @property
    def is_custom(self) -> bool:
        return (self.flow or "").lower() in CUSTOM_FLOWS

    @property
    def is_competitive(self) -> bool:
        """A ranked match, said outright. Unlike `is_standard_mode`, a missing
        field is a no: the in-match model has seen nothing else."""
        return (self.queue or "").lower() == "competitive"

    @property
    def is_standard_mode(self) -> bool:
        """Bomb defusal. Deathmatch and the rotating modes are not comparable.

        Unknown modes are treated as standard: the field is absent on some
        responses, and refusing to predict on a missing string would break
        ordinary competitive matches to guard against an unusual one.
        """
        return STANDARD_MODE in (self.mode or STANDARD_MODE).lower()

    def team_size(self, team: str) -> int:
        return sum(1 for p in self.players if p.team == team)

    @property
    def is_even_5v5(self) -> bool:
        return self.team_size("Blue") == self.team_size("Red") == 5


def _get(session: Session, url: str) -> dict | None:
    """GET a glz endpoint. None means 'not in a match', which is not an error.

    A 401 or 403 means the session has aged out, and a connection error means
    the client is no longer answering where it was. Both are recoverable by
    building a new session, so they are raised as `SessionExpired` rather than
    as the generic HTTP failure that used to strand the live view after the
    first match.
    """
    try:
        r = httpx.get(url, headers=session.headers, timeout=TIMEOUT)
    except httpx.RequestError as e:
        raise SessionExpired(
            f"cannot reach the game client ({type(e).__name__})") from e
    if r.status_code == 404:
        return None
    if r.status_code in (401, 403):
        raise SessionExpired(
            f"the client session is no longer valid (HTTP {r.status_code})")
    if r.status_code == 400:
        # These two endpoints take only a puuid or a match id, so a 400 is not
        # a malformed request -- it is the X-Riot-ClientVersion header being
        # stale. That value comes from the running game's session and changes
        # when VALORANT updates or restarts, which a rebuilt session picks up.
        raise SessionExpired(
            "the game rejected the client version header (HTTP 400) -- "
            "VALORANT has most likely updated or restarted")
    r.raise_for_status()
    return r.json()


def current_match_id(session: Session) -> tuple[str, str] | None:
    """(match_id, phase) for the match in progress, or None.

    Checks core-game first: if a match is underway that is the authoritative
    answer, and a stale pre-game id can linger briefly after the transition.
    """
    core = _get(session, f"{session.glz}/core-game/v1/players/{session.puuid}")
    if core and core.get("MatchID"):
        return core["MatchID"], "coregame"
    pre = _get(session, f"{session.glz}/pregame/v1/players/{session.puuid}")
    if pre and pre.get("MatchID"):
        return pre["MatchID"], "pregame"
    return None


def _map_name(url: str | None) -> str | None:
    """Map arrives as an asset path like /Game/Maps/Ascent/Ascent."""
    if not url:
        return None
    tail = url.rstrip("/").rsplit("/", 1)[-1]
    return tail or None


def fetch(session: Session, match_id: str, phase: str) -> LiveMatch | None:
    """The full roster for a match id."""
    if phase == "coregame":
        data = _get(session, f"{session.glz}/core-game/v1/matches/{match_id}")
        if not data:
            return None
        entries = [p for p in data.get("Players", []) if p.get("Subject")]
        # Custom games can seat a coach per side. They occupy a slot in this
        # list but do not play, so counting them would invent a sixth player
        # and skew every team aggregate.
        coaches = [p for p in entries if p.get("IsCoach")]
        players = [
            LivePlayer(puuid=p["Subject"],
                       team="Blue" if p.get("TeamID") == "Blue" else "Red",
                       agent_id=p.get("CharacterID") or None)
            for p in entries if not p.get("IsCoach")
        ]
        return LiveMatch(match_id=match_id, phase=phase,
                         map_name=_map_name(data.get("MapID")),
                         mode=_map_name(data.get("ModeID")), players=players,
                         flow=data.get("ProvisioningFlowID"),
                         coaches=len(coaches),
                         queue=(data.get("MatchmakingData") or {}).get("QueueID"))

    data = _get(session, f"{session.glz}/pregame/v1/matches/{match_id}")
    if not data:
        return None

    # Pre-game splits the two sides: AllyTeam is fully described, the enemy
    # side is only counted. So a pre-game roster is genuinely partial -- five
    # known players, not ten -- and the live path has to say so rather than
    # pretend otherwise.
    players: list[LivePlayer] = []
    coaches = 0
    ally = data.get("AllyTeam") or {}
    ally_side = "Blue" if ally.get("TeamID") == "Blue" else "Red"
    for p in ally.get("Players", []):
        if not p.get("Subject"):
            continue
        if p.get("IsCoach"):
            coaches += 1
            continue
        players.append(LivePlayer(
            puuid=p["Subject"], team=ally_side,
            agent_id=p.get("CharacterID") or None,
            selection=(p.get("CharacterSelectionState") or "").lower() or None))
    return LiveMatch(match_id=match_id, phase=phase,
                     map_name=_map_name(data.get("MapID")),
                     mode=_map_name(data.get("ModeID")), players=players,
                     flow=data.get("ProvisioningFlowID"), coaches=coaches)


def resolve_agents(match: LiveMatch, agents_by_id: dict[str, str]) -> LiveMatch:
    """Turn agent UUIDs into names using the ref_agents table.

    Copies the match rather than rebuilding it field by field. The rebuild
    named five fields and dropped the rest, so every live poll lost `flow` and
    `coaches`: a custom game read as a queued one, and its warnings never
    showed.
    """
    return dataclasses.replace(match, players=[
        dataclasses.replace(p, agent=agents_by_id.get((p.agent_id or "").lower(),
                                                      UNKNOWN_AGENT))
        for p in match.players
    ])


def current(session: Session, agents_by_id: dict[str, str] | None = None
            ) -> LiveMatch | None:
    """One call: find the current match and return its roster, or None."""
    found = current_match_id(session)
    if not found:
        return None
    match = fetch(session, *found)
    if match and agents_by_id:
        match = resolve_agents(match, agents_by_id)
    return match
