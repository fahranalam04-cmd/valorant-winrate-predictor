"""The running score of the match you are in, from the client's own presence.

The match endpoints give the roster and nothing about the score. The Riot
Client's local chat service holds a presence for you -- the line friends see
as "Competitive 7-4" -- and its `private` field is base64 JSON with the score
in it. One GET to 127.0.0.1, nothing sent: see docs/ETHICS-AND-TOS.md.

Only your own entry is ever decoded. The list also holds your friends', which
are skipped before their contents are read.

Riot documents none of this and has moved the fields before: community tools
disagree on whether they sit at the top level or inside `matchPresenceData` /
`partyPresenceData`. Both are looked for, and anything unrecognised is None --
no score, never a guessed one.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass

import httpx

from valwr.live.lockfile import Lock

PRESENCES = "/chat/v4/presences"
ALLY = "partyOwnerMatchScoreAllyTeam"
ENEMY = "partyOwnerMatchScoreEnemyTeam"
STATES = ("sessionLoopState", "partyOwnerSessionLoopState")
IN_MATCH = "INGAME"
NESTED = ("matchPresenceData", "partyPresenceData")


@dataclass(frozen=True)
class Score:
    ally: int
    enemy: int


def decode(private: str | None) -> dict | None:
    """The presence payload as a dict, or None if it is not one."""
    try:
        data = json.loads(base64.b64decode(private or "", validate=False))
    except (ValueError, TypeError):         # bad base64, UTF-8 or JSON; not text at all
        return None
    return data if isinstance(data, dict) else None


def _find(data: dict, key: str):
    for place in (data, *(data.get(n) for n in NESTED)):
        if isinstance(place, dict) and place.get(key) is not None:
            return place[key]
    return None


def parse(data: dict | None) -> Score | None:
    """The score, or None when not in a match or the fields are not there."""
    if not data:
        return None
    # The score is the party owner's. If the client says where the owner is and
    # it is not a match, the score is not this match's.
    states = [s for s in (_find(data, k) for k in STATES) if s]
    if not states or any(s != IN_MATCH for s in states):
        return None
    got = _find(data, ALLY), _find(data, ENEMY)
    if any(type(v) is not int or v < 0 for v in got):
        return None
    return Score(*got)


def own_presence(lock: Lock, puuid: str) -> dict | None:
    """Your own decoded VALORANT presence. None if absent or unreadable."""
    try:
        with lock.client() as c:
            r = c.get(PRESENCES)
            r.raise_for_status()
            entries = r.json().get("presences") or []
    except (httpx.HTTPError, ValueError, AttributeError):
        return None
    for e in entries:
        if isinstance(e, dict) and e.get("puuid") == puuid and e.get("product") == "valorant":
            return decode(e.get("private"))
    return None


def current(lock: Lock, puuid: str) -> Score | None:
    return parse(own_presence(lock, puuid))
