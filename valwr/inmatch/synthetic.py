"""Synthetic v4 match objects for tests: small, deterministic, and shaped like
the real thing in every field the in-match extractor reads.

Sides are written from an explicit per-round attacker list, not from the
extractor's rule, so a test can hand it a list the rule must reproduce.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone


def iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def standard_attackers(n: int, first: str = "Red") -> list[str]:
    """Written out longhand on purpose: 12, 12, then alternate."""
    second = "Blue" if first == "Red" else "Red"
    out = []
    for i in range(n):
        if i < 12:
            out.append(first)
        elif i < 24:
            out.append(second)
        else:
            out.append(first if (i - 24) % 2 == 0 else second)
    return out


def _who(puuid: str, team: str) -> dict:
    return {"puuid": puuid, "name": puuid, "tag": "T", "team": team}


def build_match(match_id: str = "m1", started_at: int = 1790000000,
                winners: list[str] | None = None, attackers: list[str] | None = None,
                surrender_from: int | None = None, map_name: str = "Ascent",
                roster: tuple[int, int] = (5, 5), mode: str = "competitive") -> dict:
    """A match whose round `i` is won by `winners[i]` with `attackers[i]`
    attacking. Rounds at or after `surrender_from` are phantom surrender
    rounds awarded to the team that did not surrender."""
    # Default: 13-9 to Blue, ending on Blue's 13th round.
    winners = winners or ["Red", "Blue"] * 6 + ["Blue"] * 4 + ["Red"] * 3 + ["Blue"] * 3
    attackers = attackers or standard_attackers(len(winners))
    players = ([{"puuid": f"{match_id}-b{i}", "team_id": "Blue"} for i in range(roster[0])]
               + [{"puuid": f"{match_id}-r{i}", "team_id": "Red"} for i in range(roster[1])])
    for p in players:
        p.update({"name": p["puuid"], "tag": "T", "agent": {"name": "Jett"},
                  "tier": {"id": 15}, "account_level": 100, "party_id": p["puuid"],
                  "stats": {"score": 1, "kills": 1, "deaths": 1, "assists": 0,
                            "headshots": 0, "bodyshots": 0, "legshots": 0,
                            "damage": {"dealt": 0, "received": 0}},
                  "ability_casts": {}})
    blue = [p["puuid"] for p in players if p["team_id"] == "Blue"]
    red = [p["puuid"] for p in players if p["team_id"] == "Red"]
    roster_of = {"Blue": blue, "Red": red}

    rounds, kills = [], []
    for i, (w, att) in enumerate(zip(winners, attackers)):
        dfn = "Red" if att == "Blue" else "Blue"
        loser = "Red" if w == "Blue" else "Blue"
        plant = defuse = None
        if surrender_from is not None and i >= surrender_from:
            result = "Surrendered"
        elif w == att:
            result = "Detonate"
            plant = {"round_time_in_ms": 40_000 + i, "site": "A",
                     "player": _who(roster_of[att][0], att)}
        elif i % 3 == 0:
            result = ""                                   # a timeout
        elif i % 3 == 1:
            result = "Defuse"
            plant = {"round_time_in_ms": 50_000, "site": "B",
                     "player": _who(roster_of[att][1], att)}
            defuse = {"round_time_in_ms": 80_000, "player": _who(roster_of[dfn][0], dfn)}
        else:
            result = "Elimination"
        round_kills = []
        if result != "Surrendered":
            killer, victim = roster_of[w][i % len(roster_of[w])], roster_of[loser][0]
            round_kills.append({
                "time_in_round_in_ms": 10_000 + 7 * i, "time_in_match_in_ms": 100_000 * i,
                "round": i, "killer": _who(killer, w), "victim": _who(victim, loser),
                "assistants": [], "weapon": {"name": "Vandal"}})
        killers = {k["killer"]["puuid"] for k in round_kills}
        stats = []
        for p in players:
            t = p["team_id"]
            stats.append({
                "player": _who(p["puuid"], t),
                "stats": {"kills": int(p["puuid"] in killers), "score": 0},
                "economy": {"loadout_value": 3900 + 100 * (i % 4) if t == att else 2900,
                            "remaining": 500 * (i % 3),
                            "weapon": {"name": "Vandal" if t == att else "Spectre"},
                            "armor": {"name": "Heavy Armor"} if i % 2 else None},
                "was_afk": False, "stayed_in_spawn": False})
        rounds.append({"id": i, "result": result, "ceremony": "CeremonyDefault",
                       "winning_team": w, "plant": plant, "defuse": defuse,
                       "stats": stats})
        kills.extend(round_kills)

    played = [r for r in rounds if r["result"] != "Surrendered"]
    won = {t: sum(r["winning_team"] == t for r in played) for t in ("Blue", "Red")}
    if surrender_from is not None:
        final = rounds[-1]["winning_team"]
    else:
        final = "Blue" if won["Blue"] > won["Red"] else "Red"
    teams = [{"team_id": t, "rounds": {"won": won[t], "lost": won[o]}, "won": t == final}
             for t, o in (("Blue", "Red"), ("Red", "Blue"))]
    if won["Blue"] == won["Red"] and surrender_from is None:
        for t in teams:
            t["won"] = False                              # a draw
    return {"metadata": {"match_id": match_id, "started_at": iso(started_at),
                         "map": {"name": map_name}, "region": "na",
                         "queue": {"id": mode, "mode_type": "Standard"},
                         "season": {"short": "e11a5"}, "is_completed": True,
                         "game_version": "test"},
            "players": players, "teams": teams, "rounds": rounds, "kills": kills}


def truncate_after(m: dict, r: int) -> dict:
    """The same match with every round after `r` (and its kills) deleted."""
    t = copy.deepcopy(m)
    t["rounds"] = [x for x in t["rounds"] if x["id"] <= r]
    t["kills"] = [k for k in t["kills"] if k["round"] <= r]
    return t


def swap_teams(m: dict) -> dict:
    """Relabel Blue as Red and Red as Blue everywhere a team is named."""
    flip = {"Blue": "Red", "Red": "Blue"}

    def walk(x):
        if isinstance(x, dict):
            return {k: (flip.get(v, v) if k in ("team", "team_id", "winning_team")
                        and isinstance(v, str) else walk(v)) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x
    return walk(copy.deepcopy(m))
