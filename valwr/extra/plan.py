"""Choose the lobbies whose players' histories the extra fetcher collects.

Three kinds of plan, fetched in queue order (docs/DATA-EXTRA.md):

1. the training pilot (plan.json): 2,000 seeded lobbies before TRAIN_END;
2. the validation plan: 3,000 lobbies from [TRAIN_END, VAL_END), 125 from each
   of the 24 days, chosen WITHOUT reading any result: only match id, start,
   queue and the roster (puuid, team) are read -- VALIDATION_COLUMNS, and a
   test asserts on the SQL;
3. further training batches, 2,000 lobbies at a time, in one seeded order,
   skipping every lobby already planned.

Every read goes through `holdout.open_development` (read-only, no holdout row)
and is bounded again in SQL. A plan keeps match ids, start times and puuids;
never a result.
"""

from __future__ import annotations

import random
import time
from pathlib import Path

from valwr.model import holdout
from valwr.model.holdout import TRAIN_END, VAL_END
from valwr.model.split import TARGET_SQL

DEFAULT_SEED = 20261217
VALIDATION_SEED = 20261218
TRAIN_BATCH_SEED = 20261219
DAY = 86400
VALIDATION_DAYS = (VAL_END - TRAIN_END) // DAY            # 24
VALIDATION_PER_DAY = 125
TRAIN_BATCH = 2000

# MMR history is fetched only where Henrik's stored MMR history can reach
# before the target: validation lobbies, and training lobbies from October
# 2026 on (2026-10-01 00:00 UTC). Before that it is almost always empty.
MMR_FROM = 1790812800

# The only columns the validation plan may read. Nothing about how a
# validation match went: no winner, score, rounds or per-player stat.
VALIDATION_COLUMNS = {"matches": {"match_id", "started_at", "mode", "queue", "map"},
                      "match_players": {"match_id", "puuid", "team"}}
VALIDATION_MATCHES_SQL = ("SELECT match_id, started_at FROM matches "
                          "WHERE mode = 'competitive' AND started_at >= ? AND started_at < ?")
VALIDATION_ROSTER_SQL = "SELECT match_id, puuid, team FROM match_players WHERE match_id IN ({})"


def _roster_ok(rows: list[tuple[str, str]]) -> bool:
    """Five a side, ten distinct players: a 5v5 roster, read from the roster
    alone."""
    teams = [t for _, t in rows]
    return (len({p for p, _ in rows}) == 10 and teams.count("Blue") == 5
            and teams.count("Red") == 5)


def _lobby(match_id: str, started_at: int, roster: list[tuple[str, str]]) -> dict:
    return {"match_id": match_id, "started_at": int(started_at),
            "puuids": sorted(p for p, _ in roster)}


# --- 1. the training pilot ------------------------------------------------------

def choose(db_path: Path, n_lobbies: int, seed: int = DEFAULT_SEED,
           before: int = TRAIN_END) -> dict:
    """A seeded random sample of eligible target matches starting before
    `before` (at most TRAIN_END), with their ten players."""
    if before > TRAIN_END:
        raise ValueError("the extra pilot samples the training slice only")
    conn = holdout.open_development(db_path)
    try:
        candidates = _training_candidates(conn, before)
        rng = random.Random(seed)
        rng.shuffle(candidates)
        picked = _take_eligible(conn, candidates, n_lobbies, set(), before)
        lobbies = [_lobby(m, t, _roster(conn, m)) for m, t in picked]
    finally:
        conn.close()
    assert all(lob["started_at"] < before for lob in lobbies)
    return {"name": "train-pilot", "kind": "train", "seed": seed, "n_requested": n_lobbies,
            "candidates": len(candidates), "before": before,
            "created_at": int(time.time()), "lobbies": lobbies}


def _training_candidates(conn, before: int) -> list[tuple[str, int]]:
    # Cheap pre-filter on the matches table alone; TARGET_SQL (whose roster
    # counts are the expensive part) runs only on as many as it takes.
    return sorted((r[0], r[1]) for r in conn.execute(
        "SELECT m.match_id, m.started_at FROM matches m "
        "WHERE m.mode = 'competitive' AND m.winner IN ('Blue','Red') "
        "AND m.data_quality IS NULL AND m.started_at < ?", (before,)))


def _take_eligible(conn, ordered, n, exclude: set[str], before: int):
    picked, i = [], 0
    while len(picked) < n and i < len(ordered):
        batch = [b for b in ordered[i:i + 500] if b[0] not in exclude]
        i += 500
        if not batch:
            continue
        ok = {r[0] for r in conn.execute(
            f"SELECT m.match_id FROM matches m WHERE {TARGET_SQL} AND m.started_at < ? "
            f"AND m.match_id IN ({','.join('?' * len(batch))})",
            (before, *[b[0] for b in batch]))}
        picked += [b for b in batch if b[0] in ok][:n - len(picked)]
    return picked


def _roster(conn, match_id: str) -> list[tuple[str, str]]:
    return [(r[0], r[1]) for r in conn.execute(
        "SELECT puuid, team FROM match_players WHERE match_id = ?", (match_id,))]


# --- 2. the validation plan ---------------------------------------------------------

def choose_validation_from(conn, per_day: int = VALIDATION_PER_DAY,
                           seed: int = VALIDATION_SEED) -> dict:
    """125 lobbies from each day of [TRAIN_END, VAL_END), seeded, reading
    only VALIDATION_COLUMNS. Eligibility is what can be known without a
    result: competitive queue and a 5v5 roster. (Matches the gate later finds
    ineligible -- no winner, a quality flag -- simply go unused.)"""
    rng = random.Random(seed)
    lobbies, per_day_counts = [], {}
    for d in range(VALIDATION_DAYS):
        lo, hi = TRAIN_END + d * DAY, min(TRAIN_END + (d + 1) * DAY, VAL_END)
        day = sorted((r[0], int(r[1])) for r in conn.execute(VALIDATION_MATCHES_SQL, (lo, hi)))
        rng.shuffle(day)
        taken, i = [], 0
        while len(taken) < per_day and i < len(day):
            batch = day[i:i + 300]
            i += len(batch)
            rosters: dict[str, list] = {}
            for mid, puuid, team in conn.execute(
                    VALIDATION_ROSTER_SQL.format(",".join("?" * len(batch))),
                    [b[0] for b in batch]):
                rosters.setdefault(mid, []).append((puuid, team))
            for mid, t in batch:
                if len(taken) < per_day and _roster_ok(rosters.get(mid, [])):
                    taken.append(_lobby(mid, t, rosters[mid]))
        per_day_counts[d] = len(taken)
        lobbies += taken
    if any(not (TRAIN_END <= lob["started_at"] < VAL_END) for lob in lobbies):
        raise AssertionError("a validation lobby outside [TRAIN_END, VAL_END)")
    return {"name": "validation", "kind": "validation", "seed": seed, "per_day": per_day,
            "per_day_counts": per_day_counts, "window": [TRAIN_END, VAL_END],
            "before": VAL_END, "created_at": int(time.time()), "lobbies": lobbies}


def choose_validation(db_path: Path, **kw) -> dict:
    conn = holdout.open_development(db_path)
    try:
        return choose_validation_from(conn, **kw)
    finally:
        conn.close()


# --- 3. further training batches --------------------------------------------------

def choose_training_batch(db_path: Path, index: int, exclude: set[str],
                          n: int = TRAIN_BATCH, seed: int = TRAIN_BATCH_SEED) -> dict | None:
    """The next `n` eligible training lobbies in one fixed seeded order,
    skipping every match already planned. None when the slice is used up."""
    conn = holdout.open_development(db_path)
    try:
        candidates = _training_candidates(conn, TRAIN_END)
        random.Random(seed).shuffle(candidates)
        picked = _take_eligible(conn, candidates, n, exclude, TRAIN_END)
        lobbies = [_lobby(m, t, _roster(conn, m)) for m, t in picked]
    finally:
        conn.close()
    if not lobbies:
        return None
    return {"name": f"train-batch-{index:04d}", "kind": "train", "seed": seed,
            "index": index, "before": TRAIN_END, "created_at": int(time.time()),
            "lobbies": lobbies}


# --- the queue, flattened ------------------------------------------------------------

def mmr_wanted(plan: dict, lobby: dict) -> bool:
    return plan.get("kind") == "validation" or lobby["started_at"] >= MMR_FROM


def flatten(plans: list[tuple[str, dict]]) -> list[tuple[str, dict, bool]]:
    """(plan name, lobby, mmr wanted) for every lobby, in queue order."""
    return [(name, lob, mmr_wanted(plan, lob)) for name, plan in plans for lob in plan["lobbies"]]


def work_order(lobbies) -> list[tuple[dict, list[str]]]:
    """(lobby, players not already claimed by an earlier lobby), in order.
    Accepts a plan dict or a flattened queue. Fetching lobby by lobby means a
    partial run still leaves whole lobbies covered; deduplicating means no
    player is fetched twice for the same cut."""
    if isinstance(lobbies, dict):
        lobbies = [(None, lob, True) for lob in lobbies["lobbies"]]
    seen: set[str] = set()
    out = []
    for _, lob, _ in lobbies:
        new = [p for p in lob["puuids"] if p not in seen]
        seen.update(new)
        out.append((lob, new))
    return out


def player_targets(lobbies) -> dict[str, list[tuple[str, int]]]:
    """Every (match_id, start) each player is a target in."""
    if isinstance(lobbies, dict):
        lobbies = [(None, lob, True) for lob in lobbies["lobbies"]]
    out: dict[str, list[tuple[str, int]]] = {}
    for _, lob, _ in lobbies:
        for p in lob["puuids"]:
            out.setdefault(p, []).append((lob["match_id"], lob["started_at"]))
    return out


def first_target(lobbies) -> dict[str, int]:
    """Each player's earliest target start."""
    return {p: min(t for _, t in ts) for p, ts in player_targets(lobbies).items()}


def cuts(lobbies) -> dict[str, int]:
    """Each player's write cut: their latest target's start. Stored items
    are strictly before it, so every target's strictly-before history is
    inside, and nothing at or after the player's last planned lobby is kept."""
    return {p: max(t for _, t in ts) for p, ts in player_targets(lobbies).items()}


def mmr_players(lobbies) -> set[str]:
    return {p for _, lob, want in lobbies if want for p in lob["puuids"]}
