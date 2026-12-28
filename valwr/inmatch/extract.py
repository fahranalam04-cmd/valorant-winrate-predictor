"""Raw match bodies -> round, event and match-index Parquet for in-match work.

Reads `raw_response` strictly read-only, in id order, a few responses at a
time with no long-lived cursor (a long reader stops the crawler's WAL
checkpoint -- see valwr/store/normalize.py). Output goes to part files plus a
checkpoint holding the last raw id read, so an interrupted run resumes where
it stopped and a re-run later picks up only what the crawler added since.

**Two physically separate areas.** Every public function here takes the
*development directory* (`split.DEFAULT_DIR` by default, which must be named
`development`). Rows of development matches (started before
`DEVELOPMENT_END`) go there; every other row goes to a sibling directory
whose path is built in exactly one place, `_layout`. The checkpoint and the
quarantine log sit in the parent of the two, so the on-disk layout is
`<root>/{_checkpoint.json, quarantine.jsonl, development/, <sealed>/}`.
Quality counters of later matches are kept in the sealed directory, not in
the shared checkpoint, and nothing here reports them. Analysis reads only
through `valwr.inmatch.split.load`, which knows only the development
directory; test/test_inmatch_sealed.py fails any other reader.

**Duplicates.** Every match appears in several responses (each of its ten
players' match lists). The first copy (lowest raw id) is kept and its raw id
recorded. Every later copy is hashed on its content -- round winners in
order plus the final score -- and `dedup.parquet` (joined onto
`match_index` by the loader) records how many copies there were, the last
raw id, and whether any later copy differed.

**Quarantine.** A match whose extraction raises is logged with its raw id
to `quarantine.jsonl` and skipped, so one bad body cannot block every resume
at the same id.

**Sides** are derived, not assumed. The rule -- one team attacks rounds
0-11, the other 12-23, then they alternate every overtime round starting
with the first-half attackers -- is anchored per match by evidence:
* plants are made by attackers;
* defuses are made by defenders;
* a detonation is an attacker win;
* an empty-result round is won by the defenders (measured: no exception in
  the data).
Disagreements are counted per match. The API's `winning_team_role` exists
only on newer rows, so it is a cross-check, never an input.

**Round rows hold two kinds of column.** Round-start columns (see
`valwr.inmatch.features.ROUND_START_FEATURES`) are known when the round
begins. Everything decided during the round is prefixed `post_`.

Two quirks of the raw data:

* `result == ''` says nothing about *how* the defenders won, and not every
  such round is a timeout. The kind is inferred from the round itself:
  * a plant with a defuse -> `Defuse`;
  * a plant with no defuse -> `UnknownPostPlant`;
  * every attacker killed -> `Elimination`;
  * otherwise -> `TimeExpired`.
  `post_result_inferred` marks all of these, and `post_result_api` keeps the
  raw string.
* A surrender pads the match with phantom rounds (`result == 'Surrendered'`)
  that carry the winner to 13. They were never played:
  * they are kept, marked `post_played = False`;
  * score-before-round counts only played rounds;
  * only the first of them is a valid score state (the moment of
    surrender).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from valwr.inmatch.features import ECON
from valwr.inmatch.split import DEFAULT_DIR
from valwr.model.holdout import is_development
from valwr.store import normalize

TEAMS = ("Blue", "Red")
REGULATION_HALF = 12
OT_START = 24

RIFLES = frozenset({"Vandal", "Phantom", "Guardian", "Bulldog"})
OPERATOR = "Operator"
HEAVY_ARMOR = "Heavy Armor"

RESULT_TIMEOUT = "TimeExpired"
RESULT_ELIMINATION = "Elimination"
RESULT_DEFUSE = "Defuse"
RESULT_UNKNOWN_POST_PLANT = "UnknownPostPlant"
RESULT_SURRENDER = "Surrendered"

# The name every development directory must have.
DEV_SUBDIR = DEFAULT_DIR.name
DATASETS = ("rounds", "events", "match_index")


def _layout(dev: Path = DEFAULT_DIR) -> tuple[Path, Path, Path]:
    """(root, development dir, sealed dir) for a development directory.

    The one place the directory holding every non-development row is named.
    test/test_inmatch_sealed.py checks that no other code in this package
    builds it and that no public constant names it or its parent.
    """
    dev = Path(dev)
    if dev.name != DEV_SUBDIR:
        raise ValueError(f"{dev} is not a development directory (its name "
                         f"must be {DEV_SUBDIR!r})")
    return dev.parent, dev, dev.parent / "sealed"


def development_dir(root: Path) -> Path:
    """The development directory of an extraction rooted at `root` (for a
    fresh extraction in a temporary directory)."""
    return Path(root) / DEV_SUBDIR

# Bump when a column's meaning changes; a checkpoint from another version is
# refused rather than silently mixed with new parts.
SCHEMA_VERSION = 4   # v4: post_ columns, inferred empty results, dev/sealed, dedup

DB_URI = "file:D:/valwr/data/valwr.db?mode=ro"


# --------------------------------------------------------------------------
# Sides


def phase_flip(round_no: int) -> bool:
    """True when the first-half attackers are *defending* this round."""
    if round_no < REGULATION_HALF:
        return False
    if round_no < OT_START:
        return True
    return (round_no - OT_START) % 2 == 1


def other(team: str) -> str:
    return "Red" if team == "Blue" else "Blue"


def attacker_of(round_no: int, first_attacker: str) -> str:
    return other(first_attacker) if phase_flip(round_no) else first_attacker


def _team(obj: Any) -> str | None:
    if not isinstance(obj, dict):
        return None
    t = obj.get("team")
    if t is None and isinstance(obj.get("player"), dict):
        t = obj["player"].get("team")
    return t if t in TEAMS else None


def side_evidence(rounds: list[dict]) -> list[tuple[str, int, str]]:
    """(kind, round_no, team that attacked this round) for every clue.

    The role cross-check is returned under its own kind so it can be counted
    without being voted on.
    """
    out = []
    for r in rounds:
        rn = r.get("id")
        if not isinstance(rn, int):
            continue
        winner = r.get("winning_team")
        result = r.get("result")
        plant = r.get("plant")
        if plant:
            t = _team(plant.get("player"))
            if t:
                out.append(("plant", rn, t))
        defuse = r.get("defuse")
        if defuse:
            t = _team(defuse.get("player"))
            if t:
                out.append(("defuse", rn, other(t)))
        if winner in TEAMS:
            if result == "Detonate":
                out.append(("detonate", rn, winner))
            elif result == "":
                out.append(("empty_result", rn, other(winner)))
            role = r.get("winning_team_role")
            if role in ("Attacker", "Defender") and result != RESULT_SURRENDER:
                out.append(("role", rn, winner if role == "Attacker" else other(winner)))
    return out


VOTING = ("plant", "defuse", "detonate", "empty_result")


def derive_sides(rounds: list[dict]) -> dict:
    """First-half attacker by majority of the physical evidence, plus checks."""
    ev = side_evidence(rounds)
    votes = Counter()
    for kind, rn, att in ev:
        if kind in VOTING:
            first = other(att) if phase_flip(rn) else att
            votes[first] += 1
    if votes:
        first_attacker = max(TEAMS, key=lambda t: (votes[t], t == "Red"))
        source = "evidence"
    else:
        # Red attacked first in every match with evidence in the data (see
        # docs/INMATCH.md), so it is the default, flagged as such.
        first_attacker, source = "Red", "default"
    bad = Counter()
    for kind, rn, att in ev:
        if att != attacker_of(rn, first_attacker):
            bad[kind] += 1
    return {
        "first_attacker": first_attacker,
        "side_source": source,
        "side_evidence": sum(1 for k, _, _ in ev if k in VOTING),
        "plant_violations": bad["plant"],
        "defuse_violations": bad["defuse"],
        "detonate_violations": bad["detonate"],
        "empty_result_violations": bad["empty_result"],
        "role_checks": sum(1 for k, _, _ in ev if k == "role"),
        "role_violations": bad["role"],
    }


# --------------------------------------------------------------------------
# One match -> rows


def _name(obj: Any) -> str | None:
    return obj.get("name") if isinstance(obj, dict) else None


def _economy_totals(stats: list[dict], team: str) -> dict:
    """Round-start economy (after the buy phase) for one team, plus how many
    of its players were flagged AFK during the round (a post-round fact)."""
    loadout = remaining = rifles = ops = heavy = armor = afk = n_econ = 0
    for s in stats or []:
        if _team(s.get("player")) != team:
            continue
        if s.get("was_afk"):
            afk += 1
        e = s.get("economy")
        if not isinstance(e, dict) or e.get("loadout_value") is None:
            continue
        n_econ += 1
        loadout += int(e.get("loadout_value") or 0)
        remaining += int(e.get("remaining") or 0)
        w = _name(e.get("weapon"))
        rifles += w in RIFLES
        ops += w == OPERATOR
        a = _name(e.get("armor"))
        armor += a is not None
        heavy += a == HEAVY_ARMOR
    return {"loadout": loadout, "remaining": remaining, "rifles": rifles,
            "ops": ops, "heavy_armor": heavy, "armor": armor, "econ_n": n_econ,
            "afk": afk}


def infer_empty_result(planted: bool, defused: bool, attackers_dead: int,
                       n_attackers: int) -> str:
    """How the defenders won a round the API left with an empty result."""
    if planted:
        return RESULT_DEFUSE if defused else RESULT_UNKNOWN_POST_PLANT
    if n_attackers and attackers_dead >= n_attackers:
        return RESULT_ELIMINATION
    return RESULT_TIMEOUT


def content_hash(m: dict) -> str:
    """Round winners in order plus the final score: what two copies of one
    match must agree on. (Nothing else: a later copy that only fills in a
    field the API added since is not a different match.)"""
    rounds = sorted((r for r in (m.get("rounds") or []) if isinstance(r.get("id"), int)),
                    key=lambda r: r["id"])
    won = sorted(((t.get("team_id") or "?"), (t.get("rounds") or {}).get("won"))
                 for t in (m.get("teams") or []))
    body = json.dumps([[r["id"], r.get("winning_team")] for r in rounds]
                      + [won], separators=(",", ":"))
    return hashlib.sha1(body.encode()).hexdigest()[:16]


def extract_match(m: dict) -> tuple[dict, list[dict], list[dict], Counter]:
    """One match object -> (index row, round rows, event rows, quality counts).

    Every value in a round row or in the events of round r is computed from
    rounds <= r and kills of rounds <= r, plus match-level facts known when
    the match starts (map, start time, roster, who attacks first). That is
    what makes it safe to build a state "before round r" from these rows; the
    `post_` columns of round r are about round r itself.
    """
    qc: Counter = Counter()
    match_row, _, _ = normalize.parse_match(m)       # eligibility, reused
    md = m.get("metadata") or {}
    match_id = match_row["match_id"]
    started_at = match_row["started_at"]
    rounds = sorted((r for r in (m.get("rounds") or []) if isinstance(r.get("id"), int)),
                    key=lambda r: r["id"])
    kills = m.get("kills") or []
    players = m.get("players") or []

    per_team = Counter(p.get("team_id") for p in players)
    five_v_five = per_team.get("Blue") == 5 and per_team.get("Red") == 5 \
        and len(players) == 10
    slot = {p.get("puuid"): i for i, p in enumerate(players) if p.get("puuid")}

    sides = derive_sides(rounds)
    first = sides["first_attacker"]

    team_won = {t.get("team_id"): (t.get("rounds") or {}).get("won")
                for t in (m.get("teams") or [])}

    kills_by_round: dict[int, list[dict]] = defaultdict(list)
    round_ids = {r["id"] for r in rounds}
    stray_kills = 0
    for k in kills:
        rn = k.get("round")
        if rn in round_ids:
            kills_by_round[rn].append(k)
        else:
            stray_kills += 1

    round_rows, event_rows = [], []
    score = {"Blue": 0, "Red": 0}
    seen_surrender = False
    kill_mismatch_rounds = revives = 0
    n_played = n_surrender = n_no_econ = n_partial_econ = 0
    inferred_kinds: Counter = Counter()
    overtime = False

    for r in rounds:
        rn = r["id"]
        attacker = attacker_of(rn, first)
        defender = other(attacker)
        result_api = r.get("result")
        played = result_api != RESULT_SURRENDER
        state_valid = played or not seen_surrender
        if not played:
            n_surrender += 1
            seen_surrender = True
        else:
            n_played += 1
            overtime = overtime or rn >= OT_START

        winner = r.get("winning_team") if r.get("winning_team") in TEAMS else None
        stats = r.get("stats") or []
        econ = {t: _economy_totals(stats, t) for t in TEAMS}
        n_econ = econ["Blue"]["econ_n"] + econ["Red"]["econ_n"]
        if played:
            if n_econ == 0:
                n_no_econ += 1
            elif n_econ < 10:
                n_partial_econ += 1

        rk = sorted(kills_by_round.get(rn, []),
                    key=lambda k: (k.get("time_in_round_in_ms") or 0))
        stat_kills = sum(int(((s.get("stats") or {}).get("kills")) or 0) for s in stats)
        if played and stats and stat_kills != len(rk):
            kill_mismatch_rounds += 1

        # Distinct players of each side killed at least once. A revived
        # player who dies again counts once; one revived who then survives
        # cannot be seen (the API has no revive event) and counts as dead.
        dead = {t: {(k.get("victim") or {}).get("puuid") for k in rk
                    if _team(k.get("victim")) == t} for t in TEAMS}

        plant = r.get("plant") or None
        defuse = r.get("defuse") or None
        inferred = result_api == ""
        if inferred:
            result = infer_empty_result(plant is not None, defuse is not None,
                                        len(dead[attacker]), per_team.get(attacker, 0))
            inferred_kinds[result] += 1
        else:
            result = result_api

        fb_team = fb_time = None
        if rk:
            fb_team = _team(rk[0].get("killer"))
            fb_time = rk[0].get("time_in_round_in_ms")

        row = {
            # keys and round-start features
            "match_id": match_id, "round_no": rn, "started_at": started_at,
            "map": match_row["map"], "attacker": attacker,
            "score_blue_before": score["Blue"], "score_red_before": score["Red"],
            # this round's own outcome and events
            "post_played": played, "post_state_valid": state_valid,
            "post_winner": winner, "post_result": result,
            "post_result_api": result_api, "post_result_inferred": inferred,
            "post_planted": plant is not None,
            "post_plant_time_ms": plant.get("round_time_in_ms") if plant else None,
            "post_plant_site": plant.get("site") if plant else None,
            "post_defused": defuse is not None,
            "post_defuse_time_ms": defuse.get("round_time_in_ms") if defuse else None,
            "post_first_blood_team": fb_team, "post_first_blood_time_ms": fb_time,
            "post_first_blood_api_team": _team(r.get("first_blood")),
            "post_n_kills": len(rk),
            "post_attackers_dead": len(dead[attacker]),
            "post_defenders_dead": len(dead[defender]),
        }
        for t in TEAMS:
            for k in ECON:
                row[f"{t.lower()}_{k}"] = econ[t][k]
            row[f"post_{t.lower()}_afk"] = econ[t]["afk"]
        round_rows.append(row)

        # Events of this round, in round time. Kills first on ties.
        evs = []
        dead_once: set = set()
        for k in rk:
            vic = (k.get("victim") or {}).get("puuid")
            if vic in dead_once:
                revives += 1
            dead_once.add(vic)
            evs.append({
                "t_ms": k.get("time_in_round_in_ms"),
                "t_match_ms": k.get("time_in_match_in_ms"),
                "kind": "kill", "order": 0,
                "actor_team": _team(k.get("killer")),
                "actor_slot": slot.get((k.get("killer") or {}).get("puuid")),
                "victim_team": _team(k.get("victim")),
                "victim_slot": slot.get(vic),
                "weapon": _name(k.get("weapon")),
                "n_assists": len(k.get("assistants") or []),
                "site": None,
            })
        for kind, ob, order in (("plant", plant, 1), ("defuse", defuse, 2)):
            if ob:
                evs.append({
                    "t_ms": ob.get("round_time_in_ms"), "t_match_ms": None,
                    "kind": kind, "order": order,
                    "actor_team": _team(ob.get("player")),
                    "actor_slot": slot.get((ob.get("player") or {}).get("puuid")),
                    "victim_team": None, "victim_slot": None, "weapon": None,
                    "n_assists": None, "site": ob.get("site"),
                })
        evs.sort(key=lambda e: ((e["t_ms"] if e["t_ms"] is not None else 0), e["order"]))
        for seq, e in enumerate(evs):
            e.pop("order")
            e.update({"match_id": match_id, "round_no": rn, "seq": seq,
                      "started_at": started_at, "attacker": attacker,
                      "actor_is_attacker": (None if e["actor_team"] is None
                                            else e["actor_team"] == attacker)})
            event_rows.append(e)

        if played and winner:
            score[winner] += 1

    listed = Counter(r.get("winning_team") for r in rounds)
    reconciles_listed = all(listed.get(t, 0) == team_won.get(t) for t in TEAMS)
    reconciles_played = all(score[t] == team_won.get(t) for t in TEAMS)
    final_blue, final_red = team_won.get("Blue"), team_won.get("Red")
    reaches_13 = max(final_blue or 0, final_red or 0) >= 13

    mode = (md.get("queue") or {}).get("id")
    eligible = (mode == "competitive" and match_row["data_quality"] is None
                and five_v_five and match_row["winner"] in TEAMS and n_played > 0)
    n_inferred = sum(inferred_kinds.values())

    index_row = {
        "match_id": match_id, "started_at": started_at, "map": match_row["map"],
        "mode": mode, "season": match_row["season"],
        "game_version": md.get("game_version"),
        "development": is_development(started_at),
        "winner": match_row["winner"], "final_blue": final_blue,
        "final_red": final_red, "played_blue": score["Blue"],
        "played_red": score["Red"],
        "n_rounds_listed": len(rounds), "n_rounds_played": n_played,
        "n_surrender_rounds": n_surrender, "n_kills": len(kills),
        "data_quality": match_row["data_quality"], "five_v_five": five_v_five,
        "eligible": eligible, "surrendered": n_surrender > 0,
        "reaches_13": reaches_13, "overtime": overtime,
        "score_reconciles_listed": reconciles_listed,
        "score_reconciles_played": reconciles_played,
        "kill_mismatch_rounds": kill_mismatch_rounds, "stray_kills": stray_kills,
        "revives": revives, "rounds_no_economy": n_no_econ,
        "rounds_partial_economy": n_partial_econ,
        "inferred_result_rounds": n_inferred,
        "content_hash": content_hash(m),
        **sides,
    }

    qc["matches"] += 1
    qc["eligible"] += eligible
    qc["no_rounds"] += not rounds
    qc["surrendered"] += n_surrender > 0
    qc["early_end_below_13"] += not reaches_13
    qc["overtime"] += overtime
    qc["rounds_played"] += n_played
    qc["surrender_rounds"] += n_surrender
    qc["empty_result_rounds"] += n_inferred
    for kind, n in inferred_kinds.items():
        qc["empty_result_inferred_" + kind] += n
    qc["rounds_no_economy"] += n_no_econ
    qc["rounds_partial_economy"] += n_partial_econ
    qc["kill_mismatch_rounds"] += kill_mismatch_rounds
    qc["matches_with_kill_mismatch"] += kill_mismatch_rounds > 0
    qc["stray_kills"] += stray_kills
    qc["revives"] += revives
    qc["score_not_reconciled_listed"] += not reconciles_listed
    qc["score_not_reconciled_played"] += not reconciles_played
    qc["not_5v5"] += not five_v_five
    qc["side_default"] += sides["side_source"] == "default"
    qc["side_first_attacker_" + first] += 1
    for k in ("side_evidence", "plant_violations", "defuse_violations",
              "detonate_violations", "empty_result_violations", "role_checks",
              "role_violations"):
        qc[k] += sides[k]
    qc["matches_with_side_violation"] += any(
        sides[k] for k in ("plant_violations", "defuse_violations",
                           "detonate_violations", "empty_result_violations"))
    return index_row, round_rows, event_rows, qc


# --------------------------------------------------------------------------
# Schemas


def _schemas():
    import pyarrow as pa
    s, i8, i16, i32, i64, b = (pa.string(), pa.int8(), pa.int16(), pa.int32(),
                               pa.int64(), pa.bool_())
    econ_types = {"loadout": i32, "remaining": i32}
    econ = [(f"{t}_{k}", econ_types.get(k, i8)) for t in ("blue", "red") for k in ECON]
    rounds = pa.schema([
        ("match_id", s), ("round_no", i16), ("started_at", i64), ("map", s),
        ("attacker", s), ("score_blue_before", i16), ("score_red_before", i16),
        *econ,
        ("post_played", b), ("post_state_valid", b), ("post_winner", s),
        ("post_result", s), ("post_result_api", s), ("post_result_inferred", b),
        ("post_planted", b), ("post_plant_time_ms", i32), ("post_plant_site", s),
        ("post_defused", b), ("post_defuse_time_ms", i32),
        ("post_first_blood_team", s), ("post_first_blood_time_ms", i32),
        ("post_first_blood_api_team", s), ("post_n_kills", i16),
        ("post_attackers_dead", i8), ("post_defenders_dead", i8),
        ("post_blue_afk", i8), ("post_red_afk", i8)])
    events = pa.schema([
        ("match_id", s), ("round_no", i16), ("seq", i16), ("started_at", i64),
        ("attacker", s), ("kind", s), ("t_ms", i32), ("t_match_ms", i32),
        ("actor_team", s), ("actor_slot", i8), ("actor_is_attacker", b),
        ("victim_team", s), ("victim_slot", i8), ("weapon", s),
        ("n_assists", i8), ("site", s)])
    index = pa.schema([
        ("match_id", s), ("started_at", i64), ("map", s), ("mode", s),
        ("season", s), ("game_version", s), ("development", b), ("winner", s),
        ("final_blue", i16), ("final_red", i16), ("played_blue", i16),
        ("played_red", i16), ("n_rounds_listed", i16), ("n_rounds_played", i16),
        ("n_surrender_rounds", i16), ("n_kills", i16), ("data_quality", s),
        ("five_v_five", b), ("eligible", b), ("surrendered", b),
        ("reaches_13", b), ("overtime", b), ("score_reconciles_listed", b),
        ("score_reconciles_played", b), ("kill_mismatch_rounds", i16),
        ("stray_kills", i16), ("revives", i16), ("rounds_no_economy", i16),
        ("rounds_partial_economy", i16), ("inferred_result_rounds", i16),
        ("content_hash", s),
        ("first_attacker", s), ("side_source", s), ("side_evidence", i16),
        ("plant_violations", i16), ("defuse_violations", i16),
        ("detonate_violations", i16), ("empty_result_violations", i16),
        ("role_checks", i16), ("role_violations", i16), ("raw_id", i64)])
    dedup = pa.schema([
        ("match_id", s), ("started_at", i64), ("kept_raw_id", i64),
        ("n_copies", i32), ("last_raw_id", i64), ("later_copy_differs", b)])
    return {"rounds": rounds, "events": events, "match_index": index, "dedup": dedup}


class _Buffer:
    """Column lists, cheaper than a list of dicts for a few hundred k rows."""

    def __init__(self, schema):
        self.schema = schema
        self.cols = {f.name: [] for f in schema}
        self.n = 0

    def extend(self, rows: list[dict]) -> None:
        for name, col in self.cols.items():
            col.extend(r.get(name) for r in rows)
        self.n += len(rows)

    def table(self):
        import pyarrow as pa
        return pa.Table.from_pydict(self.cols, schema=self.schema)


# --------------------------------------------------------------------------
# The streaming run

MATCH_ENDPOINT_SQL = "(endpoint LIKE '%matches%' OR endpoint LIKE '%/match/%')"
FETCH_IDS = 16             # raw ids per read; ~16 x 300 KB compressed
FLUSH_EVENTS = 250_000     # write a part once this many event rows are buffered
# ...or once this many raw ids have passed since the last part, so a stretch
# of responses holding only already-seen matches still advances the checkpoint.
FLUSH_IDS = 2_000


def _areas(out: Path) -> tuple[Path, Path]:
    """(development dir, sealed dir)."""
    _, dev, sealed = _layout(out)
    return dev, sealed


def _ckpt_path(out: Path) -> Path:
    return _layout(out)[0] / "_checkpoint.json"


def load_checkpoint(out: Path = DEFAULT_DIR) -> dict:
    """The run's checkpoint: raw-id progress, raw-layer counters (`_all`) and
    development quality counters (`development`). Nothing about later
    matches is kept here."""
    p = _ckpt_path(out)
    if p.exists():
        ck = json.loads(p.read_text())
        if ck.get("schema_version") != SCHEMA_VERSION:
            raise RuntimeError(
                f"{p} is schema v{ck.get('schema_version')}, code is "
                f"v{SCHEMA_VERSION}: extract into a fresh directory")
        return ck
    return {"schema_version": SCHEMA_VERSION, "last_raw_id": 0, "next_part": 0,
            "counters": {}, "started": int(time.time())}


def _save_checkpoint(out: Path, ck: dict) -> None:
    tmp = _ckpt_path(out).with_suffix(".tmp")
    tmp.write_text(json.dumps(ck, indent=1, sort_keys=True))
    os.replace(tmp, _ckpt_path(out))


# Quality counters of later matches: in the sealed directory, never printed.
_LATER_QC = "_qc_counters.json"
# A checkpoint written before they moved kept them under this key...
_LEGACY_LATER_KEY = "not_development"
# Raw-layer totals from which, minus the development count, the later-match
# count follows (distinct matches = match objects - duplicates - skipped).
# Kept beside the later-match counters instead of in the checkpoint.
_TOTAL_KEYS = ("matches", "match_objects")


def _later_qc_path(out: Path) -> Path:
    return _areas(out)[1] / _LATER_QC


def _load_later_qc(out: Path) -> dict:
    p = _later_qc_path(out)
    if p.exists():
        return json.loads(p.read_text())
    return {"through_raw_id": 0, "counters": {}, "inexact": False}


def _save_later_qc(out: Path, rec: dict) -> None:
    p = _later_qc_path(out)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True))
    os.replace(tmp, p)


def _migrate_legacy_counters(out: Path, ck: dict, later: dict) -> bool:
    """Move a pre-split checkpoint's later-match counters into the sealed
    directory and drop its total match count. True if anything moved."""
    moved = ck["counters"].pop(_LEGACY_LATER_KEY, None)
    raw = ck["counters"].get("_all", {})
    totals = {k: raw.pop(k) for k in _TOTAL_KEYS if k in raw}
    if moved is None and not totals:
        return False
    if moved:
        _add(later["counters"], "later", Counter(moved))
    totals.pop("matches", None)             # = development + later: redundant
    if totals:
        _add(later["counters"], "raw_totals", Counter(totals))
    later["through_raw_id"] = ck["last_raw_id"]
    return True


def _part_number(f: Path) -> int | None:
    try:
        return int(f.name.split("-")[1].split(".")[0])
    except (IndexError, ValueError):
        return None


def _drop_orphans(out: Path, next_part: int) -> int:
    """Part files numbered at or past the checkpoint came from a crashed flush."""
    n = 0
    for area in _areas(out):
        for ds in DATASETS:
            for f in (area / ds).glob("part-*.parquet*"):
                num = _part_number(f)
                if num is not None and num >= next_part:
                    f.unlink()
                    n += 1
    return n


def _load_seen(out: Path) -> dict[str, list]:
    """match_id -> [started_at, kept_raw_id, kept_hash, n_copies, last_raw_id,
    later_copy_differs], rebuilt from what is on disk."""
    import pyarrow.parquet as pq
    seen: dict[str, list] = {}
    for area in _areas(out):
        for f in sorted((area / "match_index").glob("part-*.parquet")):
            t = pq.read_table(f, columns=["match_id", "started_at", "raw_id",
                                          "content_hash"])
            for mid, st, rid, h in zip(*(t.column(c).to_pylist() for c in t.column_names)):
                seen[mid] = [st, rid, h, 1, rid, False]
        d = area / "dedup.parquet"
        if d.exists():
            t = pq.read_table(d)
            cols = {c: t.column(c).to_pylist() for c in t.column_names}
            for i, mid in enumerate(cols["match_id"]):
                if mid in seen:
                    seen[mid][3] = cols["n_copies"][i]
                    seen[mid][4] = cols["last_raw_id"][i]
                    seen[mid][5] = cols["later_copy_differs"][i]
    return seen


def _write_dedup(out: Path, seen: dict[str, list], schema) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    for dev_area, area in zip((True, False), _areas(out)):
        rows = [(mid, v) for mid, v in seen.items() if is_development(v[0]) == dev_area]
        if not rows:
            continue
        table = pa.Table.from_pydict({
            "match_id": [m for m, _ in rows], "started_at": [v[0] for _, v in rows],
            "kept_raw_id": [v[1] for _, v in rows], "n_copies": [v[3] for _, v in rows],
            "last_raw_id": [v[4] for _, v in rows],
            "later_copy_differs": [v[5] for _, v in rows]}, schema=schema)
        path = area / "dedup.parquet"
        tmp = path.with_suffix(".parquet.tmp")
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, path)


def _quarantine(out: Path, raw_id: int, match_id, err: BaseException) -> None:
    with open(_layout(out)[0] / "quarantine.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"raw_id": raw_id, "match_id": match_id,
                            "error": f"{type(err).__name__}: {err}"[:500]}) + "\n")


def _add(counters: dict, name: str, qc: Counter) -> None:
    bucket = counters.setdefault(name, {})
    for k, v in qc.items():
        bucket[k] = bucket.get(k, 0) + int(v)


def run(db_uri: str = DB_URI, out: Path = DEFAULT_DIR, *, max_id: int | None = None,
        stop_after: int | None = None, log=print, extract=None) -> dict:
    """Extract everything after the checkpoint up to `max_id` (default: the
    table's max id when the run starts). `out` is the development directory;
    see `_layout`. `stop_after` caps raw ids processed, for smoke runs;
    `extract` replaces `extract_match` (tests). Returns the final checkpoint.
    Progress lines count development matches only."""
    import pyarrow.parquet as pq

    extract = extract or extract_match
    out = Path(out)
    dev_dir, later_dir = _areas(out)
    for area in (dev_dir, later_dir):
        for ds in DATASETS:
            (area / ds).mkdir(parents=True, exist_ok=True)
    ck = load_checkpoint(out)
    later = _load_later_qc(out)
    if later["through_raw_id"] != ck["last_raw_id"] and later["counters"]:
        later["inexact"] = True          # a crash between the two saves
    if _migrate_legacy_counters(out, ck, later):
        _save_later_qc(out, later)
        _save_checkpoint(out, ck)
    orphans = _drop_orphans(out, ck["next_part"])
    seen = _load_seen(out)
    n_dev = sum(1 for v in seen.values() if is_development(v[0]))
    schemas = _schemas()
    conn = sqlite3.connect(db_uri, uri=True)
    conn.execute("PRAGMA query_only = 1")
    if max_id is None:
        max_id = conn.execute("SELECT MAX(id) FROM raw_response").fetchone()[0] or 0
    if stop_after is not None:
        max_id = min(max_id, ck["last_raw_id"] + stop_after)
    log(f"resume from raw id {ck['last_raw_id']:,} to {max_id:,}; "
        f"{n_dev:,} development matches already extracted; {orphans} orphan "
        f"parts dropped")

    def fresh():
        return {a: {d: _Buffer(schemas[d]) for d in DATASETS} for a in (True, False)}

    bufs = fresh()
    pending = Counter()           # raw-layer counters since last flush
    pending_totals = Counter()    # raw totals that would give away a later count
    pending_dev, pending_later = Counter(), Counter()
    last_id = ck["last_raw_id"]
    t0, done_ids = time.time(), 0
    flushed_at = last_id

    def n_events():
        return sum(bufs[a]["events"].n for a in bufs)

    def flush(upto: int) -> None:
        part = ck["next_part"]
        for dev_area, area in zip((True, False), (dev_dir, later_dir)):
            for name, buf in bufs[dev_area].items():
                if buf.n:
                    path = area / name / f"part-{part:05d}.parquet"
                    tmp = path.with_suffix(".parquet.tmp")
                    pq.write_table(buf.table(), tmp, compression="zstd")
                    os.replace(tmp, path)
        _write_dedup(out, seen, schemas["dedup"])
        _add(ck["counters"], "development", pending_dev)
        _add(ck["counters"], "_all", pending)
        _add(later["counters"], "later", pending_later)
        _add(later["counters"], "raw_totals", pending_totals)
        later["through_raw_id"] = upto
        ck["last_raw_id"] = upto
        ck["next_part"] = part + 1
        ck["updated"] = int(time.time())
        _save_later_qc(out, later)
        _save_checkpoint(out, ck)
        bufs.update(fresh())
        pending.clear()
        pending_dev.clear()
        pending_later.clear()
        pending_totals.clear()

    lo = last_id + 1
    while lo <= max_id:
        hi = min(lo + FETCH_IDS - 1, max_id)
        rows = conn.execute(
            f"SELECT id, body FROM raw_response WHERE id BETWEEN ? AND ? "
            f"AND status = 200 AND {MATCH_ENDPOINT_SQL} ORDER BY id",
            (lo, hi)).fetchall()            # short read; no cursor held open
        for rid, body in rows:
            pending["responses"] += 1
            try:
                doc = json.loads(zlib.decompress(body) if isinstance(body, bytes)
                                 else body)
            except (zlib.error, ValueError):
                pending["undecodable_responses"] += 1
                continue
            data = doc.get("data") if isinstance(doc, dict) else None
            for m in ([data] if isinstance(data, dict) else data or []):
                if not isinstance(m, dict):
                    continue
                pending_totals["match_objects"] += 1
                md = m.get("metadata") or {}
                mid = md.get("match_id")
                if (md.get("queue") or {}).get("id") != "competitive":
                    pending["non_competitive_objects"] += 1
                    continue
                if mid in seen:
                    s = seen[mid]
                    s[3] += 1
                    s[4] = rid
                    pending["duplicate_copies"] += 1
                    try:
                        differs = content_hash(m) != s[2]
                    except Exception:              # count it, never stop the run
                        differs = True
                    pending["duplicate_copies_differing"] += differs
                    s[5] = s[5] or differs
                    continue
                try:
                    idx, rr, ee, qc = extract(m)
                except normalize.ParseError:
                    # Expected (no id, unparseable start time ...): counted.
                    pending["unparseable_matches"] += 1
                    continue
                except Exception as e:             # quarantine, never block a resume
                    pending["quarantined"] += 1
                    _quarantine(out, rid, mid, e)
                    log(f"  quarantined match {mid} at raw id {rid}: "
                        f"{type(e).__name__}: {e}")
                    continue
                idx["raw_id"] = rid
                seen[mid] = [idx["started_at"], rid, idx["content_hash"], 1, rid, False]
                dev_area = is_development(idx["started_at"])
                bufs[dev_area]["match_index"].extend([idx])
                bufs[dev_area]["rounds"].extend(rr)
                bufs[dev_area]["events"].extend(ee)
                # Quality counts of development matches go to the checkpoint;
                # those of later matches to the sealed directory, unreported.
                if dev_area:
                    pending_dev.update(qc)
                    n_dev += 1
                else:
                    pending_later.update(qc)
        done_ids += hi - lo + 1
        last_id = hi
        lo = hi + 1
        if n_events() >= FLUSH_EVENTS or last_id - flushed_at >= FLUSH_IDS:
            flush(last_id)
            flushed_at = last_id
            rate = done_ids / max(time.time() - t0, 1e-9)
            eta = (max_id - last_id) / max(rate, 1e-9)
            log(f"  raw id {last_id:,}/{max_id:,}  {n_dev:,} development matches  "
                f"part {ck['next_part'] - 1}  {rate:.1f} ids/s  "
                f"eta {eta / 60:.0f} min")
    if any(b.n for a in bufs for b in bufs[a].values()) or pending:
        flush(last_id)
    ck["finished_through"] = last_id
    _save_checkpoint(out, ck)
    conn.close()
    log(f"done through raw id {last_id:,}; {n_dev:,} distinct development matches")
    return ck


def _count_rows(area: Path) -> dict[str, int]:
    import pyarrow.dataset as ds
    counts: dict[str, int] = {}
    for name in DATASETS:
        files = sorted(str(f) for f in (area / name).glob("*.parquet"))
        counts[name] = ds.dataset(files, format="parquet").count_rows() if files else 0
    return counts


def row_counts(out: Path = DEFAULT_DIR) -> dict[str, int]:
    """Rows per dataset in the development directory, from Parquet metadata
    (no rows read). Later matches are not counted: a row count is a look."""
    return _count_rows(_areas(out)[0])


def _sealed_row_counts(out: Path) -> dict[str, int]:
    """Rows per dataset in the sealed directory. For tests on a synthetic
    extraction only, to prove later matches are routed there; never printed
    and allow-listed by name in test/test_inmatch_sealed.py."""
    return _count_rows(_areas(out)[1])


def _sealed_counters(out: Path) -> dict:
    """The later-match quality record. Tests on a synthetic extraction only,
    like `_sealed_row_counts`."""
    return _load_later_qc(out)
