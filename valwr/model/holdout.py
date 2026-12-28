"""The holdouts: matches no model, experiment or diagnostic may learn from.

Every number this project has published was measured on a test slice cut from
the same crawl the model was developed on, after many rounds of looking at it.
A figure that has been looked at often enough stops being an estimate of how
the model does on new matches. These windows are the remedy: data that is
never used for anything except a final, recorded score.

**Threat model.** These guards stop ACCIDENT and CARELESSNESS -- a developer
or an agent writing an ordinary query, loader or tool that would otherwise
touch holdout rows. They are not a sandbox against someone determined to
leak holdout data who can run code on the connection. Known limits of that
kind are tested as limits (test/test_holdout.py, ledger H18): for example a
caller's WHERE clause is merged into the child views and can be evaluated
before the development filter, so a query built to raise an error on a
holdout value learns that value one bit at a time. Closing it would mean
un-flattening the views, which costs index use on tables of millions of rows.

Two of them, fixed in advance and never moved:

**The confirmation window**, matches started in [HOLDOUT_START, HOLDOUT_END)
*and first seen by the crawler* at or before FREEZE_SEEN_AT. The crawler keeps
finding older matches through player histories, so the time window alone kept
growing (30,477 eligible at the freeze, 31,025 a few hours later); the
first-seen condition is what makes the set fixed. The set is stored as a list
of match ids (CONFIRMATION_IDS) whose sha256 is pinned in this file
(CONFIRMATION_IDS_SHA256): the scorer refuses to score at all unless the stored
list hashes to the pinned value. Every look also records the size and hash of
the ids still eligible. One exploratory diagnostic ran over this window
before the freeze (a pooled logistic on lobby-relative past performance); that
is look #0 in the ledger and is why this window *confirms* rather than
*headlines*. Look #1 is a second contamination, across both windows: the
in-match builder's raw-format probing printed one holdout-period match and
tallied and counted matches past the development end. Nothing was fitted on
either.

**The prospective window**, [PROSPECTIVE_START, PROSPECTIVE_END), open-ended
while PROSPECTIVE_END is None. Filled by the crawler after the freeze, so
nothing at all has seen it. The headline number is scored here, once it holds
at least MIN_PROSPECTIVE eligible matches. Rolling the epoch first gives it an
end (validate_epoch).

Everything before HOLDOUT_START is development data -- training, validation,
test, norms, shrinkage priors, feature selection and experiments all live
there. Nothing at or after HOLDOUT_START is development data, including the gap
between the two windows: it is simply unused.

**Who may read the windows.** Only the modules listed in READERS may name
anything in RESTRICTED (the window bounds, the freeze, the set labeller and
the ledger writers), however it is imported -- test/test_holdout.py walks the
import graph to check. Everything else uses `DEVELOPMENT_END`,
`is_development`, `assert_development`, and above all `open_development`:

**The guarded connection.** `open_development(path)` opens the database
read-only and shadows every table that carries an outcome (matches,
match_players, live_predictions, client_scores) with a temporary view that
holds development rows only, and an SQLite authorizer denies any read of the
real tables that does not come through those views -- `main.matches`, an
ATTACH, or the raw response layer. Statements containing WITH are refused (a
common table expression named like a view would pass the authorizer), and
the connection's backup/serialize/blobopen/iterdump, which read below the
authorizer, raise. Every analysis entry point opens its
database this way, so "no holdout row reaches development code" is a property
of the connection, not of each query remembering its upper bound.

Every look is written to LEDGER by tools/score_holdout.py *before* any outcome
is read, so the number of looks is countable even when a look crashes.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path

# Unix seconds, compared against matches.started_at.
HOLDOUT_START = 1796643542          # 2026-12-07 11:39:02 UTC
HOLDOUT_END = 1797480000            # 2026-12-17 04:00:00 UTC
PROSPECTIVE_START = 1797530000      # 2026-12-17 17:53:20 UTC
# None: the prospective window is open-ended. Step 1 of rolling the epoch
# sets this to a fixed instant, in code, BEFORE the window is scored for the
# roll, so the score that gates the roll covers exactly the data it releases
# into development (validate_epoch checks the scored look used this end).
PROSPECTIVE_END = None
# Compared against crawl_seen_match.first_seen_at, which is written once per
# match and never updated. Not matches.ingested_at: the crawler re-upserts
# every match it meets again and overwrites ingested_at, so 109 matches first
# seen before this instant already carried a later ingested_at an hour after
# it, and an ingested_at freeze would have kept shrinking.
FREEZE_SEEN_AT = 1797505000         # 2026-12-17 10:56:40 UTC
# The confirmation set, frozen as a list: the match ids eligible under
# split.TARGET_SQL v2, in the window, first seen by FREEZE_SEEN_AT -- counted
# twice half an hour apart with the same result. Stored, not re-derived, so a
# later re-parse that flags a match or changes a roster cannot change which
# matches the set is; the scorer scores the stored ids that are still
# eligible and reports the rest as dropped, with the reason. The file's
# contents must hash to CONFIRMATION_IDS_SHA256 or nothing is scored.
CONFIRMATION_N = 29952
CONFIRMATION_IDS_SHA256 = "c867210848b9ff52f9f267c41ee948ecfbfa6139e84a74d3e6cb37b2b26c43ae"

# The one boundary everything outside READERS may use.
DEVELOPMENT_END = HOLDOUT_START

# --- the evaluation epoch ---------------------------------------------------
#
# EPOCH names one fixed set of boundaries. The development split is calendar
# constants, not quantiles: a 70/15/15 by match count moved with every crawl
# (so a matrix never matched its own reader a week later), and because match
# volume is lumpy the old 70-85% slice covered only five calendar days.
# Measured at epoch 1 (TARGET_SQL v2): train 84,228 matches over 518 days,
# validation 36,840 over 24 days, development test 40,312 over 9 days.
# Backfilled older matches can still join a slice; bundles and matrices record
# each slice's count, id hash and first/last start time. The gate does not
# require two models' slices to be identical: it refuses a candidate from
# another epoch or whose train slice ran past the train end, pairs the two
# models only on validation ids both matrices hold (printing what it drops),
# and refuses if their targets disagree on any shared id.
# Rolling to a new epoch is a deliberate code change -- docs/MODELING.md,
# "Rolling the evaluation epoch", and validate_epoch() below.
EPOCH = 1
TRAIN_END = 1793836800              # 2026-11-05 00:00 UTC
VAL_END = 1795910400                # 2026-11-29 00:00 UTC
MIN_VALIDATION_DAYS = 21

# Below this the prospective score's standard error is wide enough that a
# headline taken from it would be a rumour; the scorer refuses until it fills.
MIN_PROSPECTIVE = 5000

ROOT = Path(__file__).resolve().parent.parent.parent
LEDGER = ROOT / "reports" / "holdout_ledger.jsonl"
CONFIRMATION_IDS = ROOT / "reports" / "holdout_confirmation_ids.txt.gz"

# Repository-relative paths allowed to use RESTRICTED. test/test_holdout.py
# fails any other module that imports or references one, however aliased.
READERS = ("valwr/model/holdout.py", "tools/score_holdout.py")
RESTRICTED = ("HOLDOUT_START", "HOLDOUT_END", "PROSPECTIVE_START",
              "PROSPECTIVE_END", "FREEZE_SEEN_AT", "CONFIRMATION_N",
              "CONFIRMATION_IDS_SHA256", "CONFIRMATION_IDS", "confirmation_ids",
              "window", "which_set", "set_clause",
              "append_look", "append_result", "ids_digest")

SETS = ("confirmation", "prospective")


class HoldoutViolation(AssertionError):
    """Development code was handed a match at or after DEVELOPMENT_END."""


def _roll_faults(result: dict, looks: dict, shipped_sha: str | None) -> list[str]:
    """Why one ledger result line cannot be the scored look an epoch roll needs."""
    out = []
    if result.get("epoch") != EPOCH:
        out.append(f"from epoch {result.get('epoch')}, not {EPOCH}")
    if result.get("set") != "prospective":
        out.append(f"set {result.get('set')!r}, not 'prospective'")
    if result.get("status") != "scored":
        out.append(f"status {result.get('status')!r}, not 'scored'")
    if int(result.get("n") or 0) < MIN_PROSPECTIVE:
        out.append(f"scored n {result.get('n')} below MIN_PROSPECTIVE {MIN_PROSPECTIVE}")
    if result.get("scored_started_max") is None:
        out.append("no scored start-time range")
    look = looks.get(result.get("look"))
    if look is None:
        out.append("no look line")
        return out
    if list(look.get("window") or []) != [PROSPECTIVE_START, PROSPECTIVE_END]:
        out.append(f"window {look.get('window')}, not the closed prospective window "
                   f"[{PROSPECTIVE_START}, {PROSPECTIVE_END}]")
    if shipped_sha is not None and look.get("model_sha256") != shipped_sha:
        out.append(f"model {str(look.get('model_sha256'))[:12]} is not the shipped "
                   f"model {shipped_sha[:12]}")
    return out


def validate_epoch(proposed: dict, ledger_path: Path = None,
                   shipped_model: Path = None) -> list[str]:
    """Every reason a proposed next epoch may not be adopted; empty if it may.

    `proposed` holds train_end, val_end, development_end, holdout_end and
    prospective_start (Unix seconds; holdout_end may equal prospective_start
    when the old prospective set is folded in whole). Required: boundaries in
    order, a validation window of at least MIN_VALIDATION_DAYS, development
    moving forward, and -- before anything is folded into development -- the
    closed prospective window scored through tools/score_holdout.py, and the
    new windows placed after it: prospective_start and holdout_end at or after
    the old PROSPECTIVE_END. That
    means PROSPECTIVE_END is set, and some ledger result line of THIS epoch
    for the prospective set has status "scored", at least MIN_PROSPECTIVE
    matches actually scored (after --min-coverage, not merely eligible), a
    look line whose window is [PROSPECTIVE_START, PROSPECTIVE_END] and whose
    model is the shipped one (`shipped_model`, default the configured
    models directory's model.joblib -- the bundle the scorer defaults to),
    and a last scored start time at or after the proposed development_end --
    so nothing enters development that the last clean number did not cover.
    Contamination lines are never a scored look, whatever fields they carry.
    """
    out = []
    keys = ("train_end", "val_end", "development_end", "holdout_end",
            "prospective_start")
    missing = [k for k in keys if proposed.get(k) is None]
    if missing:
        return [f"missing {', '.join(missing)}"]
    seq = [int(proposed[k]) for k in keys]
    if not all(a < b for a, b in zip(seq[:3], seq[1:4])) or seq[3] > seq[4]:
        out.append("boundaries must increase: train_end < val_end < "
                   "development_end < holdout_end <= prospective_start")
    days = (seq[1] - seq[0]) / 86400
    if days < MIN_VALIDATION_DAYS:
        out.append(f"validation spans {days:.1f} days; needs {MIN_VALIDATION_DAYS}")
    if seq[2] <= DEVELOPMENT_END:
        out.append("development_end must move past the current one")
    if PROSPECTIVE_END is None:
        out.append("the prospective window has no end: set PROSPECTIVE_END, then "
                   "score the closed window, before rolling")
    else:
        # The new headline window must be data no look has scored, and the
        # scored remainder of the old window (development_end to its end)
        # must fall inside the new confirmation window -- never "unused",
        # never prospective.
        if seq[4] < PROSPECTIVE_END:
            out.append(f"prospective_start {seq[4]} lies inside the already-scored "
                       f"prospective window (it ends at {PROSPECTIVE_END})")
        if seq[3] < PROSPECTIVE_END:
            out.append(f"holdout_end {seq[3]} leaves scored prospective data after "
                       f"it (the old window ends at {PROSPECTIVE_END}); the new "
                       f"confirmation window must reach that end")
    if shipped_model is None:
        from valwr import config
        shipped_model = config.load(require_key=False).models_path / "model.joblib"
    shipped = Path(shipped_model)
    shipped_sha = None
    if shipped.exists():
        shipped_sha = hashlib.sha256(shipped.read_bytes()).hexdigest()
    else:
        out.append(f"no shipped model at {shipped} to match the scored look against")
    lines = read_ledger(ledger_path or LEDGER)
    looks = {e.get("look"): e for e in lines
             if e.get("kind") == "look" and e.get("epoch") == EPOCH}
    judged = [(e, _roll_faults(e, looks, shipped_sha))
              for e in lines if e.get("kind") == "result"]
    good = [e for e, f in judged if not f]
    if not good:
        why = "; ".join(f"look #{e.get('look')}: {', '.join(f)}" for e, f in judged)
        out.append(f"epoch {EPOCH}'s closed prospective window has no qualifying "
                   f"scored look in the ledger ({why or 'no result lines'}); score "
                   f"it before folding it into development")
    elif seq[2] > max(int(e["scored_started_max"]) for e in good):
        out.append("development_end is past the last match the scored look "
                   "covered; it may not release unscored data")
    return out


def is_development(started_at: int) -> bool:
    return int(started_at) < DEVELOPMENT_END


def assert_development(started_at, what: str = "row") -> None:
    """Raise unless every timestamp given is development data.

    Accepts one timestamp or any iterable of them (a list, a numpy array, a
    pandas Series).
    """
    try:
        values = list(started_at)
    except TypeError:
        values = [started_at]
    bad = [int(t) for t in values if int(t) >= DEVELOPMENT_END]
    if bad:
        raise HoldoutViolation(
            f"{len(bad)} {what}(s) at or after the development end "
            f"{DEVELOPMENT_END} (earliest {min(bad)}); the holdouts are read "
            f"only by tools/score_holdout.py")


# --- the guarded connection ------------------------------------------------

_PARENT_DEV = ("EXISTS (SELECT 1 FROM main.matches m WHERE m.match_id = "
               "{t}.match_id AND m.started_at < " + str(DEVELOPMENT_END) + ")")

# table -> the SELECT its shadowing temp view runs. Child tables are filtered
# by their PARENT match's start, not their own copy of it: a denormalised
# started_at that is NULL or wrong would otherwise decide what is visible
# (data_quality_problems() reports such rows). players exposes identity only:
# its tier and last-seen columns describe the player as of the latest crawl,
# which is after the development end.
_VIEWS = {
    "matches": f"SELECT * FROM main.matches WHERE started_at < {DEVELOPMENT_END}",
    "match_players": ("SELECT * FROM main.match_players mp WHERE "
                      + _PARENT_DEV.format(t="mp")),
    "live_predictions": ("SELECT * FROM main.live_predictions lp WHERE "
                         + _PARENT_DEV.format(t="lp")),
    "client_scores": ("SELECT * FROM main.client_scores cs WHERE "
                      + _PARENT_DEV.format(t="cs")),
    "players": "SELECT puuid, name, tag FROM main.players",
}
# Not readable at all through this connection, qualified or not, row or
# count(*): the raw layer holds every outcome verbatim, and the crawler's own
# state (first sightings, the frontier) is dated after the development end.
_DENIED = ("raw_response", "crawl_seen_match", "frontier")

# Why the authorizer's `source` test below cannot be forged. SQLite reports as
# a read's source the innermost view, trigger or common table expression it
# came from, by NAME -- so `WITH matches AS (SELECT * FROM main.matches) ...`
# reported "matches" and read every row (it did, on a fixture, before this
# was closed). With this connection: no view or trigger can be created (all
# DDL is denied), triggers never fire on a read-only connection, a subquery or
# table alias reports no source at all (tested), and every statement whose
# text contains the keyword WITH is refused before SQLite sees it. That leaves
# the views guard() created as the only possible non-empty sources, whatever
# they are named. The keyword test is on ASCII word boundaries, the same
# boundaries SQLite's tokenizer uses (identifier characters are a superset of
# [A-Za-z0-9_]), so it can refuse a harmless statement but never miss a CTE.
_CTE = re.compile(r"\bwith\b", re.IGNORECASE | re.ASCII)


def _refuse_cte(sql) -> None:
    if isinstance(sql, str) and _CTE.search(sql):
        raise sqlite3.DatabaseError(
            "the development connection refuses WITH (a common table expression "
            "can impersonate a guarding view); use a subquery instead")


class _GuardedCursor(sqlite3.Cursor):
    def execute(self, sql, *args, **kwargs):
        _refuse_cte(sql)
        return super().execute(sql, *args, **kwargs)

    def executemany(self, sql, *args, **kwargs):
        _refuse_cte(sql)
        return super().executemany(sql, *args, **kwargs)

    def executescript(self, sql, *args, **kwargs):
        _refuse_cte(sql)
        return super().executescript(sql, *args, **kwargs)


def _unavailable(name):
    def refuse(self, *args, **kwargs):
        raise sqlite3.NotSupportedError(
            f"{name}() is unavailable on the development connection: it reads "
            "or rewires the database below the authorizer")
    refuse.__name__ = name
    return refuse


class GuardedConnection(sqlite3.Connection):
    """A read-only connection whose every statement passes the CTE check.

    A subclass, not a proxy, so isinstance checks and pandas keep working.
    Everything that copies pages, dumps the schema's rows, or replaces the
    authorizer raises. Calling the base class's method on it directly
    (sqlite3.Connection.backup(conn, ...)) still works: that is a deliberate
    act, and test/test_holdout.py fails any module outside this one that
    names those methods on sqlite3.Connection.
    """

    def cursor(self, factory=None):
        return super().cursor(_GuardedCursor)

    def execute(self, sql, *args, **kwargs):
        return self.cursor().execute(sql, *args, **kwargs)

    def executemany(self, sql, *args, **kwargs):
        return self.cursor().executemany(sql, *args, **kwargs)

    def executescript(self, sql, *args, **kwargs):
        return self.cursor().executescript(sql, *args, **kwargs)

    backup = _unavailable("backup")
    iterdump = _unavailable("iterdump")
    serialize = _unavailable("serialize")
    deserialize = _unavailable("deserialize")
    blobopen = _unavailable("blobopen")
    set_authorizer = _unavailable("set_authorizer")
    enable_load_extension = _unavailable("enable_load_extension")
    load_extension = _unavailable("load_extension")
    # A user function is called with the values SQLite evaluates -- including
    # holdout rows' values, before the views' development filter applies.
    create_function = _unavailable("create_function")
    create_aggregate = _unavailable("create_aggregate")
    create_window_function = _unavailable("create_window_function")
    create_collation = _unavailable("create_collation")


# Names test/test_holdout.py forbids outside this module as attributes of
# sqlite3.Connection, the one way around GuardedConnection's refusals.
BELOW_AUTHORIZER = ("backup", "iterdump", "serialize", "deserialize", "blobopen",
                    "set_authorizer", "enable_load_extension", "load_extension",
                    "create_function", "create_aggregate", "create_window_function",
                    "create_collation")


def guard(conn: GuardedConnection) -> GuardedConnection:
    """Restrict an open GuardedConnection to development data, in place."""
    if not isinstance(conn, GuardedConnection):
        raise TypeError("guard() needs a GuardedConnection; use open_development")
    present = {r[0] for r in conn.execute(
        "SELECT name FROM main.sqlite_master WHERE type = 'table'")}
    for table, select in _VIEWS.items():
        if table in present:
            conn.execute(f"CREATE TEMP VIEW IF NOT EXISTS {table} AS {select}")

    # No schema changes once guarded: dropping the shadowing view and creating
    # a table or view of the same name would walk straight past it.
    ddl = {getattr(sqlite3, n) for n in dir(sqlite3) if n.startswith((
        "SQLITE_CREATE_", "SQLITE_DROP_", "SQLITE_ALTER_"))} | {
        sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH}

    def authorize(action, arg1, arg2, db, source):
        if action in ddl:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ:
            # db is None for the table-level read SQLite reports for count(*)
            # and similar, so a denied table is denied whatever db says.
            if arg1 in _DENIED:
                return sqlite3.SQLITE_DENY
            # A guarded table is read only from inside a guarding view.
            if db == "main" and arg1 in _VIEWS and source not in _VIEWS:
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    sqlite3.Connection.set_authorizer(conn, authorize)
    return conn


def _readonly(path, factory=sqlite3.Connection) -> sqlite3.Connection:
    from valwr.store import schema
    conn = sqlite3.connect(schema.uri(Path(path)), uri=True, factory=factory)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=120000")
    return conn


def open_development(path) -> GuardedConnection:
    """The database, read-only, holding development data and nothing else.

    For everything that fits, tunes, selects or evaluates a model."""
    return guard(_readonly(path, GuardedConnection))


# Repository-relative paths (or path prefixes ending in "/") allowed to call
# open_serving. test/test_holdout.py fails any other module that references
# it -- training, analysis and the gate above all.
SERVING_MODULES = ("valwr/live/", "valwr/dash/", "tools/build_role_index.py",
                   "tools/build_perf_index.py")


def open_serving(path) -> sqlite3.Connection:
    """The database, read-only and unrestricted, for SERVING.

    Serving is not evaluation. Predicting the match being played right now
    needs every player's history up to now, and the dashboard's reference
    indexes describe the population as it is. Nothing opened this way may fit,
    select or score a model: the model bundle and its norms stay development
    only. Only SERVING_MODULES may call this.
    """
    return _readonly(path)


def data_quality_problems(conn: sqlite3.Connection) -> list[str]:
    """Rows that would make the guarded views and the raw tables disagree.

    A full scan, so it is a check (tools/audit.py), not part of every open.
    Run on an unguarded read-only connection.
    """
    out = []
    n = conn.execute("SELECT COUNT(*) FROM main.match_players "
                     "WHERE started_at IS NULL").fetchone()[0]
    if n:
        out.append(f"{n:,} match_players rows have no started_at")
    n = conn.execute(
        "SELECT COUNT(*) FROM main.match_players mp JOIN main.matches m "
        "ON m.match_id = mp.match_id WHERE mp.started_at != m.started_at"
    ).fetchone()[0]
    if n:
        out.append(f"{n:,} match_players rows disagree with their match's started_at")
    n = conn.execute(
        "SELECT COUNT(*) FROM main.match_players mp WHERE NOT EXISTS "
        "(SELECT 1 FROM main.matches m WHERE m.match_id = mp.match_id)").fetchone()[0]
    if n:
        out.append(f"{n:,} match_players rows have no match")
    return out


# --- the windows: READERS only --------------------------------------------

def which_set(started_at: int) -> str:
    """'development', 'confirmation', 'prospective' or 'unused' (the gap)."""
    t = int(started_at)
    if t < DEVELOPMENT_END:
        return "development"
    if t < HOLDOUT_END:
        return "confirmation"
    if t >= PROSPECTIVE_START and (PROSPECTIVE_END is None or t < PROSPECTIVE_END):
        return "prospective"
    return "unused"


def window(name: str) -> tuple[int, int | None]:
    """[start, end) of a holdout set's start times; end None is open-ended."""
    if name == "confirmation":
        return HOLDOUT_START, HOLDOUT_END
    if name == "prospective":
        return PROSPECTIVE_START, PROSPECTIVE_END
    raise ValueError(f"unknown holdout set {name!r}; expected one of {SETS}")


def set_clause(name: str) -> tuple[str, list]:
    """SQL condition on `matches m` selecting a set's members, with params.

    For "confirmation" this is the definition the frozen id list was taken
    with; the scorer scores the stored list (confirmation_ids), not this."""
    lo, hi = window(name)
    if name == "confirmation":
        return ("m.started_at >= ? AND m.started_at < ? AND EXISTS ("
                "SELECT 1 FROM crawl_seen_match s WHERE s.match_id = m.match_id "
                "AND s.first_seen_at <= ?)", [lo, hi, FREEZE_SEEN_AT])
    if hi is not None:
        return "m.started_at >= ? AND m.started_at < ?", [lo, hi]
    return "m.started_at >= ?", [lo]


def confirmation_ids(path: Path | None = None) -> list[str]:
    """The frozen confirmation match ids, verified against the pinned hash."""
    import gzip
    path = Path(path or CONFIRMATION_IDS)
    ids = [x for x in gzip.decompress(path.read_bytes()).decode("utf-8").split("\n")
           if x]
    if ids_digest(ids) != CONFIRMATION_IDS_SHA256:
        raise HoldoutViolation(
            f"{path.name} holds {len(ids):,} ids hashing to {ids_digest(ids)[:12]}; "
            f"the frozen set is {CONFIRMATION_N:,} ids hashing to "
            f"{CONFIRMATION_IDS_SHA256[:12]}")
    return ids


def ids_digest(match_ids) -> str:
    """sha256 of the sorted match ids, one per line."""
    return hashlib.sha256("\n".join(sorted(match_ids)).encode("utf-8")).hexdigest()


# --- the ledger -------------------------------------------------------------
#
# Append-only JSON lines. A "look" line is written before any outcome in the
# set is read; a "result" line follows with the metrics, or with the error if
# the look failed. "contamination" records a look taken outside the scorer.
# Looks are numbered across look and contamination lines.

LOOK_KINDS = ("contamination", "look")


def read_ledger(path: Path = LEDGER) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in
            Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _append(entry: dict, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


class _LedgerLock:
    """An exclusive lock file beside the ledger, so two scorers started at
    once cannot both count n looks and both write look #n. A lock older than
    STALE seconds is a crashed writer's and is taken over."""
    STALE = 600
    WAIT = 120

    def __init__(self, path: Path):
        self.lock = Path(str(path) + ".lock")

    def __enter__(self):
        import os
        import time
        Path(self.lock).parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.WAIT
        while True:
            try:
                os.close(os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return self
            except (FileExistsError, PermissionError):
                # Windows answers PermissionError while another writer's lock
                # file is being deleted: held, not refused.
                try:
                    if time.time() - self.lock.stat().st_mtime > self.STALE:
                        self.lock.unlink()
                        continue
                except FileNotFoundError:
                    continue
                except PermissionError:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{self.lock} held for over {self.WAIT}s") from None
                time.sleep(0.02)

    def __exit__(self, *exc):
        self.lock.unlink(missing_ok=True)


def append_look(entry: dict, path: Path = LEDGER) -> dict:
    """Number and append a look, under the ledger lock. Refuses to write if
    the looks already there are not numbered 0, 1, 2, ... -- a gap or a
    repeat means a line was removed or two writers raced."""
    import uuid
    with _LedgerLock(path):
        looks = [e.get("look") for e in read_ledger(path) if e.get("kind") in LOOK_KINDS]
        if looks != list(range(len(looks))):
            raise HoldoutViolation(f"{path} numbers its looks {looks[:10]}...; "
                                   f"expected 0..{len(looks) - 1} -- refusing to add one")
        entry = {"look": len(looks), "kind": "look", "epoch": EPOCH,
                 "look_id": uuid.uuid4().hex, **entry}
        _append(entry, path)
    return entry


def append_result(look: int, entry: dict, path: Path = LEDGER) -> dict:
    entry = {"look": look, "kind": "result", "epoch": EPOCH, **entry}
    with _LedgerLock(path):
        _append(entry, path)
    return entry


def record_epoch_roll(proposed: dict, path: Path = LEDGER,
                      shipped_model: Path = None) -> dict:
    """Append the "epoch_roll" line for a validated next epoch.

    Part of the deliberate code change that rolls the epoch (docs/MODELING.md,
    "Rolling the evaluation epoch"); refuses a proposal validate_epoch rejects.
    """
    problems = validate_epoch(proposed, path, shipped_model)
    if problems:
        raise ValueError("epoch roll refused: " + "; ".join(problems))
    from datetime import datetime, timezone
    entry = {"kind": "epoch_roll", "from_epoch": EPOCH, "to_epoch": EPOCH + 1,
             "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
             "old": {"train_end": TRAIN_END, "val_end": VAL_END,
                     "development_end": DEVELOPMENT_END, "holdout_end": HOLDOUT_END,
                     "prospective_start": PROSPECTIVE_START,
                     "prospective_end": PROSPECTIVE_END},
             "new": {k: int(v) for k, v in proposed.items()}}
    _append(entry, path)
    return entry

