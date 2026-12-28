"""The holdouts: nothing developmental reads them, every look is counted.

A test slice that has been looked at many times stops estimating anything.
Three layers hold the line, and these tests check each:

  * the guarded connection (`holdout.open_development`) -- tables that carry
    outcomes are shadowed by development-only views and an SQLite authorizer
    denies any other read of them. Tested behaviourally: a fixture database
    with matches inside both windows is read through every loader, and no
    holdout match ever comes back;
  * the entry points -- every analysis tool opens its database that way;
  * the import graph -- only holdout.READERS may touch anything in
    holdout.RESTRICTED, however it is imported or aliased.

Then the scorer: a look is ledgered before any outcome is read, the
confirmation set is frozen by hash, and real data cannot be redirected to a
throwaway ledger.
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import sqlite3
import sys

import joblib
import numpy as np
import pytest

from valwr.features import build as fb
from valwr.model import holdout, split
from valwr.store import normalize, schema, temporal

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load(name: str, path: pathlib.Path):
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Loaded by path: on CI `test` resolves to the standard-library package.
leakage = _load("test_leakage", ROOT / "test" / "test_leakage.py")


def _iso(ts: int) -> str:
    from datetime import datetime, timezone
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


DEV = [_iso(holdout.DEVELOPMENT_END - 86400 * k) for k in range(30, 0, -1)]
CONFIRM = [_iso(holdout.HOLDOUT_START + 3600 + k * 86400) for k in range(6)]
GAP = _iso(holdout.HOLDOUT_END + 60)
PROSPECT = [_iso(holdout.PROSPECTIVE_START + 3600 + k * 86400) for k in range(3)]


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.db"
    c = schema.connect(path)
    schema.create_all(c)
    c.execute("INSERT INTO ref_agents (uuid,name,role) VALUES ('u1','Jett','Duelist')")
    c.commit()
    c.close()
    return path


def _write(path):
    c = schema.connect(path)
    return c


def _ingest(path, mid, when, winner="Blue", seen=None):
    c = _write(path)
    leakage.ingest(c, leakage.make_match(mid, when, winner=winner))
    if seen is not None:
        c.execute("INSERT INTO crawl_seen_match (match_id, first_seen_at) VALUES (?,?)",
                  (mid, seen))
    c.commit()
    c.close()


def _live(path, mid, made_at, won=1):
    c = _write(path)
    c.execute("INSERT INTO live_predictions (match_id, made_at, standard_mode, "
              "own_puuid, own_probability, settled_at, own_won, correct, brier, "
              "state_json) VALUES (?,?,1,'b0',0.6,?,?,?,?,'{}')",
              (mid, made_at, made_at + 3000, won, won, (0.6 - won) ** 2))
    c.commit()
    c.close()


def _client_score(path, mid, fetched_at):
    c = _write(path)
    c.execute("INSERT INTO client_scores (match_id, puuid, performance_score, "
              "breakdown, fetched_at) VALUES (?, 'b0', 812.5, '{}', ?)",
              (mid, fetched_at))
    c.commit()
    c.close()


FROZEN = [f"HOLD-c{k}" for k in range(len(CONFIRM))]


def _freeze(path, ids, monkeypatch):
    import gzip
    path.write_bytes(gzip.compress(("\n".join(sorted(ids)) + "\n").encode(), mtime=0))
    monkeypatch.setattr(holdout, "CONFIRMATION_IDS", path)
    monkeypatch.setattr(holdout, "CONFIRMATION_IDS_SHA256", holdout.ids_digest(ids))
    monkeypatch.setattr(holdout, "CONFIRMATION_N", len(ids))


@pytest.fixture
def populated(db, tmp_path, monkeypatch):
    """Development matches Blue wins; every holdout match Red wins, so a
    holdout row leaking into anything shows as a distinctive pattern. The
    confirmation matches are frozen in a fixture id list."""
    _freeze(tmp_path / "frozen.txt.gz", FROZEN, monkeypatch)
    for i, when in enumerate(DEV):
        _ingest(db, f"dev{i}", when, winner="Blue" if i % 3 else "Red")
    for k, when in enumerate(CONFIRM):
        _ingest(db, f"HOLD-c{k}", when, winner="Red",
                seen=holdout.FREEZE_SEEN_AT - 100)
    _ingest(db, "HOLD-gap", GAP, winner="Red", seen=holdout.FREEZE_SEEN_AT - 100)
    for k, when in enumerate(PROSPECT):
        _ingest(db, f"HOLD-p{k}", when, winner="Red", seen=holdout.PROSPECTIVE_START + 10)
    _live(db, "dev0", normalize.parse_started_at(DEV[0]))
    _live(db, "HOLD-c0", normalize.parse_started_at(CONFIRM[0]), won=0)
    # The game client's Performance Scores, one per window; fetched_at says
    # nothing about which window a score belongs to, its match does.
    for mid in ("dev0", "HOLD-c0", "HOLD-p0"):
        _client_score(db, mid, holdout.DEVELOPMENT_END - 5)
    return db


def _no_holdout(ids, where):
    leaked = sorted(i for i in ids if str(i).startswith("HOLD"))
    assert not leaked, f"{where} returned holdout matches: {leaked}"


# --- the guarded connection, behaviourally ------------------------------

def test_the_development_connection_never_returns_a_holdout_row(populated):
    conn = holdout.open_development(populated)
    for table in ("matches", "match_players", "live_predictions"):
        _no_holdout([r[0] for r in conn.execute(f"SELECT match_id FROM {table}")], table)
    assert conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0] == len(DEV)


@pytest.mark.parametrize("sql", [
    "SELECT * FROM main.matches",
    "SELECT count(*) FROM main.matches",
    "SELECT * FROM main.match_players",
    "SELECT winner FROM main.live_predictions",
    "SELECT * FROM main.client_scores",
    "SELECT count(*) FROM main.client_scores",
    "SELECT * FROM raw_response",
    "SELECT count(*) FROM raw_response",
    "SELECT count(*) FROM main.raw_response",
    "SELECT * FROM crawl_seen_match",
    "SELECT count(*) FROM crawl_seen_match",
    "SELECT * FROM frontier",
    "SELECT current_tier FROM players",
    "SELECT last_seen_at FROM players",
    "SELECT * FROM main.players",
    "ATTACH DATABASE ':memory:' AS other",
    # A CTE named like a guarding view: SQLite reports the CTE's name as the
    # read's source, so before CTEs were refused these returned every row.
    "WITH live_predictions AS (SELECT * FROM main.matches) "
    "SELECT match_id, winner FROM live_predictions",
    "WITH matches AS (SELECT * FROM main.matches) SELECT match_id FROM matches",
    "WITH a AS (WITH matches AS (SELECT * FROM main.matches) SELECT * FROM matches) "
    "SELECT match_id FROM a",
    "WITH RECURSIVE matches(match_id) AS (SELECT match_id FROM main.matches) "
    "SELECT * FROM matches",
    "WITH matches AS MATERIALIZED (SELECT * FROM main.matches) SELECT * FROM matches",
    "SELECT * FROM (WITH matches AS (SELECT * FROM main.matches) SELECT * FROM matches)",
    "/**/WITH matches AS (SELECT * FROM main.matches) SELECT match_id FROM matches",
    "with\nmatches as (select * from main.matches) select match_id from matches",
    # Aliases do not impersonate: SQLite reports no source for them.
    "SELECT match_id FROM (SELECT * FROM main.matches) AS matches",
    "SELECT match_id FROM main.matches AS live_predictions",
    "SELECT m.match_id FROM main.matches AS matches_view m",
])
def test_the_development_connection_refuses_every_way_around_its_views(populated, sql):
    conn = holdout.open_development(populated)
    for run in (lambda: conn.execute(sql).fetchall(),
                lambda: conn.cursor().execute(sql).fetchall(),
                lambda: conn.cursor(sqlite3.Cursor).execute(sql).fetchall(),
                lambda: conn.executescript(sql),
                lambda: conn.cursor().executescript(sql)):
        with pytest.raises(sqlite3.DatabaseError):
            run()


def test_the_cte_refusal_misses_nothing_sqlite_would_parse_as_with():
    """The keyword test runs on ASCII word boundaries; SQLite's identifier
    characters are a superset of [A-Za-z0-9_], so wherever SQLite sees a WITH
    token, the test does too. False positives only refuse a statement."""
    for sql in ("WITH x AS (SELECT 1) SELECT * FROM x", "(with x as (select 1) "
                "select * from x)", "SELECT 1;WITH x AS (SELECT 1) SELECT 1",
                "\tWiTh x AS (SELECT 1) SELECT 1", "/*c*/with x as (select 1) select 1"):
        with pytest.raises(sqlite3.DatabaseError):
            holdout._refuse_cte(sql)
    for sql in ("SELECT without_rowid FROM t", "SELECT withheld FROM t",
                "SELECT _with FROM t"):
        holdout._refuse_cte(sql)


def test_the_development_connection_has_no_way_below_its_authorizer(populated):
    """backup/serialize/blobopen copy or read pages without consulting the
    authorizer (blobopen through the base class reads a holdout row's
    column by rowid -- checked), so the guarded connection refuses them."""
    conn = holdout.open_development(populated)
    assert isinstance(conn, sqlite3.Connection), "pandas needs a real Connection"
    for name in holdout.BELOW_AUTHORIZER:
        with pytest.raises(sqlite3.NotSupportedError):
            getattr(conn, name)()
    assert conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0] == len(DEV)


# Modules that may open SQLite themselves or reach the sqlite3 base classes,
# and why that is not a development read. Everything else in valwr/ and
# tools/ opens the database through holdout.open_development (or
# open_serving / schema.connect, checked by the entry-point tests below).
RAW_SQLITE_ALLOWED = {
    "valwr/model/holdout.py": "defines the guarded and serving connections",
    "valwr/store/": "the storage layer: schema, ingestion, backups",
    "valwr/collect/": "the crawler: writes, scores nothing",
    "valwr/live/": "serving (see SERVING_MODULES)",
    "valwr/dash/": "serving (see SERVING_MODULES)",
    "valwr/sandbox/world.py": "an in-memory database, not the real one",
    "valwr/inmatch/extract.py": "in-match extraction: reads every match and "
                                "writes development and sealed outputs apart",
    "tools/audit.py": "documented population counts, read-only",
    "tools/rebuild.py": "orchestrates the guarded tools; reads counts only",
    "tools/score_holdout.py": "the holdout reader; every look is ledgered first",
}
SQLITE_NAMES = ("connect", "Connection", "Cursor")


def _raw_sqlite_allowed(rel: str) -> bool:
    return any(rel == k or (k.endswith("/") and rel.startswith(k))
               for k in RAW_SQLITE_ALLOWED)


def sqlite_bypasses(source: str) -> list[str]:
    """Every way one module steps around open_development at the sqlite3
    level: its own sqlite3.connect, a sqlite3.Connection method called on a
    connection (sqlite3.Connection.execute(conn, ...), .backup, getattr on
    the class), a Cursor built by hand, or super(...) on a connection. An
    annotation such as `conn: sqlite3.Connection` is not a use."""
    tree = ast.parse(source)
    mods, out = set(), []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.asname or a.name for a in n.names if a.name == "sqlite3"}
        elif isinstance(n, ast.ImportFrom) and n.module == "sqlite3":
            for a in n.names:
                if a.name in SQLITE_NAMES or a.name == "*":
                    out.append(f"{n.lineno} from sqlite3 import {a.name}")
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) \
                and n.value.id in mods:
            if n.attr in ("connect", "Cursor"):
                out.append(f"{n.lineno} sqlite3.{n.attr}")
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Attribute) \
                and n.value.attr == "Connection" and isinstance(n.value.value, ast.Name) \
                and n.value.value.id in mods:
            out.append(f"{n.lineno} sqlite3.Connection.{n.attr}")
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            if n.func.id == "super" and n.args:
                out.append(f"{n.lineno} super(...) with arguments")
            if n.func.id in ("getattr", "vars") and n.args and isinstance(
                    n.args[0], ast.Attribute) and n.args[0].attr in ("Connection", "Cursor") \
                    and isinstance(n.args[0].value, ast.Name) and n.args[0].value.id in mods:
                out.append(f"{n.lineno} {n.func.id}(sqlite3.{n.args[0].attr}, ...)")
    return out


def test_nothing_steps_around_the_guarded_connection_at_the_sqlite3_level():
    """Outside RAW_SQLITE_ALLOWED, no module opens SQLite itself or calls the
    sqlite3 base classes on a connection -- the ways around every refusal
    GuardedConnection makes (CTEs, backup, user functions)."""
    offenders = []
    for rel, path in _code_files():
        if _raw_sqlite_allowed(rel):
            continue
        offenders += [f"{rel}:{x}" for x in sqlite_bypasses(path.read_text(encoding="utf-8"))]
    assert not offenders, offenders
    assert not [g for g in GUARDED if _raw_sqlite_allowed(g)], (
        "a guarded entry point may not be on the raw-sqlite allow-list")


@pytest.mark.parametrize("snippet", [
    "import sqlite3\nconn = sqlite3.connect(schema.uri(db), uri=True)",
    "import sqlite3 as s\ns.connect('x.db')",
    "from sqlite3 import connect\nconnect('x.db')",
    "import sqlite3\nsqlite3.Connection.execute(conn, 'SELECT 1')",
    "import sqlite3\nsqlite3.Connection.cursor(conn)",
    "import sqlite3\nsqlite3.Connection.backup(conn, other)",
    "import sqlite3\ngetattr(sqlite3.Connection, 'execute')(conn, 'SELECT 1')",
    "super(GuardedConnection, conn).execute('SELECT 1')",
    "from sqlite3 import Cursor\nCursor(conn)",
    "import sqlite3\nsqlite3.Cursor(conn)",
    "from sqlite3 import Connection\nConnection.execute(conn, 'SELECT 1')",
])
def test_the_sqlite3_bypass_check_catches_a_planted_offender(snippet):
    assert sqlite_bypasses(snippet), snippet


def test_the_sqlite3_bypass_check_leaves_ordinary_code_alone():
    ok = ("import sqlite3\n"
          "def f(conn: sqlite3.Connection) -> sqlite3.Row:\n"
          "    return conn.execute('SELECT 1').fetchone()\n"
          "class A(B):\n    def __init__(self):\n        super().__init__()\n"
          "try:\n    pass\nexcept sqlite3.DatabaseError:\n    pass\n")
    assert sqlite_bypasses(ok) == []


def test_user_functions_cannot_see_holdout_values(populated):
    """A registered function is called with the values SQLite evaluates, which
    in a child view include holdout rows (see the known limit below)."""
    conn = holdout.open_development(populated)
    for name in ("create_function", "create_aggregate", "create_window_function",
                 "create_collation"):
        with pytest.raises(sqlite3.NotSupportedError):
            getattr(conn, name)("f", 1, lambda *a: None)


def test_known_limit_an_error_oracle_reads_one_bit_through_a_child_view(populated):
    """KNOWN LIMIT (ledger H18, partial), demonstrated so a fix flips it.

    SQLite merges the caller's WHERE into a child view and may evaluate it
    before the view's parent-EXISTS filter, so a term built to raise on a
    holdout value (json('x') on a malformed string) errors or not depending
    on that value. The threat model (holdout.py, docs/MODELING.md) is accident
    and carelessness, not a determined adversary; un-flattening the views to
    close this would cost index use on millions of rows. If this test starts
    failing, the limit was closed: make H18 guarded and invert the test."""
    conn = holdout.open_development(populated)

    def probe(won):
        try:
            conn.execute(
                "SELECT count(*) FROM match_players WHERE CASE WHEN "
                f"match_id = 'HOLD-c0' AND team = 'Red' AND won = {won} "
                "THEN json('x') ELSE 0 END").fetchall()
            return "quiet"
        except sqlite3.DatabaseError:
            return "error"

    # HOLD-c0 went to Red: the oracle answers, though no row is returned.
    assert (probe(1), probe(0)) == ("error", "quiet")


@pytest.mark.parametrize("sql", [
    "DROP VIEW matches",
    "CREATE TEMP TABLE matches2 AS SELECT 1",
    "CREATE TEMP VIEW everything AS SELECT * FROM main.matches",
])
def test_the_development_connection_cannot_be_redefined(populated, sql):
    conn = holdout.open_development(populated)
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute(sql)
    assert conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0] == len(DEV)


def test_client_scores_are_unreachable_past_the_development_end(populated):
    """tools/improve.py reads them through valwr/live/review.py."""
    from valwr.live import client_scores
    conn = holdout.open_development(populated)
    seen = [r[0] for r in conn.execute("SELECT match_id FROM client_scores")]
    assert seen == ["dev0"], "the development score must stay visible"
    assert client_scores.scores_for(conn, "dev0") == {"b0": 812.5}
    for mid in ("HOLD-c0", "HOLD-p0"):
        assert client_scores.scores_for(conn, mid) == {}
    assert conn.execute("SELECT COUNT(*) FROM client_scores").fetchone()[0] == 1
    raw = sqlite3.connect(populated)
    assert raw.execute("SELECT COUNT(*) FROM client_scores").fetchone()[0] == 3


def test_players_expose_identity_only(populated):
    conn = holdout.open_development(populated)
    cols = [d[0] for d in conn.execute("SELECT * FROM players LIMIT 1").description]
    assert cols == ["puuid", "name", "tag"]


def test_child_rows_follow_their_match_not_their_own_timestamp(populated):
    """A holdout match's player rows re-dated into development stay hidden;
    a development match's row with no started_at stays visible -- and the
    data-quality check reports both."""
    w = _write(populated)
    w.execute("UPDATE match_players SET started_at = ? WHERE match_id = 'HOLD-c0'",
              (holdout.DEVELOPMENT_END - 10,))
    w.execute("UPDATE match_players SET started_at = NULL WHERE match_id = 'dev3'")
    w.execute("UPDATE live_predictions SET made_at = ? WHERE match_id = 'HOLD-c0'",
              (holdout.DEVELOPMENT_END - 10,))
    w.commit()
    w.close()
    conn = holdout.open_development(populated)
    mp = {r[0] for r in conn.execute("SELECT match_id FROM match_players")}
    assert "HOLD-c0" not in mp and "dev3" in mp
    assert conn.execute("SELECT COUNT(*) FROM match_players WHERE match_id = 'dev3'"
                        ).fetchone()[0] == 10, "a NULL child must not shrink the roster"
    _no_holdout([r[0] for r in conn.execute("SELECT match_id FROM live_predictions")],
                "live_predictions re-dated")
    found = holdout.data_quality_problems(sqlite3.connect(populated))
    assert any("no started_at" in f for f in found)
    assert any("disagree" in f for f in found)


def test_the_development_connection_cannot_write(populated):
    conn = holdout.open_development(populated)
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("DELETE FROM main.ref_agents")


def test_every_loader_sees_only_development_matches(populated):
    """Every data-reading entry point's loader, run on the guarded connection
    with a database whose holdout matches all went to Red."""
    conn = holdout.open_development(populated)

    assert split.compute(conn).n_matches == len(DEV)
    rows = fb.build_all(conn, norms_as_of=holdout.DEVELOPMENT_END, verbose=False)
    _no_holdout([r.match_id for r in rows], "build_all")
    assert len(rows) == len(DEV)

    t_end = holdout.DEVELOPMENT_END + 10 ** 7          # an "as of" far past both windows
    _no_holdout([r["match_id"] for r in temporal.player_history(conn, "b0", t_end)],
                "temporal.player_history")
    rec = temporal.record(conn, "b0", t_end)
    assert rec.games == len(DEV), "history past the development end leaked"

    ex = _load("experiments", ROOT / "tools" / "experiments.py")
    _no_holdout(ex.load_rosters(conn), "experiments.load_rosters")

    from valwr.model import strength
    rosters = strength._rosters(conn, holdout.DEVELOPMENT_END)
    assert rosters, "a vacuous check: _rosters returned nothing"
    _no_holdout(list(rosters), "strength._rosters")

    from valwr.rating import validate
    validate.run(conn)                                 # must not raise or reach past

    from valwr.live import review
    card = review.scorecard(conn)
    assert card["recorded"] == 1, "the holdout live prediction must be invisible"

    imp = _load("improve", ROOT / "tools" / "improve.py")
    rows = list(conn.execute("SELECT * FROM live_predictions"))
    _no_holdout([r["match_id"] for r in rows], "improve live rows")
    assert sum(imp.fairness(conn, rows).values()) <= 1

    streaks = _load("measure_streaks", ROOT / "tools" / "measure_streaks.py")
    assert len(streaks.games(conn)) <= len(DEV) * 10

    # replay_mine's own query, verbatim in shape: the user's latest games.
    mine = conn.execute("SELECT match_id FROM match_players WHERE puuid = ? "
                        "ORDER BY started_at DESC LIMIT 10", ("b0",)).fetchall()
    _no_holdout([r[0] for r in mine], "replay_mine")


# --- every entry point opens the guarded connection ----------------------
#
# Inverted on purpose: every module that opens the database is found by
# walking the tree, and each must be guarded or carry a stated exemption. A
# new tool that calls schema.connect fails here until someone decides which.

GUARDED = (
    "valwr/model/train.py", "valwr/model/analyze.py", "valwr/rating/validate.py",
    "valwr/features/build.py", "tools/experiments.py", "tools/model_metrics.py",
    "tools/ablate_role_coverage.py", "tools/ablate_role_score.py",
    "tools/backtest_live.py", "tools/build_cov0.py", "tools/compare_role_score.py",
    "tools/drift_new_agent.py", "tools/improve.py", "tools/measure_streaks.py",
    "tools/replay_mine.py", "tools/validate_potential.py",
)
# Modules that open the database unguarded, and why that is not a holdout read.
EXEMPT = {
    "valwr/model/holdout.py": "defines the guarded connection",
    "tools/score_holdout.py": "the holdout reader; every look is ledgered first",
    "valwr/store/schema.py": "defines connect",
    "tools/replay_mine.py": "--fetch only: a writer to ingest the user's matches; "
                            "the replay itself reads through open_development",
    "valwr/collect/__main__.py": "the crawler: writes, scores nothing",
    "valwr/collect/supervise.py": "crawler supervision: writes, scores nothing",
    "valwr/collect/watch.py": "crawl progress counts, no outcomes",
    "valwr/collect/watchdog.py": "restarts the crawler",
    "valwr/store/normalize.py": "ingestion: writes",
    "valwr/store/reference.py": "reference tables (agents, maps, tiers)",
    "valwr/store/backup.py": "copies the file, reads no rows",
    "valwr/check.py": "connectivity and reference refresh",
    "valwr/dash/server.py": "the live dashboard: records predictions and shows "
                            "its own review, by design -- NOT ledgered",
    "valwr/live/client_scores.py": "live collection of Performance Score: writes",
    "valwr/live/state.py": "live match state for the dashboard",
    "valwr/sandbox/world.py": "an in-memory database, not the real one",
    "tools/audit.py": "row counts for documented population claims, read-only",
    "tools/rebuild.py": "orchestrates the guarded tools above",
    "tools/preflight.py": "counts matches and agents before a session",
    "tools/probe_client.py": "finds the latest live prediction's match id",
    "tools/build_pages_demo.py": "static demo page from reference data",
    "tools/mutate_ledger.py": "mentions connect only inside a mutation string",
    "valwr/live/events.py": "a websocket to the game client, not the database",
    "valwr/inmatch/extract.py": "in-match extraction (owned by that work): reads "
                                "every match unguarded and stores a development "
                                "flag; its loader refuses non-development rows",
    "tools/build_role_index.py": "serving: open_serving (fits at TRAIN_END itself)",
    "tools/build_perf_index.py": "serving: open_serving (fits at TRAIN_END itself)",
}


def _calls(tree, name):
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and (
        isinstance(n.func, ast.Attribute) and n.func.attr == name
        or isinstance(n.func, ast.Name) and n.func.id == name)]


def _opens_database(tree) -> bool:
    return any(not (isinstance(c.func, ast.Attribute)
                    and isinstance(c.func.value, ast.Name)
                    and c.func.value.id in ("self", "client", "ws"))
               for c in _calls(tree, "connect"))


def test_every_module_that_opens_the_database_is_guarded_or_exempt():
    unaccounted = []
    for rel, path in _code_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if _opens_database(tree) and rel not in GUARDED and rel not in EXEMPT:
            unaccounted.append(rel)
    assert not unaccounted, ("opens the database with neither "
                             "open_development nor an exemption: "
                             + ", ".join(unaccounted))


@pytest.mark.parametrize("rel", GUARDED)
def test_every_entry_point_opens_the_development_connection(rel):
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    direct = _calls(tree, "connect")
    allowed = 1 if rel in EXEMPT else 0     # replay_mine's --fetch writer
    assert len(direct) <= allowed, f"{rel} opens the database directly"
    assert _calls(tree, "open_development"), f"{rel} never opens it guarded"


# --- the import graph ----------------------------------------------------

def _code_files():
    for base in ("valwr", "tools"):
        for p in sorted((ROOT / base).rglob("*.py")):
            yield p.relative_to(ROOT).as_posix(), p


def _dotted(node) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def restricted_uses(rel: str, source: str, names=None, literals=True) -> list[str]:
    """Every use of a RESTRICTED holdout name in one module, however reached."""
    R = set(names or holdout.RESTRICTED)
    values = {holdout.HOLDOUT_START, holdout.HOLDOUT_END,
              holdout.PROSPECTIVE_START, holdout.FREEZE_SEEN_AT} if literals else set()
    package = rel.rsplit("/", 1)[0].replace("/", ".")
    tree = ast.parse(source)
    aliases, out = set(), []

    def is_holdout_module(mod: str | None, level: int) -> bool:
        if level:
            base = package.split(".")[:len(package.split(".")) - level + 1]
            mod = ".".join(base + ([mod] if mod else []))
        return mod == "valwr.model.holdout"

    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name == "valwr.model.holdout":
                    aliases.add(a.asname or a.name)
        elif isinstance(n, ast.ImportFrom):
            if is_holdout_module(n.module, n.level):
                for a in n.names:
                    if a.name in R or a.name == "*":
                        out.append(f"{rel}:{n.lineno} imports {a.name}")
            elif n.module == "valwr.model" or (n.level and is_holdout_module(
                    ((n.module + ".") if n.module else "") + "holdout", n.level)):
                for a in n.names:
                    if a.name == "holdout":
                        aliases.add(a.asname or a.name)
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr in R:
            d = _dotted(n.value)
            if d in aliases or (d or "").endswith("holdout"):
                out.append(f"{rel}:{n.lineno} {d}.{n.attr}")
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) \
                and n.func.id == "getattr" and len(n.args) > 1 \
                and isinstance(n.args[1], ast.Constant) and n.args[1].value in R:
            out.append(f"{rel}:{n.lineno} getattr {n.args[1].value}")
        elif isinstance(n, ast.Constant) and not isinstance(n.value, bool) \
                and isinstance(n.value, int) and n.value in values:
            out.append(f"{rel}:{n.lineno} literal {n.value}")
    return out


def _serving_allowed(rel: str) -> bool:
    return any(rel == m or (m.endswith("/") and rel.startswith(m))
               for m in holdout.SERVING_MODULES)


def test_only_serving_code_may_open_the_unrestricted_connection():
    """open_serving reads everything; training, analysis and the gate must
    never reach it, however imported."""
    offenders = []
    for rel, path in _code_files():
        if rel == "valwr/model/holdout.py" or _serving_allowed(rel):
            continue
        offenders += restricted_uses(rel, path.read_text(encoding="utf-8"),
                                     names=("open_serving", "_readonly"),
                                     literals=False)
    assert not offenders, "open_serving outside SERVING_MODULES: " + "; ".join(offenders)
    assert not [g for g in GUARDED if _serving_allowed(g)]


# Modules that fit, select, evaluate or analyse a model. A serving module that
# imported one could hand it the unrestricted connection.
TRAINING_OR_ANALYSIS = ("valwr.model.train", "valwr.model.analyze",
                        "valwr.model.evaluate", "valwr.model.strength",
                        "valwr.model.report", "valwr.rating.validate")


def test_serving_code_imports_no_training_or_analysis_code():
    """The import-level half of "serving never feeds evaluation". The other
    half is a known limit (ledger H17, partial): a serving module could pass
    its connection to shared code that training also calls."""
    offenders = []
    for rel, path in _code_files():
        if not _serving_allowed(rel):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module, *(f"{node.module}.{a.name}" for a in node.names)]
            hit = sorted({m for m in mods if m in TRAINING_OR_ANALYSIS
                          or m.startswith("tools.")})
            if hit:
                offenders.append(f"{rel}:{node.lineno} imports {', '.join(hit)}")
    assert not offenders, offenders
    assert [r for r, _ in _code_files() if _serving_allowed(r)], "vacuous: no serving module"


def test_the_serving_connection_sees_everything_and_writes_nothing(populated):
    conn = holdout.open_serving(populated)
    ids = {r[0] for r in conn.execute("SELECT match_id FROM matches")}
    assert "HOLD-c0" in ids and "HOLD-p0" in ids
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("DELETE FROM matches")


@pytest.mark.parametrize("snippet", [
    "import valwr.model.holdout as h\nh.window('confirmation')",
    "from valwr.model import holdout as hh\nhh.which_set(1) == 'prospective'",
    "import valwr.model.holdout\nvalwr.model.holdout.HOLDOUT_END",
    "from valwr.model.holdout import window as w",
    "from valwr.model.holdout import *",
    "from valwr.model import holdout\ngetattr(holdout, 'set_clause')",
    "x = 1797530000",
])
def test_the_import_check_catches_every_way_of_reaching_a_window(snippet):
    assert restricted_uses("tools/x.py", snippet)


def test_the_import_check_lets_the_development_api_through():
    ok = ("from valwr.model import holdout\n"
          "holdout.DEVELOPMENT_END; holdout.open_development('x'); "
          "holdout.assert_development([1])\n"
          "from valwr.model.holdout import DEVELOPMENT_END, is_development")
    assert restricted_uses("tools/x.py", ok) == []


def test_no_module_outside_the_readers_references_the_holdout_windows():
    offenders = []
    for rel, path in _code_files():
        if rel not in holdout.READERS:
            offenders += restricted_uses(rel, path.read_text(encoding="utf-8"))
    assert not offenders, "outside holdout.READERS: " + "; ".join(offenders)


# --- development code never reaches a holdout, by construction too ---------

def test_split_compute_cuts_only_development_matches(populated):
    conn = schema.connect(populated)                   # unguarded on purpose
    b = split.compute(conn)
    assert b.n_matches == len(DEV)
    assert b.slice_of(holdout.DEVELOPMENT_END) == "holdout"
    assert b.slice_of(holdout.DEVELOPMENT_END + 10 ** 8) == "holdout"


def test_build_all_never_builds_a_target_inside_the_holdout(populated):
    conn = schema.connect(populated)                   # unguarded on purpose
    rows = fb.build_all(conn, norms_as_of=holdout.DEVELOPMENT_END, verbose=False)
    _no_holdout([r.match_id for r in rows], "build_all")
    assert all(holdout.is_development(r.started_at) for r in rows)


def test_development_features_are_identical_when_the_holdout_is_deleted(populated):
    conn = schema.connect(populated)
    cutoff = normalize.parse_started_at(DEV[10])
    before = {r.match_id: r.values for r in
              fb.build_all(conn, norms_as_of=cutoff, verbose=False)}
    conn.execute("DELETE FROM match_players WHERE started_at >= ?",
                 (holdout.DEVELOPMENT_END,))
    conn.execute("DELETE FROM matches WHERE started_at >= ?", (holdout.DEVELOPMENT_END,))
    conn.commit()
    after = {r.match_id: r.values for r in
             fb.build_all(conn, norms_as_of=cutoff, verbose=False)}
    assert before == after


def test_norms_cannot_be_fitted_past_the_development_end(populated):
    with pytest.raises(ValueError, match="development end"):
        fb.build_all(schema.connect(populated),
                     norms_as_of=holdout.DEVELOPMENT_END + 1, verbose=False)


def test_assert_development_rejects_a_holdout_timestamp():
    holdout.assert_development([1, 2, holdout.DEVELOPMENT_END - 1])
    with pytest.raises(holdout.HoldoutViolation):
        holdout.assert_development(np.array([1, holdout.DEVELOPMENT_END]))


def test_which_set_names_every_timestamp():
    assert holdout.which_set(holdout.DEVELOPMENT_END - 1) == "development"
    assert holdout.which_set(holdout.HOLDOUT_START) == "confirmation"
    assert holdout.which_set(holdout.HOLDOUT_END) == "unused"
    assert holdout.which_set(holdout.PROSPECTIVE_START) == "prospective"


# --- the scorer and its ledger -------------------------------------------

def _bundle(db_path, path, p_blue=None, seed=0, role=None, columns=None,
            norms_cutoff=None, prior_rate=0.5, roles=None, **drop):
    """A fixture bundle. `p_blue` makes it say that probability for every
    match (no weights, intercept logit(p_blue)); `seed` draws other random
    weights; `role` marks it for a test that must tell two bundles apart;
    `norms_cutoff`, `prior_rate` and `roles` give it its own fitted state."""
    from sklearn.linear_model import LogisticRegression
    from valwr.rating.normalize import build_norms
    from valwr.store import reference
    conn = holdout.open_development(db_path)
    cols = columns or fb.feature_names()[:4]
    rng = np.random.default_rng(seed)
    lr = LogisticRegression(fit_intercept=False).fit(
        rng.normal(size=(60, len(cols))), rng.integers(0, 2, 60))
    if p_blue is not None:
        lr.coef_ = np.zeros_like(lr.coef_)
        lr.intercept_ = np.array([np.log(p_blue / (1 - p_blue))])
    cutoff = normalize.parse_started_at(DEV[-1])
    b = {"estimators": {"logistic": lr}, "best": "logistic regression",
         "columns": cols, "norms": build_norms(conn, norms_cutoff or cutoff),
         "prior_rate": prior_rate,
         "roles": reference.agent_roles(conn) if roles is None else roles,
         "norms_as_of": cutoff,
         "boundaries": {"train_end": cutoff, "val_end": cutoff,
                        "development_end": holdout.DEVELOPMENT_END}}
    if role is not None:
        b["test_role"] = role
    for k in drop:
        b.pop(k)
    joblib.dump(b, path)
    return path


def _score(db_path, tmp_path, *extra, set_="confirmation", bundle=None,
           real_min=None):
    bundle = bundle or _bundle(db_path, tmp_path / "model.joblib")
    ledger = tmp_path / "ledger.jsonl"
    scorer = _load("score_holdout", ROOT / "tools" / "score_holdout.py")
    if real_min is not None:
        scorer.REAL_DATA_MIN = real_min
    rc = scorer.main(["--set", set_, "--bundle", str(bundle), "--database",
                      str(db_path), "--ledger", str(ledger), "--min-coverage", "0",
                      "--draws", "20", *extra])
    return rc, holdout.read_ledger(ledger), scorer


def test_scoring_the_confirmation_set_ledgers_the_look_before_the_result(populated, tmp_path):
    rc, lines, _ = _score(populated, tmp_path)
    assert rc == 0
    look, result = lines
    assert look["kind"] == "look" and result["kind"] == "result"
    assert look["look"] == result["look"] == 0
    frozen = holdout.ids_digest(f"HOLD-c{k}" for k in range(len(CONFIRM)))
    # Before the look: the frozen list only. After it: eligibility.
    assert look["n_candidates"] == look["n_frozen"] == len(CONFIRM)
    assert look["candidates_sha256"] == frozen and "n_eligible" not in look
    assert result["n_eligible"] == len(CONFIRM), "only frozen window matches count"
    assert result["ids_sha256"] == frozen
    for k in ("timestamp", "git_commit", "model_sha256"):
        assert k in look
    assert result["n"] == len(CONFIRM)
    for k in ("log_loss", "log_loss_se", "auc", "accuracy", "accuracy_se", "ece"):
        assert k in result


def test_only_the_frozen_ids_are_scored(populated, tmp_path):
    """A window match that is not on the frozen list -- however it arrived --
    is not in the confirmation set."""
    _ingest(populated, "late", _iso(holdout.HOLDOUT_START + 7200),
            seen=holdout.FREEZE_SEEN_AT - 1)
    rc, lines, _ = _score(populated, tmp_path)
    assert rc == 0 and lines[1]["n_eligible"] == len(FROZEN)


def test_a_frozen_match_that_stops_being_eligible_is_dropped_and_counted(
        populated, tmp_path):
    w = _write(populated)
    w.execute("UPDATE matches SET data_quality = 'roster_4' WHERE match_id = 'HOLD-c1'")
    w.execute("DELETE FROM match_players WHERE match_id = 'HOLD-c2' AND puuid = 'r0'")
    w.commit()
    w.close()
    rc, lines, _ = _score(populated, tmp_path)
    assert rc == 0, "the window stays scorable"
    assert lines[0]["n_frozen"] == lines[1]["n_frozen"] == len(FROZEN)
    assert lines[1]["n_eligible"] == len(FROZEN) - 2
    assert lines[1]["dropped"] == {"flagged roster_4": 1, "roster no longer 5v5": 1}


def test_every_dropped_frozen_id_gets_exactly_one_reason(populated, tmp_path, monkeypatch):
    """n_frozen - n_eligible == sum of the reasons, even for a drop none of
    the named reasons explains: here eligibility gains a condition the
    reasons do not know about, so that drop must land in "other"."""
    w = _write(populated)
    w.execute("UPDATE matches SET data_quality = 'roster_4', mode = 'swiftplay' "
              "WHERE match_id = 'HOLD-c1'")                   # two faults, one reason
    w.execute("UPDATE matches SET map = 'Nowhere' WHERE match_id = 'HOLD-c3'")
    w.commit()
    w.close()
    monkeypatch.setattr(split, "TARGET_SQL", split.TARGET_SQL + " AND m.map != 'Nowhere'")
    rc, lines, scorer = _score(populated, tmp_path)
    look, result = lines
    assert result["n_frozen"] - result["n_eligible"] == sum(result["dropped"].values()) == 2
    assert result["dropped"] == {"flagged roster_4": 1, scorer.OTHER: 1}
    assert look["candidate_started_range"][0] is not None
    assert result["scored_started_max"] <= look["candidate_started_range"][1]


def test_nothing_before_the_look_line_reads_a_winner(populated, tmp_path, monkeypatch):
    """No outcome column is readable until the look line is on disk: an
    authorizer on the scorer's own connection denies the winner, the round
    counts, a player's won flag and every settled field of a live prediction,
    and lifts only once a look has been appended. A scorer that read
    eligibility (which needs a recorded winner) first would crash here, before
    writing anything -- and a refusal, which never reaches the look, must
    come back cleanly under the same deny, as its message says."""
    scorer = _load("score_holdout", ROOT / "tools" / "score_holdout.py")
    state = {"looked": False}
    real_connect, real_append = sqlite3.connect, holdout.append_look
    OUTCOME = {"winner", "rounds_blue", "rounds_red", "won", "own_won", "correct",
               "brier", "top_pick_hit", "settled_at"}

    def connect(*a, **k):
        conn = real_connect(*a, **k)
        if isinstance(conn, holdout.GuardedConnection):
            return conn                      # not the scorer's own connection
        conn.set_authorizer(lambda act, t, col, db, src: sqlite3.SQLITE_DENY
                            if act == sqlite3.SQLITE_READ and col in OUTCOME
                            and not state["looked"] else sqlite3.SQLITE_OK)
        return conn

    def append_look(*a, **k):
        state["looked"] = True
        return real_append(*a, **k)

    bundle = _bundle(populated, tmp_path / "model.joblib")
    monkeypatch.setattr(scorer.sqlite3, "connect", connect)
    monkeypatch.setattr(holdout, "append_look", append_look)
    for set_ in ("confirmation", "live"):
        state["looked"] = False
        ledger = tmp_path / f"{set_}.jsonl"
        assert scorer.main(["--set", set_, "--bundle", str(bundle), "--database",
                            str(populated), "--ledger", str(ledger),
                            "--min-coverage", "0", "--draws", "20"]) == 0
        assert [e["kind"] for e in holdout.read_ledger(ledger)] == ["look", "result"]
    state["looked"] = False
    ledger = tmp_path / "prospective.jsonl"
    assert scorer.main(["--set", "prospective", "--bundle", str(bundle), "--database",
                        str(populated), "--ledger", str(ledger)]) != 0
    assert not state["looked"] and not ledger.exists()


def test_a_lock_file_being_deleted_is_waited_for_not_an_error(tmp_path, monkeypatch):
    """On Windows, creating a file another writer is deleting raises
    PermissionError, not FileExistsError. The look lock must wait it out:
    it crashed one writer in 16 concurrent looks before this was handled."""
    import os
    real, calls = os.open, []

    def flaky(path, flags, *a):
        if str(path).endswith(".lock") and len(calls) < 2:
            calls.append(path)
            raise PermissionError(13, "Permission denied")
        return real(path, flags, *a)

    monkeypatch.setattr(os, "open", flaky)
    look = holdout.append_look({"set": "x"}, tmp_path / "ledger.jsonl")
    assert look["look"] == 0 and len(calls) == 2


def test_concurrent_looks_get_distinct_consecutive_numbers(tmp_path):
    import threading
    ledger = tmp_path / "ledger.jsonl"
    errors = []

    def look():
        try:
            holdout.append_look({"set": "x"}, ledger)
        except Exception as e:            # surfaced below, not lost in the thread
            errors.append(repr(e))

    for _ in range(3):                    # a race that shows only sometimes
        threads = [threading.Thread(target=look) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, errors
        ledger.unlink()
    threads = [threading.Thread(target=look) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    looks = [e["look"] for e in holdout.read_ledger(ledger)]
    assert sorted(looks) == list(range(16))
    assert not (tmp_path / "ledger.jsonl.lock").exists()
    holdout._append({"kind": "look", "look": 99}, ledger)        # a gap
    with pytest.raises(holdout.HoldoutViolation, match="numbers its looks"):
        holdout.append_look({"set": "x"}, ledger)


def test_a_tampered_frozen_list_is_refused(populated, tmp_path):
    import gzip
    path = holdout.CONFIRMATION_IDS
    path.write_bytes(gzip.compress(b"HOLD-c0\nHOLD-gap\n", mtime=0))
    rc, lines, _ = _score(populated, tmp_path)
    assert rc != 0 and lines == [], "refused before any look"


def test_the_committed_frozen_list_is_the_pinned_set():
    """reports/holdout_confirmation_ids.txt.gz hashes to the pinned constant."""
    ids = holdout.confirmation_ids()
    assert len(ids) == holdout.CONFIRMATION_N == len(set(ids))


def _epoch(**over):
    day = 86400
    base = {"train_end": holdout.VAL_END, "val_end": holdout.VAL_END + 25 * day,
            "development_end": holdout.PROSPECTIVE_START + 30 * day,
            "holdout_end": holdout.PROSPECTIVE_START + 40 * day,
            "prospective_start": holdout.PROSPECTIVE_START + 40 * day}
    return {**base, **over}


CLOSED = holdout.PROSPECTIVE_START + 35 * 86400


@pytest.fixture
def rollable(tmp_path, monkeypatch):
    """A closed prospective window, a shipped model, and a writer for one
    look/result pair -- by default the pair an epoch roll needs."""
    monkeypatch.setattr(holdout, "PROSPECTIVE_END", CLOSED)
    shipped = tmp_path / "model.joblib"
    shipped.write_bytes(b"the shipped model")
    import hashlib
    sha = hashlib.sha256(b"the shipped model").hexdigest()
    ledger = tmp_path / "ledger.jsonl"

    def write(look=None, **result):
        look = {"set": "prospective", "model_sha256": sha,
                "window": [holdout.PROSPECTIVE_START, CLOSED], **(look or {})}
        n = holdout.append_look(look, ledger)["look"]
        holdout.append_result(n, {"set": "prospective", "status": "scored",
                                  "n": holdout.MIN_PROSPECTIVE,
                                  "scored_started_min": holdout.PROSPECTIVE_START,
                                  "scored_started_max": CLOSED - 60, **result}, ledger)
    return ledger, shipped, write


def test_an_epoch_roll_is_allowed_after_a_qualifying_scored_look(rollable):
    """The positive control for every refusal below: each changes exactly one
    thing about this ledger."""
    ledger, shipped, write = rollable
    assert any("no qualifying" in p for p in
               holdout.validate_epoch(_epoch(), ledger, shipped)), "empty ledger"
    with pytest.raises(ValueError, match="epoch roll refused"):
        holdout.record_epoch_roll(_epoch(), ledger, shipped)
    write()
    assert holdout.validate_epoch(_epoch(), ledger, shipped) == []
    roll = holdout.record_epoch_roll(_epoch(), ledger, shipped)
    assert holdout.read_ledger(ledger)[-1] == roll
    assert roll["kind"] == "epoch_roll" and roll["to_epoch"] == holdout.EPOCH + 1
    assert roll["old"]["prospective_end"] == CLOSED


@pytest.mark.parametrize("look, result, why", [
    ({}, {"status": "error", "error": "ZeroDivisionError"}, "status 'error'"),
    ({}, {"status": "no scorable matches"}, "status 'no scorable matches'"),
    ({}, {"n": holdout.MIN_PROSPECTIVE - 1}, "below MIN_PROSPECTIVE"),
    ({}, {"epoch": holdout.EPOCH - 1}, f"from epoch {holdout.EPOCH - 1}"),
    ({}, {"set": "confirmation"}, "set 'confirmation'"),
    ({"model_sha256": "0" * 64}, {}, "is not the shipped model"),
    ({"window": [holdout.PROSPECTIVE_START, None]}, {}, "not the closed prospective"),
    ({}, {"scored_started_max": None}, "no scored start-time range"),
])
def test_an_epoch_roll_is_refused_without_a_qualifying_scored_look(
        rollable, look, result, why):
    ledger, shipped, write = rollable
    write(look, **result)
    problems = holdout.validate_epoch(_epoch(), ledger, shipped)
    assert any(why in p for p in problems), problems


def test_contamination_entries_neither_satisfy_nor_block_an_epoch_roll(rollable):
    """A contamination line records a look taken outside the scorer; however
    scored it looks, it is not the scored look a roll needs."""
    ledger, shipped, write = rollable
    holdout._append({"kind": "contamination", "look": 0, "epoch": holdout.EPOCH,
                     "set": "prospective", "status": "scored",
                     "n": 10 * holdout.MIN_PROSPECTIVE, "model_sha256": None,
                     "window": [holdout.PROSPECTIVE_START, CLOSED],
                     "scored_started_max": CLOSED - 60}, ledger)
    assert any("no qualifying" in p for p in
               holdout.validate_epoch(_epoch(), ledger, shipped))
    write()
    assert holdout.validate_epoch(_epoch(), ledger, shipped) == []


def test_the_scorers_own_prospective_look_is_what_an_epoch_roll_reads(
        populated, tmp_path, monkeypatch):
    """End to end: the key names score_holdout writes are the ones
    validate_epoch reads (MIN_PROSPECTIVE shrunk to the fixture's size)."""
    closed = holdout.PROSPECTIVE_START + 10 * 86400
    monkeypatch.setattr(holdout, "PROSPECTIVE_END", closed)
    monkeypatch.setattr(holdout, "MIN_PROSPECTIVE", 1)
    bundle = _bundle(populated, tmp_path / "model.joblib")
    rc, lines, _ = _score(populated, tmp_path, set_="prospective", bundle=bundle)
    assert rc == 0 and lines[1]["status"] == "scored", lines
    assert lines[0]["window"] == [holdout.PROSPECTIVE_START, closed]
    proposed = _epoch(train_end=holdout.TRAIN_END, val_end=holdout.TRAIN_END + 25 * 86400,
                      development_end=lines[1]["scored_started_max"])
    assert holdout.validate_epoch(proposed, tmp_path / "ledger.jsonl", bundle) == []
    assert any("past the last match" in p for p in holdout.validate_epoch(
        {**proposed, "development_end": lines[1]["scored_started_max"] + 1},
        tmp_path / "ledger.jsonl", bundle))


def test_an_epoch_roll_needs_the_prospective_window_closed_first(rollable, monkeypatch):
    ledger, shipped, write = rollable
    write()
    monkeypatch.setattr(holdout, "PROSPECTIVE_END", None)
    assert any("has no end" in p for p in holdout.validate_epoch(_epoch(), ledger, shipped))


@pytest.mark.parametrize("over, why", [
    ({"prospective_start": CLOSED - 1, "holdout_end": CLOSED - 1},
     "inside the already-scored prospective window"),
    ({"holdout_end": CLOSED - 86400}, "must reach that end"),
])
def test_an_epoch_roll_may_not_reuse_the_scored_prospective_window(rollable, over, why):
    """The next headline window starts at or after the old one's end, and the
    scored remainder becomes confirmation data, never prospective."""
    ledger, shipped, write = rollable
    write()
    assert holdout.validate_epoch(_epoch(), ledger, shipped) == []
    problems = holdout.validate_epoch(_epoch(**over), ledger, shipped)
    assert any(why in p for p in problems), problems


def test_an_epoch_roll_may_not_release_unscored_data(rollable):
    ledger, shipped, write = rollable
    write(scored_started_max=holdout.PROSPECTIVE_START + 10 * 86400)
    assert any("past the last match" in p for p in
               holdout.validate_epoch(_epoch(), ledger, shipped))


def test_an_epoch_roll_needs_the_shipped_model(rollable, tmp_path):
    ledger, shipped, write = rollable
    write()
    assert any("no shipped model" in p for p in
               holdout.validate_epoch(_epoch(), ledger, tmp_path / "absent.joblib"))


def test_a_closed_prospective_window_bounds_its_set(monkeypatch):
    monkeypatch.setattr(holdout, "PROSPECTIVE_END", CLOSED)
    assert holdout.window("prospective") == (holdout.PROSPECTIVE_START, CLOSED)
    assert holdout.which_set(CLOSED - 1) == "prospective"
    assert holdout.which_set(CLOSED) == "unused"
    where, params = holdout.set_clause("prospective")
    assert "<" in where and params == [holdout.PROSPECTIVE_START, CLOSED]


@pytest.mark.parametrize("over, why", [
    ({"val_end": holdout.VAL_END + 20 * 86400}, "validation spans"),
    ({"train_end": holdout.VAL_END + 30 * 86400}, "must increase"),
    ({"development_end": holdout.DEVELOPMENT_END - 1,
      "val_end": holdout.DEVELOPMENT_END - 2,
      "train_end": holdout.DEVELOPMENT_END - 30 * 86400}, "move past"),
    ({"prospective_start": None}, "missing"),
])
def test_an_epoch_roll_is_refused_when_its_boundaries_are_wrong(rollable, over, why):
    ledger, shipped, write = rollable
    write()
    assert any(why in p for p in holdout.validate_epoch(_epoch(**over), ledger, shipped))


def test_the_split_is_the_epochs_calendar_constants(populated):
    b = split.compute(holdout.open_development(populated))
    assert (b.train_end, b.val_end, b.development_end) == (
        holdout.TRAIN_END, holdout.VAL_END, holdout.DEVELOPMENT_END)
    assert (holdout.VAL_END - holdout.TRAIN_END) / 86400 >= holdout.MIN_VALIDATION_DAYS


def test_a_look_that_finds_nothing_or_crashes_is_still_ledgered(populated, tmp_path, monkeypatch):
    rc, lines, _ = _score(populated, tmp_path, "--min-coverage", "11")
    assert rc != 0 and [e["kind"] for e in lines] == ["look", "result"]
    assert lines[1]["status"] == "no scorable matches"

    scorer = _load("score_holdout", ROOT / "tools" / "score_holdout.py")
    monkeypatch.setattr(scorer, "score_model", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        scorer.main(["--set", "confirmation", "--bundle", str(tmp_path / "model.joblib"),
                     "--database", str(populated), "--ledger", str(tmp_path / "ledger.jsonl")])
    lines = holdout.read_ledger(tmp_path / "ledger.jsonl")
    assert lines[-2]["kind"] == "look" and lines[-1]["status"] == "error"


def test_the_prospective_set_is_refused_below_its_minimum(populated, tmp_path):
    rc, lines, _ = _score(populated, tmp_path, set_="prospective")
    assert rc != 0 and lines == [], "a refusal reads nothing and records nothing"


def test_a_bundle_without_its_boundaries_is_refused(populated, tmp_path):
    bare = _bundle(populated, tmp_path / "bare.joblib", boundaries=None)
    rc, lines, _ = _score(populated, tmp_path, bundle=bare)
    assert rc != 0 and lines == []


def test_real_data_cannot_be_sent_to_a_throwaway_ledger(populated, tmp_path, monkeypatch):
    # The configured database, under any ledger but the real one.
    monkeypatch.setenv("DATABASE_PATH", str(populated))
    scorer = _load("score_holdout", ROOT / "tools" / "score_holdout.py")
    ledger = tmp_path / "elsewhere.jsonl"
    bundle = _bundle(populated, tmp_path / "model.joblib")
    assert scorer.main(["--set", "confirmation", "--bundle", str(bundle),
                        "--ledger", str(ledger)]) != 0
    assert not ledger.exists()
    # A copy elsewhere is refused too once the database is real-sized.
    monkeypatch.delenv("DATABASE_PATH")
    rc, lines, _ = _score(populated, tmp_path, bundle=bundle, real_min=len(DEV))
    assert rc != 0 and lines == []


def test_real_data_cannot_be_scored_off_the_record_through_the_live_set(
        populated, tmp_path):
    """The live set never reaches MIN_PROSPECTIVE, so the real-data test is
    on the size of the whole database, not of the set asked for."""
    rc, lines, _ = _score(populated, tmp_path, set_="live", real_min=len(DEV))
    assert rc != 0 and lines == []


def test_the_dashboards_live_predictions_are_scored_only_as_a_ledgered_look(populated, tmp_path):
    rc, lines, _ = _score(populated, tmp_path, set_="live")
    assert [e["kind"] for e in lines] == ["look", "result"]
    assert lines[0]["n_candidates"] == 1 and lines[1]["n_eligible"] == 1
    assert lines[1]["n"] == 1


def test_the_ledger_records_the_contamination_as_look_zero():
    looks = [e for e in holdout.read_ledger(holdout.LEDGER)
             if e.get("kind") in holdout.LOOK_KINDS]
    assert looks, "reports/holdout_ledger.jsonl is missing or empty"
    first = looks[0]
    assert first["look"] == 0 and first["kind"] == "contamination"
    assert first["window"] == [holdout.HOLDOUT_START, holdout.HOLDOUT_END]
    assert [e["look"] for e in looks] == list(range(len(looks))), (
        "looks must be numbered consecutively; a gap means one was removed")
    # Look #1: the in-match builder's raw-format probing, which printed a
    # holdout-period match and counted the matches past the development end.
    second = looks[1]
    assert second["kind"] == "contamination" and second["n"] == 30523
    assert second["window"] == [holdout.DEVELOPMENT_END, None]


# --- single-bundle mode, as it was before paired mode ----------------------

SINGLE_LOOK_KEYS = {"look", "kind", "epoch", "look_id", "timestamp", "set",
                    "n_candidates", "candidates_sha256", "window",
                    "candidate_started_range", "n_frozen", "git_commit", "git_dirty",
                    "model", "model_sha256", "norms_as_of", "note"}
SINGLE_RESULT_KEYS = {"look", "kind", "epoch", "set", "n_eligible", "ids_sha256",
                      "n_frozen", "dropped", "status", "min_coverage",
                      "scored_started_min", "scored_started_max", "n", "n_days",
                      "log_loss", "log_loss_se", "auc", "auc_se", "accuracy",
                      "accuracy_se", "ece", "ece_se"}


def test_single_bundle_mode_keeps_its_ledger_shape_and_output(populated, tmp_path, capsys):
    """Paired mode added fields to paired looks only: a single-bundle look
    writes exactly the keys it wrote before, scores one model, and prints no
    verdict."""
    rc, lines, _ = _score(populated, tmp_path)
    assert rc == 0
    look, result = lines
    assert set(look) == SINGLE_LOOK_KEYS
    assert set(result) == SINGLE_RESULT_KEYS
    assert look["model_sha256"] is not None and look["model"] == "logistic regression"
    out = capsys.readouterr().out
    assert "CONFIRMED" not in out and "paired" not in out
    assert f"  {len(CONFIRM):,} scored over" in out


# --- paired mode -------------------------------------------------------------
#
# One invocation scores an incumbent and a candidate on the same matches, as
# ONE ledgered look, and decides CONFIRMED / NOT CONFIRMED by a rule named on
# the command line. Nothing per match is written or printed.

# Nine days of three confirmation matches each (Red, Red, Blue), so the
# scored matches span the 8 calendar days a 7-day moving block needs.
WIDE = [(f"HOLD-w{day}-{k}", _iso(holdout.HOLDOUT_START + 3600 + day * 86400 + k * 600),
         ("Red", "Red", "Blue")[k]) for day in range(9) for k in range(3)]


@pytest.fixture
def wide(db, tmp_path, monkeypatch):
    _freeze(tmp_path / "wide.txt.gz", [w[0] for w in WIDE], monkeypatch)
    for i, when in enumerate(DEV):
        _ingest(db, f"dev{i}", when, winner="Blue" if i % 3 else "Red")
    for mid, when, winner in WIDE:
        _ingest(db, mid, when, winner=winner, seen=holdout.FREEZE_SEEN_AT - 100)
    return db


def _scorer():
    return _load("score_holdout", ROOT / "tools" / "score_holdout.py")


def _sha(path):
    import hashlib
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def _pair(db_path, tmp_path, inc, cand, *extra, rule="gain-over-2se",
          ledger="paired.jsonl", scorer=None, set_name="confirmation"):
    """A paired look, pinning each file by its own sha256."""
    scorer = scorer or _scorer()
    path = tmp_path / ledger
    argv = ["--set", set_name, "--incumbent", str(inc), "--candidate", str(cand),
            "--incumbent-sha256", _sha(inc), "--candidate-sha256", _sha(cand),
            "--database", str(db_path), "--ledger", str(path),
            "--min-coverage", "0", "--draws", "20", *extra]
    if rule:
        argv += ["--confirm-rule", rule]
    rc = scorer.main(argv)
    return rc, holdout.read_ledger(path), scorer


def _on_holdout(conn):
    """True on the scorer's own connection, False on the rehearsal's
    development connection: a fault planted for the look must not fire in
    the pre-look rehearsal (which would turn it into a refusal)."""
    return not isinstance(conn, holdout.GuardedConnection)


def _deny_outcomes_until_a_look(monkeypatch, scorer):
    """The scorer's own connection refuses every outcome column until a look
    has been appended (the pattern of the single-mode test above)."""
    state = {"looked": False}
    real_connect, real_append = sqlite3.connect, holdout.append_look
    OUTCOME = {"winner", "rounds_blue", "rounds_red", "won", "own_won", "correct",
               "brier", "top_pick_hit", "settled_at"}

    def connect(*a, **k):
        conn = real_connect(*a, **k)
        if isinstance(conn, holdout.GuardedConnection):
            return conn
        conn.set_authorizer(lambda act, t, col, db, src: sqlite3.SQLITE_DENY
                            if act == sqlite3.SQLITE_READ and col in OUTCOME
                            and not state["looked"] else sqlite3.SQLITE_OK)
        return conn

    def append_look(*a, **k):
        state["looked"] = True
        return real_append(*a, **k)

    monkeypatch.setattr(scorer.sqlite3, "connect", connect)
    monkeypatch.setattr(holdout, "append_look", append_look)
    return state


def test_a_paired_look_is_one_look_line_naming_both_bundles_written_first(
        populated, tmp_path, monkeypatch):
    """One invocation, one look line, before any outcome is readable: the
    winner and every other outcome column are denied until the look is
    appended. The line names both bundles (path, sha256, feature set), the
    rule, the commit and dirty flag -- and leaves model_sha256 empty, so a
    paired look is never the shipped-model look an epoch roll reads."""
    inc = _bundle(populated, tmp_path / "inc.joblib", p_blue=0.5)
    cand = _bundle(populated, tmp_path / "cand.joblib", p_blue=0.3)
    scorer = _scorer()
    state = _deny_outcomes_until_a_look(monkeypatch, scorer)
    rc, lines, _ = _pair(populated, tmp_path, inc, cand, scorer=scorer)
    assert rc == 0 and state["looked"]
    assert [e["kind"] for e in lines] == ["look", "result"]
    look, result = lines
    assert look["look"] == result["look"] == 0
    assert look["mode"] == "paired" and look["set"] == "confirmation"
    for role, path in (("incumbent", inc), ("candidate", cand)):
        assert look[role]["path"] == str(path.resolve())
        assert look[role]["sha256"] == _sha(path)
        assert look[role]["feature_set"] == "v1"
        assert look[role]["n_columns"] == 4
    assert look["incumbent"]["sha256"] != look["candidate"]["sha256"]
    assert look["confirm_rule"] == "gain-over-2se" and look["confirm_se_multiple"] == 2.0
    for k in ("git_commit", "git_dirty", "timestamp", "candidates_sha256", "n_frozen"):
        assert k in look
    assert look["model_sha256"] is None and "n_eligible" not in look
    assert look["repeat_look"] is False
    assert look["code_sha256"] == {rel: _sha(ROOT / rel) for rel in (
        "tools/score_holdout.py", "tools/gate.py", "valwr/model/evaluate.py")}
    assert result["mode"] == "paired" and result["status"] == "scored"

    # A refused pair -- here a candidate that cannot prove where it was
    # fitted -- reads no outcome and writes nothing, under the same deny.
    state["looked"] = False
    bare = _bundle(populated, tmp_path / "bare.joblib", boundaries=None)
    rc, lines, _ = _pair(populated, tmp_path, inc, bare, ledger="refused.jsonl",
                         scorer=scorer)
    assert rc != 0 and lines == [] and not state["looked"]
    assert not (tmp_path / "refused.jsonl").exists()


def test_a_paired_look_that_crashes_is_still_one_ledgered_look(
        populated, tmp_path, monkeypatch, capsys):
    inc = _bundle(populated, tmp_path / "inc.joblib", p_blue=0.5)
    cand = _bundle(populated, tmp_path / "cand.joblib", p_blue=0.3)
    scorer = _scorer()
    real, calls = scorer.paired_frame, []

    def second_build_crashes(conn, *a, **k):
        if _on_holdout(conn):
            calls.append(1)
            if len(calls) == 2:
                raise ZeroDivisionError("division by zero")
        return real(conn, *a, **k)

    monkeypatch.setattr(scorer, "paired_frame", second_build_crashes)
    with pytest.raises(ZeroDivisionError):
        _pair(populated, tmp_path, inc, cand, scorer=scorer)
    lines = holdout.read_ledger(tmp_path / "paired.jsonl")
    assert [e["kind"] for e in lines] == ["look", "result"]
    assert lines[1]["status"] == "error" and "ZeroDivisionError" in lines[1]["error"]
    assert "NOT CONFIRMED" in capsys.readouterr().out
    monkeypatch.setattr(scorer, "paired_frame", real)
    # The crashed look counts as this set's paired look: a second one in the
    # epoch is refused unless it says it is one.
    rc, lines, _ = _pair(populated, tmp_path, inc, cand, scorer=scorer)
    assert rc != 0 and len(lines) == 2
    assert "--repeat-look" in capsys.readouterr().out
    rc, lines, _ = _pair(populated, tmp_path, inc, cand, "--repeat-look", scorer=scorer)
    assert rc == 0
    assert [e["look"] for e in lines if e["kind"] == "look"] == [0, 1], (
        "the crashed look counts: the next one is #1")
    assert lines[0]["repeat_look"] is False and lines[2]["repeat_look"] is True


def test_identical_bundles_give_exactly_zero_gain_and_are_not_confirmed(wide, tmp_path):
    inc = _bundle(wide, tmp_path / "inc.joblib")
    rc, lines, _ = _pair(wide, tmp_path, inc, inc)
    assert rc == 0
    r = lines[1]
    assert r["paired"]["gain"] == 0.0
    assert r["incumbent"] == r["candidate"]
    assert r["n"] == len(WIDE) and r["dropped_from_pair"] == {
        "scored by the incumbent only": 0, "scored by the candidate only": 0}
    assert r["verdict"] == "NOT CONFIRMED" and r["verdict_reason"].startswith("contradicted")


def test_a_planted_better_candidate_gains_with_the_right_sign(wide, tmp_path, capsys):
    """Incumbent says 0.5 for every match; the candidate says 1/3 for Blue,
    and Blue won one match in three. The gain is computable by hand, positive,
    CONFIRMED (every day is alike, so both SEs are ~0); swapping the roles
    negates it and is NOT CONFIRMED."""
    coin = _bundle(wide, tmp_path / "coin.joblib", p_blue=0.5)
    sharp = _bundle(wide, tmp_path / "sharp.joblib", p_blue=1 / 3)
    y = np.array([w[2] == "Blue" for w in WIDE], dtype=float)
    expected = float(np.mean(np.log(2) + y * np.log(1 / 3) + (1 - y) * np.log(2 / 3)))
    assert expected > 0.05

    scorer = _scorer()
    scorer.MIN_REPORT_CELL = 1
    rc, lines, _ = _pair(wide, tmp_path, coin, sharp, scorer=scorer)
    assert rc == 0
    r, p = lines[1], lines[1]["paired"]
    assert p["gain"] == pytest.approx(expected, rel=1e-9)
    assert r["candidate"]["log_loss"] < r["incumbent"]["log_loss"]
    assert p["n_days"] == 9 and p["span_days"] == 9
    assert p["se_day"] is not None and p["se_block"] is not None
    assert len(p["per_day"]) == 9 and all(d["n"] == 3 for d in p["per_day"])
    assert sum(d["n"] * d["gain"] for d in p["per_day"]) / r["n"] == pytest.approx(expected)
    assert r["verdict"] == "CONFIRMED"
    assert "CONFIRMED under gain-over-2se" in capsys.readouterr().out

    rc, lines, _ = _pair(wide, tmp_path, sharp, coin, ledger="swapped.jsonl")
    assert rc == 0
    assert lines[1]["paired"]["gain"] == pytest.approx(-expected, rel=1e-9)
    assert lines[1]["verdict"] == "NOT CONFIRMED"
    assert lines[1]["verdict_reason"].startswith("contradicted")


def test_a_window_too_short_for_the_block_se_is_not_confirmed(populated, tmp_path, capsys):
    """The fixture's confirmation matches span 6 days, under the 8 a 7-day
    moving block needs. The gain is positive and the day SE is zero, but the
    rule needs both SEs: NOT CONFIRMED, and the tool says why."""
    inc = _bundle(populated, tmp_path / "inc.joblib", p_blue=0.5)
    cand = _bundle(populated, tmp_path / "cand.joblib", p_blue=0.3)
    rc, lines, _ = _pair(populated, tmp_path, inc, cand)
    assert rc == 0
    p, r = lines[1]["paired"], lines[1]
    assert p["gain"] > 0 and p["se_block"] is None and p["se_day"] is not None
    assert p["se"] is None, "no combined SE the rule could not use"
    assert p["span_days"] == len(CONFIRM)
    assert r["verdict"] == "NOT CONFIRMED" and "7-day block" in r["verdict_reason"]
    out = capsys.readouterr().out
    assert f"span {len(CONFIRM)} calendar days" in out and "NOT CONFIRMED" in out


def test_a_paired_look_scores_both_models_on_the_same_matches(wide, tmp_path, monkeypatch):
    """A match one model kept and the other did not is dropped from the
    comparison and counted; both models' metrics are on the shared matches.
    And the two builds must agree on every shared match's target."""
    inc = _bundle(wide, tmp_path / "inc.joblib", p_blue=0.5, role="incumbent")
    cand = _bundle(wide, tmp_path / "cand.joblib", p_blue=1 / 3, role="candidate")
    scorer = _scorer()
    real = scorer.paired_frame

    def candidate_loses_one(conn, matches, bundle, min_coverage, **k):
        df, why = real(conn, matches, bundle, min_coverage, **k)
        if bundle.get("test_role") == "candidate":
            df = df.iloc[1:]
        return df, why

    monkeypatch.setattr(scorer, "paired_frame", candidate_loses_one)
    rc, lines, _ = _pair(wide, tmp_path, inc, cand, scorer=scorer)
    assert rc == 0
    r = lines[1]
    n = len(WIDE) - 1
    assert r["kept"] == {"incumbent": len(WIDE), "candidate": n}
    assert r["dropped_from_pair"] == {"scored by the incumbent only": 1,
                                      "scored by the candidate only": 0}
    assert r["n"] == r["incumbent"]["n"] == r["candidate"]["n"] == n
    assert sum(d["n"] for d in r["paired"]["per_day"]) == n

    def candidate_disagrees(conn, matches, bundle, min_coverage, **k):
        df, why = real(conn, matches, bundle, min_coverage, **k)
        if bundle.get("test_role") == "candidate" and _on_holdout(conn):
            df = df.copy()
            df.iloc[0, df.columns.get_loc("target")] = 1 - df["target"].iloc[0]
        return df, why

    monkeypatch.setattr(scorer, "paired_frame", candidate_disagrees)
    with pytest.raises(ValueError, match="disagree"):
        _pair(wide, tmp_path, inc, cand, ledger="clash.jsonl", scorer=scorer)
    err = holdout.read_ledger(tmp_path / "clash.jsonl")[-1]
    assert err["status"] == "error" and "1 of 27 shared" in err["error"]
    assert "HOLD" not in err["error"], "an error message names no match"


def test_a_paired_look_writes_and_prints_nothing_per_match(
        populated, tmp_path, monkeypatch, capsys):
    """Every per-match value of the run -- both models' probabilities and log
    losses, and the gains -- is recorded as it is computed, then looked for in
    the ledger and the output: none may appear. No file is written but the
    ledger (and its lock), anywhere a Python write would go, in the scratch
    tree, the working directory or reports/. The fixture has ONE match per
    day, so an unwithheld per-day gain would be a per-match value."""
    import builtins
    import io
    import json
    import os

    from valwr.model import evaluate, serving
    inc = _bundle(populated, tmp_path / "inc.joblib", seed=0)
    cand = _bundle(populated, tmp_path / "cand.joblib", seed=1)
    ledger = tmp_path / "paired.jsonl"
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)

    seen = []
    real_probs = serving.probabilities

    def probabilities(bundle, frame):
        # The fixture's features barely move from match to match, so a real
        # model's per-match values would all round to their mean. Spread them
        # out (distinct and far apart per model) so a leak cannot hide.
        real_probs(bundle, frame)
        if frame["started_at"].min() < holdout.DEVELOPMENT_END:
            return real_probs(bundle, frame)          # the pre-look rehearsal
        n = len(frame)
        # Irrational offsets: no value has a short repr ("0.31") that would
        # turn up inside an unrelated aggregate.
        p = (np.linspace(0.2, 0.8, n) + np.pi / 1e4 if not seen
             else np.linspace(0.74, 0.31, n) + np.e / 1e4)
        seen.append((frame["target"].to_numpy(float), p))
        return p

    writes = []
    real_open, real_io_open, real_os_open = builtins.open, io.open, os.open

    def _mode(args, kwargs):
        return kwargs.get("mode", args[0] if args else "r")

    def opener(real):
        def wrapped(file, *args, **kwargs):
            if isinstance(file, (str, os.PathLike)) and set(str(_mode(args, kwargs))) & set("wax+"):
                writes.append(pathlib.Path(file).resolve())
            return real(file, *args, **kwargs)
        return wrapped

    def os_open(path, flags, *a, **k):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT):
            writes.append(pathlib.Path(path).resolve())
        return real_os_open(path, flags, *a, **k)

    def tree(*roots):
        # Not SQLite's own -shm, its index of the write-ahead log: opening the
        # database to read it touches that file on Linux, and it holds no rows.
        return {str(p): (p.stat().st_size, p.stat().st_mtime_ns)
                for r in roots for p in r.rglob("*")
                if p.is_file() and not p.name.endswith(".db-shm")}

    before = tree(tmp_path, ROOT / "reports")
    scorer = _scorer()
    with monkeypatch.context() as mp:
        mp.setattr(serving, "probabilities", probabilities)
        mp.setattr(builtins, "open", opener(real_open))
        mp.setattr(io, "open", opener(real_io_open))
        mp.setattr(os, "open", os_open)
        rc = scorer.main(["--set", "confirmation", "--incumbent", str(inc),
                          "--candidate", str(cand), "--incumbent-sha256", _sha(inc),
                          "--candidate-sha256", _sha(cand), "--database", str(populated),
                          "--ledger", str(ledger), "--min-coverage", "0", "--draws", "20",
                          "--confirm-rule", "gain-over-2se"])
    assert rc == 0
    out = capsys.readouterr().out

    assert {w for w in writes} <= {ledger.resolve(), pathlib.Path(str(ledger) + ".lock").resolve()}
    after = tree(tmp_path, ROOT / "reports")
    changed = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    assert changed == {str(ledger)}, changed

    (y, p_i), (_, p_c) = seen
    n = len(y)
    assert n == len(CONFIRM)
    ll_i, ll_c = evaluate.per_match_log_loss(y, p_i), evaluate.per_match_log_loss(y, p_c)
    per_match = np.concatenate([p_i, p_c, ll_i, ll_c, ll_i - ll_c])
    assert len(set(np.round(per_match, 9))) == len(per_match), (
        "precondition: every per-match value is distinct, so a leak shows")

    floats = []

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, float):
            floats.append(x)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            assert not (len(x) >= n and all(isinstance(v, float) for v in x)), (
                "a list of numbers as long as the scored matches")
            for v in x:
                walk(v)

    text = ledger.read_text(encoding="utf-8")
    for line in text.splitlines():
        walk(json.loads(line))
    leaked = [v for v in per_match if any(abs(v - f) < 1e-12 for f in floats)]
    assert not leaked, f"{len(leaked)} per-match values in the ledger"
    for v in per_match:
        for s in (repr(float(v)), f"{v:.6f}", f"{v:+.5f}"):
            assert s not in out, f"a per-match value printed: {s}"
    assert "HOLD" not in text and "HOLD" not in out, "no match id is written or printed"
    assert "withheld" in out


# Bundle defects that pass every check on the bundle's own fields and would
# crash only once matches are built and scored: the pre-look rehearsal on
# development matches turns each into a refusal.
DEFECTS = {
    "candidate without roles": lambda b: b.pop("roles"),
    "candidate without prior_rate": lambda b: b.pop("prior_rate"),
    "candidate norms not a Norms": lambda b: b.__setitem__("norms", {}),
    "candidate one column more than fitted": lambda b: b.__setitem__(
        "columns", b["columns"] + [fb.feature_names()[5]]),
    "candidate estimator unfitted": lambda b: b["estimators"].__setitem__(
        "logistic", __import__("sklearn.linear_model", fromlist=["x"]).LogisticRegression()),
}


@pytest.mark.parametrize("case", [
    "incumbent only", "candidate only", "with --bundle", "live set",
    "no confirm rule", "rule without a pair", "incumbent unbounded",
    "candidate unbounded", "candidate fitted past the development end",
    "candidate column not built", "candidate not servable",
    "no incumbent sha256", "no candidate sha256", "shas swapped",
    "candidate sha256 wrong", "sha256 without a pair", "repeat-look without a pair",
    *DEFECTS,
])
def test_a_refused_paired_invocation_reads_and_records_nothing(
        populated, tmp_path, case, capsys):
    import joblib
    good = _bundle(populated, tmp_path / "good.joblib")
    other = _bundle(populated, tmp_path / "other.joblib", seed=3)
    bare = _bundle(populated, tmp_path / "bare.joblib", boundaries=None)
    late = joblib.load(good)
    late["norms_as_of"] = holdout.DEVELOPMENT_END + 1
    joblib.dump(late, tmp_path / "late.joblib")
    odd = _bundle(populated, tmp_path / "odd.joblib",
                  columns=fb.feature_names()[:3] + ["d_not_a_feature"])
    mute = joblib.load(good)
    mute["best"] = "gradient boosting"           # holds no gbm to serve it with
    joblib.dump(mute, tmp_path / "mute.joblib")
    bad = joblib.load(good)
    if case in DEFECTS:
        DEFECTS[case](bad)
    joblib.dump(bad, tmp_path / "bad.joblib")
    ledger = tmp_path / "refused.jsonl"
    base = ["--database", str(populated), "--ledger", str(ledger), "--min-coverage", "0",
            "--draws", "20"]
    rule = ["--confirm-rule", "gain-over-2se"]

    def pinned(inc, cand, *rest):
        return ["--set", "confirmation", "--incumbent", str(inc), "--candidate", str(cand),
                "--incumbent-sha256", _sha(inc), "--candidate-sha256", _sha(cand),
                *rest, *rule]

    argv = {
        "incumbent only": ["--set", "confirmation", "--incumbent", str(good),
                           "--incumbent-sha256", _sha(good), *rule],
        "candidate only": ["--set", "confirmation", "--candidate", str(good),
                           "--candidate-sha256", _sha(good), *rule],
        "with --bundle": pinned(good, other, "--bundle", str(good)),
        "live set": ["--set", "live", *pinned(good, other)[2:]],
        "no confirm rule": pinned(good, other)[:-2],
        "rule without a pair": ["--set", "confirmation", "--bundle", str(good), *rule],
        "incumbent unbounded": pinned(bare, good),
        "candidate unbounded": pinned(good, bare),
        "candidate fitted past the development end": pinned(good, tmp_path / "late.joblib"),
        "candidate column not built": pinned(good, odd),
        "candidate not servable": pinned(good, tmp_path / "mute.joblib"),
        "no incumbent sha256": [a for a in pinned(good, other)
                                if a not in ("--incumbent-sha256", _sha(good))],
        "no candidate sha256": [a for a in pinned(good, other)
                                if a not in ("--candidate-sha256", _sha(other))],
        "shas swapped": ["--set", "confirmation", "--incumbent", str(good),
                         "--candidate", str(other), "--incumbent-sha256", _sha(other),
                         "--candidate-sha256", _sha(good), *rule],
        "candidate sha256 wrong": ["--set", "confirmation", "--incumbent", str(good),
                                   "--candidate", str(other), "--incumbent-sha256",
                                   _sha(good), "--candidate-sha256", "0" * 64, *rule],
        "sha256 without a pair": ["--set", "confirmation", "--bundle", str(good),
                                  "--incumbent-sha256", _sha(good)],
        "repeat-look without a pair": ["--set", "confirmation", "--bundle", str(good),
                                       "--repeat-look"],
        **{d: pinned(good, tmp_path / "bad.joblib") for d in DEFECTS},
    }[case]
    assert _scorer().main([*argv, *base]) != 0
    assert not ledger.exists(), "a refusal is not a look"
    out = capsys.readouterr().out
    assert "refused:" in out and "nothing was recorded" in out
    why = {"incumbent only": "needs both --incumbent and --candidate",
           "candidate only": "needs both --incumbent and --candidate",
           "with --bundle": "--bundle is single-bundle mode",
           "live set": "it has no bundles to pair",
           "no confirm rule": "needs --confirm-rule",
           "rule without a pair": "belong to a paired look",
           "incumbent unbounded": "the incumbent bundle: the bundle does not record",
           "candidate unbounded": "the candidate bundle: the bundle does not record",
           "candidate fitted past the development end":
               "the candidate bundle: the bundle was fitted past",
           "candidate column not built": "are not built by build_match",
           "candidate not servable": "does not hold what serving needs",
           "no incumbent sha256": "needs --incumbent-sha256",
           "no candidate sha256": "--candidate-sha256, so neither",
           "shas swapped": "the incumbent bundle: its sha256 is",
           "candidate sha256 wrong": "the candidate bundle: its sha256 is",
           "sha256 without a pair": "belong to a paired look",
           "repeat-look without a pair": "belong to a paired look"}.get(case)
    if case in DEFECTS:
        assert "rehearsal" in out and "No holdout outcome" in out
    else:
        assert why in out, out
        assert "rehearsal" not in out, "refused by its own check, before the rehearsal"


def test_a_paired_look_is_refused_if_the_gate_cannot_be_loaded(
        populated, tmp_path, monkeypatch, capsys):
    """The paired SEs come from tools/gate.py; it is loaded before the look
    line, so failing to load it is a refusal, not a spent look."""
    inc = _bundle(populated, tmp_path / "inc.joblib")
    scorer = _scorer()

    def broken():
        raise ImportError("no gate")

    monkeypatch.setattr(scorer, "_gate", broken)
    rc, lines, _ = _pair(populated, tmp_path, inc, inc, scorer=scorer)
    assert rc != 0 and lines == []
    out = capsys.readouterr().out
    assert "tools/gate.py" in out and "cannot be loaded" in out and "rehearsal" not in out
    assert not (tmp_path / "paired.jsonl").exists()


# --- the review's findings: what each guard is for -------------------------

@pytest.mark.parametrize("se_day, se_block", [(0.001, 0.002), (0.002, 0.001)])
def test_the_rule_uses_the_larger_se_and_twice_it(se_day, se_block):
    """gain-over-2se with SEs 0.001 and 0.002 (either way round): only a gain
    above 2 x 0.002 = 0.004 is CONFIRMED. A gain between 2 x the smaller and
    2 x the larger, or between 1 x and 2 x the larger, or below 1 x, is
    positive but NOT CONFIRMED: directionally consistent."""
    judge = _scorer().judge
    for gain in (0.0041, 0.01):
        assert judge("gain-over-2se", gain, se_day, se_block)[0] == "CONFIRMED", gain
    for gain in (0.003, 0.0025, 0.004, 0.0015, 1e-6):
        verdict, why = judge("gain-over-2se", gain, se_day, se_block)
        assert verdict == "NOT CONFIRMED", gain
        assert why.startswith("directionally consistent"), (gain, why)
        assert "0.00400" in why, why
    for gain in (0.0, -0.003):
        verdict, why = judge("gain-over-2se", gain, se_day, se_block)
        assert verdict == "NOT CONFIRMED" and why.startswith("contradicted")
    for a, b in ((float("nan"), se_block), (se_day, float("nan"))):
        verdict, why = judge("gain-over-2se", 1.0, a, b)
        assert verdict == "NOT CONFIRMED" and "not computable" in why


def _frame_and_p(db_path, bundle_path, ids, state_from=None):
    """Independently of the scorer: build the matches with a bundle's (or
    `state_from`'s) norms, prior and roles, and apply its logistic weights by
    hand. Returns (frame, P(blue))."""
    b = joblib.load(bundle_path)
    s = joblib.load(state_from) if state_from else b
    conn = sqlite3.connect(schema.uri(db_path), uri=True)
    conn.row_factory = sqlite3.Row
    marks = ",".join("?" * len(ids))
    matches = conn.execute(f"SELECT * FROM matches WHERE match_id IN ({marks}) "
                           "ORDER BY started_at, match_id", ids).fetchall()
    rows = fb.build_rows(conn, matches, s["norms"], s["prior_rate"], s["roles"],
                         min_coverage=0, verbose=False, cache={})
    conn.close()
    frame = fb.to_frame(rows).sort_values(["started_at", "match_id"]).reset_index(drop=True)
    lr = b["estimators"]["logistic"]
    z = frame[b["columns"]].to_numpy(float) @ lr.coef_[0] + lr.intercept_[0]
    return frame, 1 / (1 + np.exp(-z))


def test_each_bundle_is_built_with_its_own_state_and_scored_on_its_own_frame(
        wide, tmp_path):
    """Two bundles with different norms, prior and roles, both using every
    base column with random weights. The gain is computed here by hand --
    each bundle's frame built with its own state, its weights applied to its
    own frame -- and must equal the scorer's. Building both frames with the
    incumbent's state, or scoring the candidate on the incumbent's frame,
    gives a different number (checked as a precondition)."""
    from valwr.model import evaluate
    cols = fb.feature_names()
    inc = _bundle(wide, tmp_path / "inc.joblib", seed=4, columns=cols)
    cand = _bundle(wide, tmp_path / "cand.joblib", seed=5, columns=cols,
                   norms_cutoff=normalize.parse_started_at(DEV[12]), prior_rate=0.62,
                   roles={"Jett": "Controller"})
    ids = [w[0] for w in WIDE]
    f_i, p_i = _frame_and_p(wide, inc, ids)
    f_c, p_c = _frame_and_p(wide, cand, ids)
    _, p_c_on_inc_frame = _frame_and_p(wide, cand, ids, state_from=inc)
    assert list(f_i["match_id"]) == list(f_c["match_id"]) and set(f_i["match_id"]) == set(ids)
    y = f_i["target"].to_numpy(int)
    assert np.all(y == f_c["target"].to_numpy(int))
    expected = float(np.mean(evaluate.per_match_log_loss(y, p_i)
                             - evaluate.per_match_log_loss(y, p_c)))
    wrong = float(np.mean(evaluate.per_match_log_loss(y, p_i)
                          - evaluate.per_match_log_loss(y, p_c_on_inc_frame)))
    assert np.std(p_i) > 0 and np.std(p_c) > 0, "precondition: predictions vary"
    assert abs(expected - wrong) > 1e-6, (
        "precondition: the candidate's state changes its frame, so the "
        "incumbent's state or frame would give another gain")

    # Built in chunks of 10 (three per build, sharing one cache), against the
    # unchunked builds above: chunking must not change a feature.
    scorer = _scorer()
    scorer.PROGRESS_CHUNK = 10
    rc, lines, _ = _pair(wide, tmp_path, inc, cand, scorer=scorer)
    assert rc == 0
    assert lines[1]["n"] == len(WIDE)
    assert lines[1]["paired"]["gain"] == pytest.approx(expected, rel=1e-9, abs=1e-12)
    assert lines[1]["incumbent"]["log_loss"] == pytest.approx(
        float(np.mean(evaluate.per_match_log_loss(y, p_i))), rel=1e-9)
    assert lines[1]["candidate"]["log_loss"] == pytest.approx(
        float(np.mean(evaluate.per_match_log_loss(y, p_c))), rel=1e-9)


def test_the_scored_bundle_is_the_one_whose_bytes_were_hashed(wide, tmp_path, monkeypatch):
    """The file is read once: its bytes are hashed against the given sha256
    and loaded from those same bytes. Here the bytes read are the incumbent's
    (so its sha256 is the one given) while the path on disk holds another
    model: the look must score the bytes that were hashed -- an exact zero
    gain against the incumbent -- not whatever the path holds."""
    inc = _bundle(wide, tmp_path / "inc.joblib", p_blue=0.5)
    cand = _bundle(wide, tmp_path / "cand.joblib", p_blue=0.3)
    hashed = inc.read_bytes()
    real_read = pathlib.Path.read_bytes

    def read_bytes(self):
        return hashed if self.resolve() == cand.resolve() else real_read(self)

    scorer = _scorer()
    path = tmp_path / "paired.jsonl"
    monkeypatch.setattr(pathlib.Path, "read_bytes", read_bytes)
    rc = scorer.main(["--set", "confirmation", "--incumbent", str(inc),
                      "--candidate", str(cand), "--incumbent-sha256", _sha(inc),
                      "--candidate-sha256", _sha(inc), "--database", str(wide),
                      "--ledger", str(path), "--min-coverage", "0", "--draws", "20",
                      "--confirm-rule", "gain-over-2se"])
    monkeypatch.undo()
    assert rc == 0
    look, result = holdout.read_ledger(path)
    assert look["candidate"]["sha256"] == _sha(inc)
    assert result["paired"]["gain"] == 0.0


def test_an_interrupted_paired_look_still_gets_its_result_line(
        populated, tmp_path, monkeypatch):
    """Ctrl-C (or a kill that raises) after the look line: the look is
    closed with an error result, and the interrupt propagates."""
    inc = _bundle(populated, tmp_path / "inc.joblib", p_blue=0.5)
    cand = _bundle(populated, tmp_path / "cand.joblib", p_blue=0.3)
    scorer = _scorer()
    real = scorer.paired_frame

    def interrupted(conn, *a, **k):
        if _on_holdout(conn):
            raise KeyboardInterrupt
        return real(conn, *a, **k)

    monkeypatch.setattr(scorer, "paired_frame", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _pair(populated, tmp_path, inc, cand, scorer=scorer)
    lines = holdout.read_ledger(tmp_path / "paired.jsonl")
    assert [e["kind"] for e in lines] == ["look", "result"]
    assert lines[1]["status"] == "error" and "KeyboardInterrupt" in lines[1]["error"]


def test_the_two_builds_print_progress_counts_only(wide, tmp_path, capsys):
    """A long build prints how far it has got -- counts, nothing else -- so a
    silent run is not mistaken for a hang. The rehearsal prints nothing."""
    inc = _bundle(wide, tmp_path / "inc.joblib", p_blue=0.5)
    cand = _bundle(wide, tmp_path / "cand.joblib", p_blue=0.3)
    scorer = _scorer()
    scorer.PROGRESS_CHUNK = 10
    rc, lines, _ = _pair(wide, tmp_path, inc, cand, scorer=scorer)
    assert rc == 0
    out = capsys.readouterr().out
    n = len(WIDE)
    for role in ("incumbent", "candidate"):
        for k in (10, 20, n):
            assert f"  {role}: {k}/{n} built" in out
    assert out.index("  incumbent: 10/") < out.index("  candidate: 10/")
    assert f"/{len(DEV)} built" not in out, "the rehearsal prints nothing"
    assert out.index(f"  candidate: {n}/{n} built") < out.index("look #0")


def test_one_short_day_withholds_every_days_gain(wide, tmp_path, monkeypatch, capsys):
    """Days of 3 matches are shown when the cell minimum is 2 -- unless one
    day holds a single match: then EVERY day's gain is withheld, because the
    short day's would follow from the overall mean and the others."""
    inc = _bundle(wide, tmp_path / "inc.joblib", seed=0)
    cand = _bundle(wide, tmp_path / "cand.joblib", seed=1)
    scorer = _scorer()
    scorer.MIN_REPORT_CELL = 2
    rc, lines, _ = _pair(wide, tmp_path, inc, cand, scorer=scorer)
    assert rc == 0 and all(d["gain"] is not None for d in lines[1]["paired"]["per_day"])
    capsys.readouterr()

    real = scorer.paired_frame

    def last_day_keeps_one(conn, *a, **k):
        df, why = real(conn, *a, **k)
        return (df.iloc[:-2] if _on_holdout(conn) else df), why

    monkeypatch.setattr(scorer, "paired_frame", last_day_keeps_one)
    rc, lines, _ = _pair(wide, tmp_path, inc, cand, scorer=scorer, ledger="short.jsonl")
    assert rc == 0
    days = lines[1]["paired"]["per_day"]
    assert [d["n"] for d in days] == [3] * 8 + [1]
    assert all(d["gain"] is None for d in days)
    out = capsys.readouterr().out
    assert "gain per day withheld" in out


def test_a_failure_in_the_descriptive_metrics_keeps_the_decided_verdict(
        wide, tmp_path, monkeypatch, capsys):
    """The verdict and gain are decided before the per-model metrics; if
    those fail after the look, the look is still scored, with its verdict
    and a note -- not an error."""
    inc = _bundle(wide, tmp_path / "inc.joblib", p_blue=0.5)
    cand = _bundle(wide, tmp_path / "cand.joblib", p_blue=1 / 3)
    scorer = _scorer()
    state = _deny_outcomes_until_a_look(monkeypatch, scorer)
    real = scorer.metrics

    def metrics(*a, **k):
        if state["looked"]:
            raise RuntimeError("metrics broke")
        return real(*a, **k)

    monkeypatch.setattr(scorer, "metrics", metrics)
    rc, lines, _ = _pair(wide, tmp_path, inc, cand, scorer=scorer)
    assert rc == 0
    r = lines[1]
    assert r["status"] == "scored" and r["verdict"] == "CONFIRMED"
    assert r["paired"]["gain"] > 0
    assert r["extras_error"] == "RuntimeError: metrics broke"
    out = capsys.readouterr().out
    assert "descriptive metrics failed" in out and "CONFIRMED under" in out


def _prospective(monkeypatch):
    monkeypatch.setattr(holdout, "PROSPECTIVE_END", holdout.PROSPECTIVE_START + 10 * 86400)
    monkeypatch.setattr(holdout, "MIN_PROSPECTIVE", 1)


def test_both_builds_read_one_snapshot_even_on_the_prospective_set(
        populated, tmp_path, monkeypatch):
    """The crawler commits a match into every player's history between the
    incumbent's build and the candidate's. Both builds read the snapshot
    BEGIN opened before the first read, so two identical bundles still give
    an exact zero gain -- though a fresh read would have seen the new match."""
    _prospective(monkeypatch)
    inc = _bundle(populated, tmp_path / "inc.joblib", seed=2, columns=fb.feature_names())
    scorer = _scorer()
    real, frames = scorer.paired_frame, []

    def crawler_commits_between_builds(conn, matches, *a, **k):
        df, why = real(conn, matches, *a, **k)
        if _on_holdout(conn):
            frames.append((df, matches))
            if len(frames) == 1:
                _ingest(populated, "crawled-meanwhile",
                        _iso(holdout.PROSPECTIVE_START - 600), winner="Blue")
        return df, why

    monkeypatch.setattr(scorer, "paired_frame", crawler_commits_between_builds)
    rc, lines, _ = _pair(populated, tmp_path, inc, inc, set_name="prospective",
                         scorer=scorer)
    assert rc == 0 and lines[1]["status"] == "scored", lines
    assert lines[1]["paired"]["gain"] == 0.0
    (f_i, matches), (f_c, _) = frames
    assert f_i.equals(f_c)
    fresh = sqlite3.connect(schema.uri(populated), uri=True)
    fresh.row_factory = sqlite3.Row
    f_now, _ = real(fresh, matches, joblib.load(inc), 0)
    fresh.close()
    assert not f_now.reset_index(drop=True).equals(f_i.reset_index(drop=True)), (
        "precondition: the match committed meanwhile changes the features")


def test_a_paired_look_without_a_snapshot_is_refused(
        populated, tmp_path, monkeypatch, capsys):
    """If the scorer's connection holds no transaction before the look (the
    BEGIN did not take), the two builds could read different states: refused,
    and nothing recorded. And score_paired itself refuses a connection with
    no snapshot."""
    _prospective(monkeypatch)
    inc = _bundle(populated, tmp_path / "inc.joblib")
    scorer = _scorer()

    class NoBegin(sqlite3.Connection):
        def execute(self, sql, *a, **k):
            if sql.strip().upper() == "BEGIN":
                return self.cursor()
            return super().execute(sql, *a, **k)

    real_connect = sqlite3.connect

    def connect(*a, **k):
        k.setdefault("factory", NoBegin)      # the rehearsal's own factory is kept
        return real_connect(*a, **k)

    monkeypatch.setattr(scorer.sqlite3, "connect", connect)
    rc, lines, _ = _pair(populated, tmp_path, inc, inc, set_name="prospective",
                         scorer=scorer)
    assert rc != 0 and lines == []
    out = capsys.readouterr().out
    assert "holds no snapshot" in out and "rehearsal" not in out
    monkeypatch.undo()

    conn = sqlite3.connect(schema.uri(populated), uri=True)
    with pytest.raises(AssertionError, match="snapshot"):
        scorer.score_paired(conn, "prospective", {}, 0, 20, "gain-over-2se")
    conn.close()


def test_probabilities_of_the_wrong_shape_are_refused_in_the_rehearsal(
        populated, tmp_path, monkeypatch, capsys):
    """A model that returns one probability per row but as a column (n x 1)
    would broadcast against the targets into an n x n table of losses; the
    shape check catches it in the rehearsal, before any look."""
    from valwr.model import serving
    inc = _bundle(populated, tmp_path / "inc.joblib")
    real = serving.probabilities
    monkeypatch.setattr(serving, "probabilities",
                        lambda b, f: real(b, f).reshape(-1, 1))
    rc, lines, _ = _pair(populated, tmp_path, inc, inc)
    assert rc != 0 and lines == []
    out = capsys.readouterr().out
    assert "rehearsal" in out and "probabilities for" in out


@pytest.mark.parametrize("failures, rc_expected", [(2, 0), (3, 2)])
def test_a_result_line_that_will_not_write_is_retried_then_reported(
        wide, tmp_path, monkeypatch, capsys, failures, rc_expected):
    """append_result failing (a lock timeout, a full disk) is retried; if
    every try fails the verdict is still printed, with a plain statement
    that the result line is missing."""
    inc = _bundle(wide, tmp_path / "inc.joblib", p_blue=0.5)
    cand = _bundle(wide, tmp_path / "cand.joblib", p_blue=1 / 3)
    scorer = _scorer()
    scorer.RESULT_WAIT = 0.0
    real, tries = holdout.append_result, []

    def flaky(*a, **k):
        tries.append(1)
        if len(tries) <= failures:
            raise TimeoutError("ledger lock busy")
        return real(*a, **k)

    monkeypatch.setattr(holdout, "append_result", flaky)
    rc, lines, _ = _pair(wide, tmp_path, inc, cand, scorer=scorer)
    out = capsys.readouterr().out
    assert rc == rc_expected
    assert "CONFIRMED under gain-over-2se" in out
    if rc_expected == 0:
        assert [e["kind"] for e in lines] == ["look", "result"]
        assert lines[1]["verdict"] == "CONFIRMED"
    else:
        assert [e["kind"] for e in lines] == ["look"]
        assert "RESULT LINE IS MISSING" in out and "look #0" in out


def test_the_rehearsal_works_when_the_latest_development_matches_share_one_day(
        wide, tmp_path):
    """On the real database the latest 50 development matches fall within a
    day or so. The rehearsal must still pass a good pair there (one or two
    days: no block SE, maybe no day SE), or every real paired look would be
    refused."""
    day = holdout.DEVELOPMENT_END - 86400 + 60
    for k in range(55):
        _ingest(wide, f"late-dev{k}", _iso(day + k * 600), winner="Blue" if k % 3 else "Red")
    inc = _bundle(wide, tmp_path / "inc.joblib", seed=0)
    cand = _bundle(wide, tmp_path / "cand.joblib", seed=1)
    rc, lines, _ = _pair(wide, tmp_path, inc, cand)
    assert rc == 0 and [e["kind"] for e in lines] == ["look", "result"]
    assert lines[1]["status"] == "scored"


@pytest.mark.parametrize("change, why", [
    (lambda b: b["columns"].append("d_not_a_feature"), "not built by build_match"),
    (lambda b: b.update(best="gradient boosting"), "does not hold what serving needs")],
    ids=["column not built", "not servable"])
def test_a_single_bundle_look_refuses_what_it_could_not_score_fairly(
        populated, tmp_path, capsys, change, why):
    """Refused before the look line: a column nothing builds would be scored as
    0.0, and a model that cannot be served would spend the look."""
    import joblib
    path = _bundle(populated, tmp_path / "b.joblib")
    bundle = joblib.load(path)
    change(bundle)
    joblib.dump(bundle, path)
    ledger = tmp_path / "ledger.jsonl"
    rc = _scorer().main(["--set", "confirmation", "--bundle", str(path), "--database",
                         str(populated), "--ledger", str(ledger)])
    assert rc != 0 and why in capsys.readouterr().out
    assert not ledger.exists()
