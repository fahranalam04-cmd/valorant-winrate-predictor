"""Leakage, symmetry and train/serve checks for the candidate feature families
(valwr/features/candidates.py), in the style of test/test_leakage.py.

The families read more than v1 does -- the lobbies of a player's past matches
-- so the same properties are re-proved for them rather than assumed: strictly
as-of (deleting the future, or a match starting at the same second, changes
nothing), antisymmetric (putting each team on the other side negates every
value), the same through the live roster shape as through training, and
unchanged by the lobby cache however it is shared or cleared. A feature set is
also part of the matrix identity, so a candidate's matrix and the incumbent's
can never be read as each other.

The fixture is built so every candidate column is non-zero at the target: the
ten players have history depths spanning every depth bin (one has none), past
lobbies carry parties, one past lobby stores only seven players, tiers drift,
one player had a near-AFK game, and a match starting at the target's exact
second plus later matches hold extreme values a leak would show.
"""

from __future__ import annotations

import argparse
import math
from datetime import datetime, timedelta, timezone

import pytest

from valwr.features import build as fb
from valwr.features import candidates as cand
from valwr.rating.normalize import build_norms
from valwr.store import normalize, reference, schema, temporal

CAND = [f"d_{n}" for n in cand.feature_names()]
V1 = fb.feature_names()

BASE = datetime(2026, 8, 1, tzinfo=timezone.utc)
T = 26                                   # index of the target match
DEPTH = {"b0": 1, "b1": 4, "b2": 8, "b3": 15, "b4": 24,
         "r0": 2, "r1": 5, "r2": 0, "r3": 12, "r4": 22}
TARGETS = list(DEPTH)
SHORT_LOBBY = T - 3                      # stored with seven players only
AFK_GAME = T - 2                         # b2 barely played this one
HUE = {p: k for k, p in enumerate(TARGETS)}

# v1 columns whose inputs come from the target match's own roster row and
# which the live path cannot supply as training saw them
# (live/predict._roster_rows; docs/MODEL-CHOICE.md, "The two paths disagree"):
# tier and account level are the latest *prior* row's live, the target row's
# in training; party_id is None live. Every other column, and every candidate
# column, must agree exactly.
LIVE_SKEW_V1 = {"d_tier_mean", "d_tier_max", "d_tier_min", "d_tier_std",
                "d_account_level_mean", "d_max_party", "d_n_parties",
                "d_n_grouped"}


def ts(i) -> str:
    return (BASE + timedelta(hours=6 * i)).strftime("%Y-%m-%dT%H:%M:%SZ")


def player(p, team, i, *, party=None, score=None, tier=None, level=None):
    h = HUE.get(p, 3)
    base_tier = 10 + h
    drift = i // 4 if p.startswith("b") else -(i // 5)
    return {
        "puuid": p, "name": p, "tag": "NA1", "team_id": team,
        "agent": {"name": "Jett" if h % 2 else "Omen"},
        "tier": {"id": tier if tier is not None else max(3, base_tier + drift)},
        "party_id": party, "account_level": level if level is not None else 40 + h,
        "stats": {"score": score if score is not None
                  else 2400 + 170 * h + 97 * (i % 5) + 31 * (i % 7),
                  "kills": 9 + h % 5 + i % 4, "deaths": 15 - h // 3 + i % 3,
                  "assists": 5, "headshots": 10 + h, "bodyshots": 20,
                  "legshots": 2,
                  "damage": {"dealt": 1900 + 130 * h + 41 * (i % 6),
                             "received": 2900}}}


def match(mid, i, players, winner="Blue"):
    return {
        "metadata": {"match_id": mid, "started_at": ts(i),
                     "map": {"name": "Sunset"}, "region": "na",
                     "queue": {"id": "competitive", "mode_type": "Standard"},
                     "season": {"short": "e11a5"}, "is_completed": True},
        "teams": [{"team_id": "Red", "won": winner == "Red", "rounds": {"won": 9}},
                  {"team_id": "Blue", "won": winner == "Blue", "rounds": {"won": 13}}],
        "rounds": [{"id": n, "ceremony": "CeremonyDefault", "winning_team": winner,
                    "stats": []} for n in range(22)],
        "kills": [],
        "players": players,
    }


def past_match(i):
    """Past match i: every target player whose depth reaches back to i,
    split across the teams, parties on even matches, fillers to 5v5."""
    who = sorted(p for p in TARGETS if DEPTH[p] >= T - i)
    teams = {"Blue": [], "Red": []}
    for k, p in enumerate(who):
        teams["Blue" if (k + i) % 2 == 0 else "Red"].append(p)
    players = []
    for team, members in teams.items():
        for k, p in enumerate(members):
            party = f"p{i}{team}" if i % 2 == 0 and k < 2 else None
            players.append(player(p, team, i, party=party,
                                  score=300 if (p, i) == ("b2", AFK_GAME) else None))
        if i != SHORT_LOBBY:
            for k in range(5 - len(members)):
                players.append(player(f"f{i}{team}{k}", team, i,
                                      party=f"fp{i}{team}" if k < 3 and i % 3 == 0 else None))
    return match(f"m{i:02d}", i, players, "Blue" if i % 3 else "Red")


def target_match():
    def party(p):
        return "tb" if p in ("b2", "b3", "b4") else "tr" if p in ("r0", "r1") else None
    return match("target", T, [
        player(p, "Blue" if p.startswith("b") else "Red", T, party=party(p),
               # the target row's tier is one up on the last stored one for
               # Blue, as after a won match; the live path cannot see that
               tier=(10 + HUE[p] + (T - 1) // 4 + 1) if p.startswith("b") else None,
               level=41 + HUE[p])
        for p in TARGETS])


def future_match(mid, i):
    """Same second as the target (i == T) or later: values a leak would show."""
    who = ["b1", "r3"] if i == T else TARGETS
    return match(mid, i, [player(p, "Blue" if k % 2 == 0 else "Red", i,
                                 party="leak", score=9000, tier=27)
                          for k, p in enumerate(who)] +
                 ([player(f"t{k}", "Red" if k % 2 == 0 else "Blue", i)
                   for k in range(8)] if i == T else []), "Red")


def ingest(conn, *matches):
    for m in matches:
        row, players, _ = normalize.parse_match(m)
        normalize.upsert_match(conn, row)
        normalize.upsert_players(conn, players)
    conn.commit()


@pytest.fixture
def conn(tmp_path):
    c = schema.connect(tmp_path / "t.db")
    schema.create_all(c)
    c.execute("INSERT INTO ref_agents (uuid,name,role) VALUES ('u1','Jett','Duelist')")
    c.execute("INSERT INTO ref_agents (uuid,name,role) VALUES ('u2','Omen','Controller')")
    c.commit()
    ingest(c, *[past_match(i) for i in range(T)], target_match(),
           future_match("tie", T), future_match("later1", T + 1),
           future_match("later2", T + 2))
    return c


def _target(conn, mid="target"):
    m = conn.execute("SELECT * FROM matches WHERE match_id=?", (mid,)).fetchone()
    rows = conn.execute("SELECT * FROM match_players WHERE match_id=?", (mid,)).fetchall()
    return m, rows


def _build(conn, m, rows, **kw):
    as_of = m["started_at"]
    return fb.build_match(conn, dict(m), rows, build_norms(conn, as_of),
                          temporal.population_win_rate(conn, as_of),
                          reference.agent_roles(conn), **kw)


def _assert_all_moved(mf):
    zero = [c for c in CAND if abs(mf.values[c]) < 1e-9]
    assert not zero, f"fixture leaves these candidate columns at zero: {zero}"


def test_the_fixture_spans_every_depth_bin(conn):
    m, _ = _target(conn)
    depths = {p: len(temporal.player_history(conn, p, m["started_at"]))
              for p in TARGETS}
    assert depths == DEPTH
    assert {cand.depth_bin(d) for d in depths.values()} == set(cand.BIN_NAMES) | {None}


def test_every_candidate_column_is_computed_and_non_zero(conn):
    m, rows = _target(conn)
    mf = _build(conn, m, rows)
    assert set(CAND) <= set(mf.values)
    _assert_all_moved(mf)


def test_candidate_features_are_identical_when_the_future_is_deleted(conn):
    """The truncation audit, for every column: the lobbies of past matches
    must not see anything at or after the target."""
    m, rows = _target(conn)
    full = _build(conn, m, rows)
    _assert_all_moved(full)
    as_of = m["started_at"]
    conn.execute("DELETE FROM match_players WHERE started_at >= ?", (as_of,))
    conn.execute("DELETE FROM matches WHERE started_at >= ?", (as_of,))
    conn.commit()
    truncated = _build(conn, m, rows)
    for c in CAND + V1:
        assert truncated.values[c] == pytest.approx(full.values[c], abs=1e-12), c


def test_a_match_starting_at_the_same_second_is_not_history(conn):
    m, rows = _target(conn)
    assert m["started_at"] == conn.execute(
        "SELECT started_at FROM matches WHERE match_id='tie'").fetchone()[0]
    assert "tie" not in {h["match_id"] for h in
                         temporal.player_history(conn, "b1", m["started_at"])}
    assert "tie" not in temporal.lobby_summaries(conn, ["tie"], m["started_at"])
    with_tie = _build(conn, m, rows)
    conn.execute("DELETE FROM match_players WHERE match_id='tie'")
    conn.execute("DELETE FROM matches WHERE match_id='tie'")
    conn.commit()
    without = _build(conn, m, rows)
    for c in CAND + V1:
        assert with_tie.values[c] == pytest.approx(without.values[c], abs=1e-12), c


def test_a_shared_cache_changes_nothing(conn):
    """build_rows shares lobby summaries across target matches; a summary
    cached for a later target must give an earlier one the same values."""
    late_m, late_rows = _target(conn, "later2")
    m, rows = _target(conn)
    cache: dict = {}
    _build(conn, late_m, late_rows, cache=cache)
    shared = _build(conn, m, rows, cache=cache)
    fresh = _build(conn, m, rows)
    _assert_all_moved(fresh)
    for c in CAND:
        assert shared.values[c] == pytest.approx(fresh.values[c], abs=1e-12), c


def test_a_cache_cleared_at_its_cap_refetches_everything_wanted(conn, monkeypatch):
    """With a tiny cap the cache clears on every target. After a clear the
    lobbies this target wanted that *had* been cached must be fetched again;
    an earlier version fetched only the ones missing before the clear, and
    silently dropped the rest from the features."""
    monkeypatch.setattr(cand, "CACHE_CAP", 3)
    order = ["m20", "target", "later1", "m24", "target"]
    cache: dict = {}
    for mid in order:
        m, rows = _target(conn, mid)
        shared = _build(conn, m, rows, cache=cache)
        fresh = _build(conn, m, rows)
        for c in CAND:
            assert shared.values[c] == pytest.approx(fresh.values[c], abs=1e-12), (mid, c)
    _assert_all_moved(fresh)


def test_lobby_summaries_never_return_the_target_or_later(conn):
    m, _ = _target(conn, "m07")
    later = [r["match_id"] for r in conn.execute(
        "SELECT match_id FROM matches WHERE started_at >= ?", (m["started_at"],))]
    got = temporal.lobby_summaries(conn, ["m03", *later], m["started_at"])
    assert set(got) == {"m03"}


def test_a_past_lobby_with_fewer_than_ten_players_is_summarised_over_those(conn):
    mid = f"m{SHORT_LOBBY:02d}"
    stored = conn.execute("SELECT score, rounds_played, party_id FROM match_players "
                          "WHERE match_id=?", (mid,)).fetchall()
    assert len(stored) == 7
    m, rows = _target(conn)
    lob = temporal.lobby_summaries(conn, [mid], m["started_at"])[mid]
    assert lob.acs == pytest.approx(
        sum(r["score"] / r["rounds_played"] for r in stored) / len(stored))
    mf = _build(conn, m, rows)
    assert all(math.isfinite(mf.values[c]) for c in CAND)


def test_a_player_with_no_history_contributes_nothing(conn):
    """r2 has never been seen: any other stranger in the slot must give the
    same values, and none of them may be NaN."""
    m, rows = _target(conn)
    assert temporal.player_history(conn, "r2", m["started_at"]) == []
    mf = _build(conn, m, rows)
    stranger = [{**dict(r), "puuid": "never-seen"} if r["puuid"] == "r2" else r
                for r in rows]
    other = _build(conn, m, stranger)
    for c in CAND:
        assert math.isfinite(mf.values[c]), c
        assert other.values[c] == pytest.approx(mf.values[c], abs=1e-12), c


def test_swapping_the_teams_negates_every_feature(conn):
    """A real swap -- the roster's sides exchanged and the features rebuilt
    -- not fb.mirror, which negates by construction."""
    m, rows = _target(conn)
    mf = _build(conn, m, rows)
    _assert_all_moved(mf)
    swapped = [{**dict(r), "team": "Red" if r["team"] == "Blue" else "Blue"}
               for r in rows]
    sw = _build(conn, m, swapped)
    for c in CAND + V1:
        assert sw.values[c] == pytest.approx(-mf.values[c], abs=1e-9), c


def test_the_live_roster_shape_gives_the_same_candidate_values(conn):
    """One match through the training roster (the stored target rows) and
    through the live one (live/predict._roster_rows: party_id None, tier and
    account level from the latest prior row, agent and team as the client
    gives them). Every candidate column must agree exactly; v1 may differ
    only in the columns documented as skewed, and does differ in them here,
    so this test notices if that list goes stale either way."""
    from valwr.live.predict import _roster_rows
    from valwr.live.roster import LiveMatch, LivePlayer

    m, rows = _target(conn)
    trained = _build(conn, m, rows)
    live = LiveMatch(match_id="target", phase="pregame", map_name=m["map"],
                     mode="bomb", players=[
                         LivePlayer(puuid=r["puuid"], team=r["team"],
                                    agent_id=r["agent"], agent=r["agent"])
                         for r in rows])
    live_rows = _roster_rows(live, conn, m["started_at"])
    assert all(r["party_id"] is None for r in live_rows)
    served = _build(conn, {**dict(m), "winner": None}, live_rows,
                    require_outcome=False)
    _assert_all_moved(trained)
    for c in CAND:
        assert served.values[c] == trained.values[c], c
    differ = {c for c in V1 if served.values[c] != trained.values[c]}
    assert differ <= LIVE_SKEW_V1, sorted(differ - LIVE_SKEW_V1)
    assert {"d_max_party", "d_n_grouped", "d_tier_mean"} <= differ


def test_candidates_never_change_a_v1_feature(conn, monkeypatch):
    m, rows = _target(conn)
    with_families = _build(conn, m, rows)
    monkeypatch.setattr(cand, "match_values",
                        lambda conn, as_of, players, *a: {t: {} for t in players})
    without = _build(conn, m, rows)
    assert set(without.values) == set(V1)
    for c in V1:
        assert with_families.values[c] == without.values[c], c


def test_rank_trajectory_ignores_the_stored_tier_of_the_target_and_later(conn):
    """Rewrite the tier on the target's own match_players rows and on every
    later row in the store, then rebuild from the rewritten rows: rank must
    not move (v1's tier columns, which read the roster, do)."""
    m, rows = _target(conn)
    before = _build(conn, m, rows)
    n = conn.execute("UPDATE match_players SET tier = 3 WHERE started_at >= ?",
                     (m["started_at"],)).rowcount
    conn.commit()
    assert n >= 10 + 2 + 10 + 10
    m, rows = _target(conn)
    assert {r["tier"] for r in rows} == {3}
    after = _build(conn, m, rows)
    rank = [f"d_{x}" for x in cand.feature_names(("rank",))]
    assert all(abs(before.values[c]) > 1e-9 for c in rank)
    for c in rank:
        assert after.values[c] == before.values[c], c
    assert after.values["d_tier_mean"] != before.values["d_tier_mean"]


def test_no_candidate_reads_the_target_roster_party(conn):
    """The raw family once had current-party-minus-past-party; party is not
    exposed pre-match. Blank every target party id: no candidate moves."""
    m, rows = _target(conn)
    before = _build(conn, m, rows)
    blank = [{**dict(r), "party_id": None} for r in rows]
    after = _build(conn, m, blank)
    for c in CAND:
        assert after.values[c] == before.values[c], c
    assert "raw_party_shift_mean" not in cand.feature_names()


def test_training_drops_a_retired_candidate_column_from_an_old_matrix():
    import pandas as pd
    old = pd.DataFrame({c: [1.0] for c in V1 + ["d_raw_party_shift_mean",
                                                 "d_raw_near_afk_mean"]})
    kept = fb.drop_other_families(old, "v1+raw")
    assert "d_raw_party_shift_mean" not in kept.columns
    assert "d_raw_near_afk_mean" in kept.columns
    assert list(fb.drop_other_families(old, "v1").columns) == V1


# --- resumable build ----------------------------------------------------

def _args(chunk):
    return argparse.Namespace(norms_as_of=int(BASE.timestamp()) + 6 * 3600 * 20,
                              min_coverage=0, limit=None, chunk=chunk)


def _one_pass(conn):
    a = _args(0)
    return fb.to_frame(fb.build_all(conn, norms_as_of=a.norms_as_of,
                                    min_coverage=0, verbose=False))


def test_a_resumed_build_equals_a_one_pass_build(conn, tmp_path):
    import pandas as pd
    whole = _one_pass(conn)
    first = fb._build_chunked(conn, tmp_path, _args(4), fb.db_fingerprint(conn))
    parts = sorted((tmp_path / f"parts-{_args(4).norms_as_of}-0").glob("part-*.parquet"))
    assert len(parts) > 2
    for p in parts[1::2]:                       # interrupted: half the parts gone
        p.unlink()
    resumed = fb._build_chunked(conn, tmp_path, _args(4), fb.db_fingerprint(conn))
    for got in (first, resumed):
        pd.testing.assert_frame_equal(got.reset_index(drop=True),
                                      whole.reset_index(drop=True))


@pytest.mark.parametrize("change", ["re-parse", "backfill"])
def test_a_resume_after_the_database_changed_is_refused(conn, tmp_path,
                                                        monkeypatch, change):
    """A re-parse of an old match (same matches, same targets, new content)
    or a backfilled old match the targets' histories now include. The crawl
    stamps ingested_at with the wall clock; it is moved on explicitly so the
    test does not depend on the fixture and the change landing in different
    seconds."""
    fb._build_chunked(conn, tmp_path, _args(4), fb.db_fingerprint(conn))
    with monkeypatch.context() as mp:
        mp.setattr(normalize.time, "time", lambda: 4_000_000_000.0)
        if change == "re-parse":
            ingest(conn, past_match(5))
        else:
            ingest(conn, match("backfilled", 0.5, [player("b4", "Blue", 0)]
                               + [player(f"z{k}", "Red", 0) for k in range(5)]))
    with pytest.raises(RuntimeError, match="db"):
        fb._build_chunked(conn, tmp_path, _args(4), fb.db_fingerprint(conn))


def test_a_resume_with_other_code_or_norms_is_refused(conn, tmp_path, monkeypatch):
    fp = fb.db_fingerprint(conn)
    fb._build_chunked(conn, tmp_path, _args(4), fp)
    with monkeypatch.context() as mp:
        mp.setattr(fb, "code_digest", lambda: "other code")
        with pytest.raises(RuntimeError, match="code"):
            fb._build_chunked(conn, tmp_path, _args(4), fp)
    with monkeypatch.context() as mp:
        mp.setattr(fb, "fit_digest", lambda *a: "other norms")
        with pytest.raises(RuntimeError, match="fit"):
            fb._build_chunked(conn, tmp_path, _args(4), fp)


def test_the_code_digest_covers_the_modules_that_pick_rows():
    assert "model/holdout.py" in fb.DIGEST_SOURCES
    assert "model/split.py" in fb.DIGEST_SOURCES


def test_out_and_out_dir_together_are_an_error(tmp_path):
    with pytest.raises(SystemExit) as e:
        fb.main(["--out", str(tmp_path / "a.parquet"), "--out-dir", str(tmp_path)])
    assert e.value.code == 2


# --- the matrix identity -------------------------------------------------

def test_the_feature_set_is_part_of_the_matrix_identity(tmp_path, conn):
    m, rows = _target(conn)
    df = fb.to_frame([_build(conn, m, rows)])
    from valwr.model import split
    b = split.Boundaries(m["started_at"] + 1, m["started_at"] + 2, 1)
    meta = fb.matrix_meta(norms_as_of=b.train_end, boundaries=b, min_coverage=0,
                          feature_set="v1+lobby")
    assert meta["code_digest"] == fb.code_digest()
    path = tmp_path / "f.parquet"
    fb.write_matrix(fb.select_feature_set(df, "v1+lobby"), path, meta)
    with pytest.raises(fb.MatrixMismatch, match="feature_set"):
        fb.read_matrix(path, expect={**meta, "feature_set": "v1"})
    got, _ = fb.read_matrix(path, expect=meta)
    assert [c for c in got.columns if c.startswith("d_")] == fb.feature_set_columns("v1+lobby")
    # A bundle that records no set predates candidate sets: it is v1.
    assert fb.expect_for_bundle({})["feature_set"] == "v1"


@pytest.mark.parametrize("bad", ["lobby", "v1+nope", "v1+rank+lobby", "v1+rank+rank"])
def test_a_feature_set_has_one_valid_name(bad):
    with pytest.raises(ValueError):
        fb.feature_families(bad)


def test_selecting_a_set_refuses_a_matrix_missing_its_columns(conn):
    m, rows = _target(conn)
    df = fb.to_frame([_build(conn, m, rows)])
    v1_only = fb.select_feature_set(df, "v1")
    with pytest.raises(ValueError, match="lacks"):
        fb.select_feature_set(v1_only, "v1+rank")
