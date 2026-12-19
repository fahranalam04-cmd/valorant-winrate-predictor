"""The never-seen-player fallback (live/predict.lobby_fallback) and the
bracketing replay in tools/backtest_live.py.

All synthetic: a small store built here, a bundle fitted on random data. The
real database and the shipped model are never touched.
"""

from __future__ import annotations

import importlib.util
import random
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from valwr.live import predict as LP
from valwr.live.roster import LiveMatch, LivePlayer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _bt():
    spec = importlib.util.spec_from_file_location(
        "backtest_live", ROOT / "tools" / "backtest_live.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["backtest_live"] = mod
    spec.loader.exec_module(mod)
    return mod


def r(team, tier, level=None, puuid=None):
    return {"puuid": puuid or f"{team}{tier}{level}", "team": team,
            "tier": tier, "account_level": level}


# --- lobby_fallback: the rule -------------------------------------------

def test_an_unknown_player_gets_the_rounded_mean_of_known_teammates():
    rows = [r("Blue", 10, 100), r("Blue", 13, 200), r("Blue", None, None),
            r("Red", 20, 50), r("Red", 20, 50)]
    out = LP.lobby_fallback(rows)
    # same team has 2 known >= FALLBACK_MIN_SAME_TEAM: (10 + 13) / 2 = 11.5 -> 12
    assert LP.FALLBACK_MIN_SAME_TEAM == 2
    assert out[2]["tier"] == 12 and out[2]["account_level"] == 150
    # the known players are untouched
    assert [o["tier"] for o in out[:2] + out[3:]] == [10, 13, 20, 20]


def test_too_few_known_teammates_falls_back_to_the_whole_lobby():
    rows = [r("Blue", 9, 10), r("Blue", None, None), r("Blue", None, None),
            r("Red", 12, 40), r("Red", 15, 70)]
    out = LP.lobby_fallback(rows)
    # Blue has 1 known teammate (< 2): lobby mean (9 + 12 + 15) / 3 = 12
    assert out[1]["tier"] == 12 and out[2]["tier"] == 12
    assert out[1]["account_level"] == 40


def test_rounding_is_half_up_not_bankers():
    rows = [r("Blue", 10, 1), r("Blue", 11, 2), r("Blue", None, None)]
    out = LP.lobby_fallback(rows)
    assert out[2]["tier"] == 11          # 10.5 -> 11 (round() would give 10)
    assert out[2]["account_level"] == 2  # 1.5 -> 2 (round() would give 2 too)
    assert LP._round_half_up(2.5) == 3 and LP._round_half_up(2.4999) == 2


def test_nobody_known_keeps_the_old_behaviour():
    rows = [r("Blue", None, None), r("Red", None, None)]
    out = LP.lobby_fallback(rows)
    assert all(o["tier"] is None and o["account_level"] is None for o in out)


def test_unranked_is_a_real_value_and_not_a_donor():
    rows = [r("Blue", 0, 30), r("Blue", 0, 40), r("Blue", None, None),
            r("Red", 18, 90)]
    out = LP.lobby_fallback(rows)
    assert out[0]["tier"] == 0 and out[1]["tier"] == 0, "stored 0 is kept"
    # Blue has no ranked donor: the lobby's only ranked player decides
    assert out[2]["tier"] == 18
    # levels: Blue has 2 known levels -> (30 + 40) / 2 = 35
    assert out[2]["account_level"] == 35


def test_tier_and_level_are_filled_independently():
    rows = [r("Blue", 10, None), r("Blue", 12, None), r("Blue", None, 77),
            r("Red", 11, 50)]
    out = LP.lobby_fallback(rows)
    assert out[2]["tier"] == 11 and out[2]["account_level"] == 77
    # levels for the first two come from the lobby (only one Blue level known)
    assert out[0]["account_level"] == out[1]["account_level"] == 64   # 63.5 up


def test_filled_values_are_never_donors_and_input_is_not_modified():
    rows = [r("Blue", 20, 10), r("Blue", 22, 10), r("Blue", None, None),
            r("Blue", None, None), r("Red", 5, 10)]
    snapshot = [dict(x) for x in rows]
    out = LP.lobby_fallback(rows)
    assert out[2]["tier"] == out[3]["tier"] == 21
    assert rows == snapshot


def test_deterministic_and_order_independent_for_the_value():
    rng = random.Random(3)
    rows = [r(rng.choice(["Blue", "Red"]), rng.choice([None, 4, 9, 17, 25]),
              rng.choice([None, 12, 80, 300]), puuid=f"p{i}") for i in range(10)]
    a = LP.lobby_fallback(rows)
    assert a == LP.lobby_fallback(rows)
    shuffled = rows[:]
    rng.shuffle(shuffled)
    b = {x["puuid"]: x for x in LP.lobby_fallback(shuffled)}
    assert all(b[x["puuid"]] == x for x in a)


# --- the live path: a synthetic store ------------------------------------

T0 = 1_700_000_000          # well before the development end


def _db(tmp_path, players):
    """players: (match_id, puuid, team, tier, level, started_at)."""
    from valwr.store import schema
    conn = schema.connect(tmp_path / "t.db")
    schema.create_all(conn)
    seen = {}
    for mid, puuid, team, tier, level, ts in players:
        if mid not in seen:
            conn.execute(
                "INSERT INTO matches (match_id, started_at, map, mode, queue, "
                "region, season, rounds_red, rounds_blue, winner, data_quality, "
                "ingested_at) VALUES (?, ?, 'Ascent', 'competitive', 'Standard', "
                "'na', 's', 9, 13, 'Blue', NULL, 0)", (mid, ts))
            seen[mid] = ts
        conn.execute(
            "INSERT INTO match_players (match_id, puuid, team, agent, party_id, "
            "tier, account_level, score, kills, deaths, assists, headshots, "
            "bodyshots, legshots, damage_dealt, damage_taken, started_at, map, "
            "won, rounds_played) VALUES (?, ?, ?, 'Jett', NULL, ?, ?, 4000, 15, "
            "15, 5, 5, 5, 5, 3000, 3000, ?, 'Ascent', ?, 20)",
            (mid, puuid, team, tier, level, ts, int(team == "Blue")))
    conn.commit()
    return conn


def _target_lobby(tmp_path):
    """A target match at T0 + 10 days. b0-b2 and r0-r1 have history before it
    (one within the hour, the rest days old); b3, b4, r2-r4 are never seen.
    Every player's target row carries tier 15 + i and level 100 + i."""
    rows = []
    target_ts = T0 + 10 * 86400
    ids = [("Blue", f"b{i}") for i in range(5)] + [("Red", f"r{i}") for i in range(5)]
    for i, (team, p) in enumerate(ids):
        rows.append(("target", p, team, 15 + i, 100 + i, target_ts))
    known = {"b0": (10, 50, target_ts - 1800), "b1": (12, 60, target_ts - 5 * 86400),
             "b2": (14, 70, target_ts - 6 * 86400), "r0": (20, 80, target_ts - 7 * 86400),
             "r1": (22, 90, target_ts - 8 * 86400)}
    for p, (tier, level, ts) in known.items():
        team = "Blue" if p[0] == "b" else "Red"
        rows.append((f"old-{p}", p, team, tier, level, ts))
    # a later row that must never be read for the target
    rows.append(("later", "b3", "Blue", 27, 999, target_ts + 3600))
    return _db(tmp_path, rows), target_ts, ids


def _live(ids):
    return LiveMatch("target", "coregame", "Ascent", "BombGameMode",
                     [LivePlayer(p, team, "x", "Jett") for team, p in ids])


def test_the_live_roster_fills_never_seen_players_from_the_lobby(tmp_path):
    conn, ts, ids = _target_lobby(tmp_path)
    off = LP._roster_rows(_live(ids), conn, ts, fallback=False)
    on = LP._roster_rows(_live(ids), conn, ts, fallback=True)
    by_off = {x["puuid"]: x for x in off}
    by_on = {x["puuid"]: x for x in on}
    assert by_off["b3"]["tier"] is None and by_off["r2"]["tier"] is None
    # Blue knows b0-b2 (10, 12, 14) -> 12; Red knows r0, r1 (20, 22) -> 21
    assert by_on["b3"]["tier"] == by_on["b4"]["tier"] == 12
    assert by_on["r2"]["tier"] == by_on["r4"]["tier"] == 21
    assert by_on["b3"]["account_level"] == 60 and by_on["r3"]["account_level"] == 85
    for p in ("b0", "b1", "b2", "r0", "r1"):
        assert by_on[p] == by_off[p]


def test_the_fallback_never_reads_the_target_match_or_later(tmp_path):
    """Rewriting the target's own rows and the later row changes nothing."""
    conn, ts, ids = _target_lobby(tmp_path)
    before = LP._roster_rows(_live(ids), conn, ts, fallback=True)
    conn.execute("UPDATE match_players SET tier = 3, account_level = 1 "
                 "WHERE started_at >= ?", (ts,))
    conn.commit()
    after = LP._roster_rows(_live(ids), conn, ts, fallback=True)
    assert before == after


def test_the_setting_is_the_default_and_a_call_can_override_it(tmp_path, monkeypatch):
    conn, ts, ids = _target_lobby(tmp_path)
    monkeypatch.setattr(LP, "LOBBY_FALLBACK", True)
    assert {x["puuid"]: x for x in LP._roster_rows(_live(ids), conn, ts)}["b3"]["tier"] == 12
    monkeypatch.setattr(LP, "LOBBY_FALLBACK", False)
    assert {x["puuid"]: x for x in LP._roster_rows(_live(ids), conn, ts)}["b3"]["tier"] is None
    assert {x["puuid"]: x for x in LP._roster_rows(
        _live(ids), conn, ts, fallback=True)}["b3"]["tier"] == 12


# --- the replay modes ------------------------------------------------------

class _Lag:
    """A lag model that always returns (1 tier, 2 levels)."""
    n_pairs = 1

    def draw(self, rng, tier):
        return 1.0, 2.0


def test_replay_modes_on_a_synthetic_store(tmp_path):
    bt = _bt()
    conn, ts, ids = _target_lobby(tmp_path)
    roster = [dict(x) for x in conn.execute(
        "SELECT match_id, puuid, team, agent, party_id, tier, account_level "
        "FROM match_players WHERE match_id = 'target'")]
    slots = bt.slot_inputs(conn, roster, ts)
    by = {s["puuid"]: s for s in slots}
    assert by["b0"]["gap"] == 1800 and by["b3"]["gap"] is None
    assert by["b3"]["l_tier"] is None, "the later row is not before the match"

    rng = np.random.default_rng(0)
    nf = {x["puuid"]: x for x in bt.mode_rows("no-fetch", slots, "Blue", None, rng)}
    em = {x["puuid"]: x for x in bt.mode_rows("enemy-miss", slots, "Blue", _Lag(), rng)}
    af = {x["puuid"]: x for x in bt.mode_rows("all-fetched", slots, "Blue", _Lag(), rng)}

    # no-fetch is exactly the live roster read
    live = {x["puuid"]: x for x in LP._roster_rows(_live(ids), conn, ts, fallback=False)}
    for p in live:
        assert (nf[p]["tier"], nf[p]["account_level"]) == (
            live[p]["tier"], live[p]["account_level"])
    # b0's stored row is 30 min old: that row IS the previous match, kept
    assert (af["b0"]["tier"], af["b0"]["account_level"]) == (10, 50)
    # b1 is days stale and refetched: target (16, 101) minus the lag (1, 2)
    assert (af["b1"]["tier"], af["b1"]["account_level"]) == (15, 99)
    # never-seen b3 refetched in all-fetched and on the own side in enemy-miss
    assert (af["b3"]["tier"], em["b3"]["tier"]) == (17, 17)
    # enemy-miss leaves the Red side as stored: r2 never seen -> None
    assert em["r2"]["tier"] is None and em["r0"]["tier"] == 20
    assert af["r2"]["tier"] == 21
    assert all(x["party_id"] is None for x in list(em.values()) + list(af.values()))


def test_affected_values_rebuild_the_training_columns(tmp_path):
    """Known-answer 1 in miniature: target values through affected_values
    equal build_match's own columns on the training roster."""
    bt = _bt()
    from valwr.features import build as fb
    from valwr.rating.normalize import Norms
    conn, ts, ids = _target_lobby(tmp_path)
    roster = [dict(x) for x in conn.execute(
        "SELECT match_id, puuid, team, agent, party_id, tier, account_level "
        "FROM match_players WHERE match_id = 'target'")]
    m = dict(conn.execute("SELECT * FROM matches WHERE match_id='target'").fetchone())
    roles = {"Jett": "Duelist"}
    mf = fb.build_match(conn, {**m, "winner": None}, roster, Norms(), 0.5, roles,
                        require_outcome=False)
    slots = bt.slot_inputs(conn, roster, ts)
    vals = bt.affected_values(slots, bt.target_rows(slots), roles)
    for c in bt.DCOLS:
        assert vals[c] == pytest.approx(mf.values[c], abs=1e-12), c


def _bundle():
    from valwr.features import build as fb
    from valwr.model import train
    from valwr.rating.normalize import Norms
    cols = fb.feature_names()
    rng = np.random.default_rng(0)
    X = rng.normal(0.0, 1.0, size=(400, len(cols)))
    return {"estimators": {"logistic": train.fit_logistic(X, rng.integers(0, 2, 400))},
            "best": "logistic regression", "columns": cols, "norms": Norms(),
            "prior_rate": 0.5, "roles": {"Jett": "Duelist"}, "norms_as_of": 0,
            "min_coverage": 0}


def _replay_store(tmp_path, n_matches=40):
    """Many target matches over 30 days, with a mix of known and never-seen
    players, plus a training-slice history for the lag model."""
    rng = random.Random(5)
    rows = []
    pool = [f"p{i}" for i in range(60)]
    t_train = T0
    for k in range(80):                 # training-slice history, before T0
        ts = t_train - 40 * 86400 + k * 3600 * 6
        players = rng.sample(pool[:40], 10)
        for j, p in enumerate(players):
            rows.append((f"h{k}", p, "Blue" if j < 5 else "Red",
                         rng.randint(5, 20), rng.randint(20, 300), ts))
    for k in range(n_matches):          # validation matches, after T0
        ts = T0 + 3600 + k * 18 * 3600
        players = rng.sample(pool, 10)
        for j, p in enumerate(players):
            rows.append((f"v{k}", p, "Blue" if j < 5 else "Red",
                         rng.randint(5, 20), rng.randint(20, 300), ts))
    conn = _db(tmp_path, rows)
    # random winners so the log loss is not degenerate
    for k in range(n_matches):
        conn.execute("UPDATE matches SET winner = ? WHERE match_id = ?",
                     (rng.choice(["Blue", "Red"]), f"v{k}"))
    conn.commit()
    return conn


def test_the_replay_runs_end_to_end_and_its_checks_hold(tmp_path):
    bt = _bt()
    conn = _replay_store(tmp_path)
    b = types.SimpleNamespace(train_end=T0, val_end=T0 + 31 * 86400)
    out = bt.replay(conn, _bundle(), b, draws=2, check=10, log=lambda *a: None)
    s = out["summary"]
    assert s["n"] == 40
    assert s["known_answer"]["target_rebuild_max_diff"] <= 1e-9
    assert s["known_answer"]["live_vs_swap_max_dp"] <= bt.AGREEMENT_TOLERANCE
    assert set(s["modes"]) == set(bt.MODES)
    for mode, res in s["modes"].items():
        for f in ("off", "on", "on_minus_off"):
            assert np.isfinite(res[f]["diff"]), (mode, f)
        assert res["on_minus_off"]["diff"] == pytest.approx(
            res["on"]["diff"] - res["off"]["diff"], abs=1e-12)
    pm = out["per_match"]
    assert len(pm) == 40 and "ll|enemy-miss|on" in pm.columns
    # deterministic: the same inputs give the same numbers
    again = bt.replay(conn, _bundle(), b, draws=2, check=0, log=lambda *a: None)
    for mode in bt.MODES:
        assert again["summary"]["modes"][mode]["on"]["diff"] == s["modes"][mode]["on"]["diff"]


def test_the_replay_refuses_a_window_past_the_development_end(tmp_path):
    from valwr.model import holdout
    bt = _bt()
    conn = _replay_store(tmp_path, n_matches=3)
    b = types.SimpleNamespace(train_end=T0, val_end=holdout.DEVELOPMENT_END + 1)
    with pytest.raises(AssertionError):
        bt.replay(conn, _bundle(), b, check=0, log=lambda *a: None)


def test_the_model_is_a_required_argument():
    bt = _bt()
    with pytest.raises(SystemExit):
        bt.main([])
