"""The in-match models: no future, team swap, the opening, reproducible refits.

Synthetic matches only (valwr/inmatch/synthetic.py); nothing here opens the
database or the extraction.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from valwr.inmatch import extract, gate, live_model, match_model, prior, round_model
from valwr.inmatch.gate import Inputs, _Disguise, _plain, _truncate, swap_teams
from valwr.inmatch.synthetic import build_match


WEAPONS = ("Vandal", "Phantom", "Operator", "Spectre", "Classic", "Sheriff", "Guardian")
ARMORS = ({"name": "Heavy Armor"}, {"name": "Light Armor"}, None)


def _winners(rng, may_surrender=False) -> tuple[list[str], int | None]:
    """Round winners, and the round a surrender starts at (or None): the
    trailing team gives up once it trails by 3 or more after round 6."""
    b = r = 0
    seq = []
    while True:
        if may_surrender and len(seq) >= 6 and abs(b - r) >= 3 and rng.random() < 0.5:
            lead = "Blue" if b > r else "Red"
            return seq + [lead] * (13 - max(b, r)), len(seq)
        w = "Blue" if rng.random() < 0.5 else "Red"
        seq.append(w)
        b += w == "Blue"
        r += w == "Red"
        if (max(b, r) >= 13 and abs(b - r) >= 2) or (max(b, r) == 13 and min(b, r) < 12):
            return seq, None


def _vary(m, rng):
    """Make the columns the models read vary: weapons, armour, plant sites,
    missing economy, clutches. Phantom surrender rounds get the shape every
    phantom row in the real train data has: five players a side with
    economy present but nothing bought (all values zero)."""
    mid = m["metadata"]["match_id"]
    for rr in m["rounds"]:
        if rr["result"] == "Surrendered":
            for s in rr["stats"]:
                s["economy"].update(loadout_value=0, remaining=0, weapon=None, armor=None)
            continue
        if rr["plant"] is not None:
            rr["plant"]["site"] = str(rng.choice(["A", "B", "C"]))
        drop = rng.random() < 0.05            # a round with economy missing for a player
        for j, s in enumerate(rr["stats"]):
            if drop and j == 0:
                s["economy"] = None
                continue
            e = s["economy"]
            e["loadout_value"] = int(rng.integers(500, 5000))
            e["remaining"] = int(rng.integers(0, 4000))
            e["weapon"] = {"name": str(rng.choice(WEAPONS))}
            e["armor"] = ARMORS[int(rng.integers(3))]
        if rng.random() < 0.15:               # the winner loses four players first
            w = rr["winning_team"]
            lose = "Red" if w == "Blue" else "Blue"
            wt, lt = ("b", "r") if w == "Blue" else ("r", "b")
            for v in range(1, 5):
                m["kills"].append({
                    "time_in_round_in_ms": 2_000 + 500 * v, "time_in_match_in_ms": 0,
                    "round": rr["id"],
                    "killer": {"puuid": f"{mid}-{lt}{v}", "name": "k", "tag": "T",
                               "team": lose},
                    "victim": {"puuid": f"{mid}-{wt}{v}", "name": "v", "tag": "T",
                               "team": w},
                    "assistants": [], "weapon": {"name": "Vandal"}})


def _world(n=160, seed=0):
    """Rounds, events, match table and labels of `n` random matches; every
    fourth match (M001, M005, ...) may end in a surrender."""
    rng = np.random.default_rng(seed)
    idx, rounds, events = [], [], []
    for i in range(n):
        winners, sur = _winners(rng, may_surrender=i % 4 == 1)
        m = build_match(f"M{i:03d}", started_at=1_790_000_000 + 5400 * i,
                        winners=winners, surrender_from=sur,
                        map_name=("Ascent", "Bind", "Haven")[i % 3])
        _vary(m, rng)
        ir, r_, e_, _ = extract.extract_match(m)
        idx.append(ir)
        rounds += r_
        events += e_
    idx = pd.DataFrame(idx)
    matches = pd.DataFrame({"match_id": idx["match_id"], "started_at": idx["started_at"],
                            "map": idx["map"],
                            "prior_blue": rng.uniform(0.3, 0.7, len(idx))})
    lab = pd.DataFrame({"match_id": idx["match_id"],
                        "y": (idx["winner"] == "Blue").astype(np.int8)})
    return pd.DataFrame(rounds), pd.DataFrame(events), matches, lab


def _surrendered(world) -> list[str]:
    rounds = world[0]
    return sorted(set(rounds.loc[~rounds["post_played"].astype(bool), "match_id"]))


@pytest.fixture(scope="module")
def world():
    return _world()


def _match_inputs(world, mids=None):
    rounds, events, matches, lab = world
    if mids is not None:
        rounds = rounds[rounds["match_id"].isin(mids)]
        matches = matches[matches["match_id"].isin(mids)]
    st = rounds.loc[rounds["post_state_valid"], ["match_id", "round_no"]]
    return Inputs(_plain(rounds.reset_index(drop=True)), pd.DataFrame(),
                  matches.reset_index(drop=True), st.reset_index(drop=True)), lab


def _round_inputs(world, mids=None):
    rounds, events, matches, _ = world
    if mids is not None:
        rounds = rounds[rounds["match_id"].isin(mids)]
        events = events[events["match_id"].isin(mids)]
        matches = matches[matches["match_id"].isin(mids)]
    grid = gate.round_state_grid(rounds, events)
    lab = grid.drop_duplicates(["match_id", "round_no"])[["match_id", "round_no", "y"]]
    x = Inputs(_plain(rounds.reset_index(drop=True)), _plain(events.reset_index(drop=True)),
               matches.drop(columns="prior_blue").reset_index(drop=True),
               grid[["match_id", "round_no", "t_ms"]].reset_index(drop=True))
    return x, lab.reset_index(drop=True)


ALL_MATCH_DESIGNS = (*match_model.DESIGNS, live_model.DESIGN)


def _live_only(x):
    """The inputs with every column a live match cannot show removed."""
    return Inputs(x.rounds[live_model.LIVE_COLUMNS], x.events, x.matches, x.states)


def _fit_match(x, lab, design):
    return (live_model if design == live_model.DESIGN else match_model).fit(x, lab, design)


@pytest.fixture(scope="module")
def match_models(world):
    x, lab = _match_inputs(world)
    return {**{d: match_model.fit(x, lab, d) for d in match_model.DESIGNS},
            live_model.DESIGN: live_model.fit(_live_only(x), lab)}


@pytest.fixture(scope="module")
def round_models(world):
    x, lab = _round_inputs(world)
    return {d: round_model.fit(x, lab, d) for d in round_model.DESIGNS}


# --------------------------------------------------------------------------
# Model A


@pytest.mark.parametrize("design", ALL_MATCH_DESIGNS)
def test_cutting_a_match_at_any_round_leaves_earlier_predictions_unchanged(
        world, match_models, design):
    model = match_models[design]
    for mid in ("M007", "M100", *_surrendered(world)[:4]):
        x, _ = _match_inputs(world, [mid])
        full = model.predict(x).set_index("round_no")["p"]
        for r in sorted(x.states["round_no"]):
            cut = model.predict(_truncate(x, int(r), None)).set_index("round_no")["p"]
            assert np.abs(cut - full.loc[cut.index]).max() <= 1e-12


@pytest.mark.parametrize("design", ALL_MATCH_DESIGNS)
def test_swapping_the_teams_gives_one_minus_p(world, match_models, design):
    x, _ = _match_inputs(world, [f"M{i:03d}" for i in range(0, 160, 7)])
    p = match_models[design].predict(x)["p"].to_numpy()
    q = match_models[design].predict(swap_teams(x))["p"].to_numpy()
    assert np.abs(q - (1 - p)).max() <= 1e-9


@pytest.mark.parametrize("design", ALL_MATCH_DESIGNS)
def test_the_opening_prediction_is_the_prior_exactly(world, match_models, design):
    x, _ = _match_inputs(world)
    out = match_models[design].predict(x)
    r0 = out[out["round_no"] == 0]
    want = r0["match_id"].map(dict(zip(x.matches["match_id"], x.matches["prior_blue"])))
    assert (r0["p"].to_numpy() == want.to_numpy()).all()
    assert (out.loc[out["round_no"] > 0, "p"] != 0.5).any()


@pytest.mark.parametrize("design", ALL_MATCH_DESIGNS)
def test_a_refit_on_disguised_shuffled_inputs_reproduces_the_predictions(
        world, match_models, design):
    x, lab = _match_inputs(world)
    d = _Disguise.make(x.matches["match_id"], np.random.default_rng(3))
    perm = np.random.default_rng(4).permutation(len(x.rounds))
    xs = Inputs(x.rounds.iloc[perm].reset_index(drop=True), x.events,
                x.matches.iloc[::-1].reset_index(drop=True), x.states)
    refit = _fit_match(d.inputs(xs), d.frame(lab), design)
    got = refit.predict(d.inputs(x))["p"].to_numpy()
    want = match_models[design].predict(x)["p"].to_numpy()
    assert np.abs(got - want).max() <= 1e-9


def test_the_running_features_count_only_completed_rounds(world):
    rounds = world[0]
    one = rounds[rounds["match_id"] == "M010"].sort_values("round_no")
    f = match_model.round_features(one).set_index("round_no")
    assert f.loc[0, ["kd_rate", "fb_net", "clutch_net", "streak"]].eq(0).all()
    # Round 1's streak is round 0's winner.
    w0 = one.iloc[0]["post_winner"]
    assert f.loc[1, "streak"] == (1 if w0 == "Blue" else -1)


def test_a_match_without_a_prior_is_refused(world, match_models):
    x, _ = _match_inputs(world, ["M001"])
    x.matches["prior_blue"] = np.nan
    with pytest.raises(ValueError, match="prior"):
        match_models["MA-1"].predict(x)


@pytest.mark.parametrize("design", ALL_MATCH_DESIGNS)
def test_the_temperature_keeps_the_model_odd(world, match_models, design):
    """Whatever the temperature, swapping the teams gives exactly 1 - p, and
    the temperature does change the predictions (it is applied)."""
    import copy
    x, _ = _match_inputs(world, [f"M{i:03d}" for i in range(1, 160, 9)])
    m = copy.copy(match_models[design])
    seen = []
    for t in (0.3, match_models[design].temperature, 2.5):
        m.temperature = t
        p = m.predict(x)["p"].to_numpy()
        q = m.predict(swap_teams(x))["p"].to_numpy()
        assert np.abs(q - (1 - p)).max() <= 1e-9
        seen.append(p)
    later = x.states["round_no"].to_numpy() > 0
    assert np.abs(seen[0][later] - seen[2][later]).max() > 1e-3


def test_the_live_model_needs_only_live_columns(world, match_models):
    """ML-1 fitted and run on LIVE_COLUMNS alone equals ML-1 handed
    everything, and its candidate declares exactly those columns."""
    x, lab = _match_inputs(world)
    model = match_models["ML-1"]
    a = model.predict(_live_only(x))["p"].to_numpy()
    assert np.array_equal(a, model.predict(x)["p"].to_numpy())
    assert not {c for c in live_model.LIVE_COLUMNS
                if c.startswith("post_")} - {"post_played", "post_winner"}
    c = _candidate("match_ml1")
    assert c.columns == {"rounds": live_model.LIVE_COLUMNS, "events": []}


def test_the_live_path_features_match_a_plain_walk_through_each_match(world):
    """Every path feature against an independent round-by-round count."""
    x, _ = _match_inputs(world, [f"M{i:03d}" for i in range(0, 160, 3)])
    got = live_model.path_features(x.rounds).set_index(["match_id", "round_no"])
    seen_ot = False
    for mid, g in x.rounds.groupby("match_id"):
        won = []                                     # +1 Blue, -1 Red, 0 unplayed
        att = []
        for r in g.sort_values("round_no").itertuples():
            n = r.round_no
            seen_ot |= n > 24
            f = got.loc[(mid, n)]
            back = [won[-k] if len(won) >= k else 0 for k in (1, 2, 3)]
            assert [f["w1"], f["w2"], f["w3"]] == back
            assert f["mom"] == pytest.approx(sum(w * 0.7 ** i for i, w in
                                                 enumerate(reversed(won))))

            def run(seq):
                k = 0
                while k < len(seq) and seq[-1 - k] == seq[-1] != 0:
                    k += 1
                return max(-5, min(5, k * seq[-1])) if seq else 0
            assert f["streak"] == run(won)
            start = 0 if n < 12 else 12 if n < 24 else n
            half = [w for w in won[start:] if w]
            assert f["half_streak"] == run(half)
            pist = won[0] if 1 <= n <= 3 else won[12] if 13 <= n <= 15 else 0
            assert [f["pp1"], f["pp2"], f["pp3"]] == [
                pist * (n in (k, 12 + k)) for k in (1, 2, 3)]
            assert f["half1"] == (sum(won[:12]) if n >= 12 else 0)
            played = max(sum(w != 0 for w in won), 1)
            assert f["att_net"] == pytest.approx(
                sum(w for w, a in zip(won, att) if w == a) / played)
            assert f["def_net"] == pytest.approx(
                sum(w for w, a in zip(won, att) if w == -a) / played)
            won.append((1 if r.post_winner == "Blue" else -1) if r.post_played else 0)
            att.append(1 if r.attacker == "Blue" else -1)
    assert seen_ot


def test_the_attacker_rule_matches_every_synthetic_round(world):
    r = world[0]
    assert [live_model.attacker_of(int(n)) for n in r["round_no"]] == list(r["attacker"])


def test_the_fallback_is_the_prior_at_nil_nil_and_follows_the_score(match_models):
    m = match_models["ML-1"]
    assert m.fallback(0, 0, "Ascent", 0.61) == 0.61
    # The two sides differ, so this is not an exact mirror: ahead beats level
    # beats behind.
    p = [m.fallback(b, 12 - b, "Ascent", 0.5) for b in (3, 6, 9)]
    assert p[0] < p[1] < p[2] and all(0 < q < 1 for q in p)


def test_the_fitted_temperature_is_inside_its_bounds():
    z = np.linspace(-2, 2, 101)
    y = (np.random.default_rng(0).random(101) < 1 / (1 + np.exp(-1.5 * z))).astype(float)
    assert 0.05 < match_model._temperature(z, y) < 5.0


ECON_KEYS = ("loadout", "remaining", "rifles", "ops", "heavy_armor", "armor", "econ_n")


def _econ_cols(rounds):
    return [f"{t}_{k}" for t in ("blue", "red") for k in ECON_KEYS
            if f"{t}_{k}" in rounds.columns]


def _phantom_variants(rounds):
    """The phantom rows' economy as the extractor could leave it: all zero
    (what it does), null, zero with a partial player count, and a copy of the
    last played round's values."""
    ph = ~rounds["post_played"].astype(bool).to_numpy()
    cols = _econ_cols(rounds)
    out = {}
    r = rounds.copy()
    for c in cols:
        r[c] = r[c].astype("Float64")
        r.loc[ph, c] = pd.NA
    out["null"] = r
    r = rounds.copy()
    for c in cols:
        r[c] = r[c].astype("Int64")
        r.loc[ph, c] = 3 if c.endswith("econ_n") else 0
    out["partial"] = r
    r = rounds.copy()
    played = rounds[~ph]
    last = played.loc[played.groupby("match_id")["round_no"].idxmax()].set_index("match_id")
    for c in cols:
        r.loc[ph, c] = last.loc[r.loc[ph, "match_id"], c].to_numpy()
    out["last_played_copy"] = r
    return out


@pytest.mark.parametrize("design", match_model.DESIGNS)
def test_a_phantom_rounds_own_economy_never_reaches_the_prediction(world, match_models,
                                                                   design):
    """At the moment-of-surrender state the economy inputs are the last
    played round's: every form the phantom row's economy takes gives the
    same prediction. (The rule reads round-start columns only; the gate nulls
    the cut round's post_ columns, so post_played cannot be used to spot a
    phantom round at prediction time.)"""
    mids = _surrendered(world)
    x, _ = _match_inputs(world, mids)
    model = match_models[design]
    base = model.predict(x)["p"].to_numpy()
    assert (~x.rounds["post_played"].astype(bool)).any()
    for name, r in _phantom_variants(x.rounds).items():
        got = model.predict(Inputs(r, x.events, x.matches, x.states))["p"].to_numpy()
        assert np.abs(got - base).max() <= 1e-12, name


def test_a_phantom_rounds_features_equal_a_round_with_the_last_played_economy(world):
    mids = _surrendered(world)
    x, _ = _match_inputs(world, mids)
    f = match_model.round_features(x.rounds).set_index(["match_id", "round_no"])
    r = x.rounds
    ph = r.loc[~r["post_played"].astype(bool) & r["post_state_valid"].astype(bool)]
    played = r[r["post_played"].astype(bool)]
    for mid, rn in zip(ph["match_id"], ph["round_no"]):
        last = played.loc[played["match_id"] == mid, "round_no"].max()
        for c in ("d_loadout", "d_remaining", "d_rifles", "d_ops", "d_heavy", "d_armor",
                  "econ_missing", "tot_loadout"):
            assert f.loc[(mid, rn), c] == f.loc[(mid, last), c], c
    assert (f.loc[list(zip(ph["match_id"], ph["round_no"])), "tot_loadout"] > 0).all()


def test_the_training_matrix_ignores_phantom_economy(world):
    """Refitting on rounds whose phantom rows hold other economy values gives
    the same model."""
    x, lab = _match_inputs(world)
    a = match_model.fit(x, lab, "MA-2")
    r = _phantom_variants(x.rounds)["null"]
    b = match_model.fit(Inputs(r, x.events, x.matches, x.states), lab, "MA-2")
    assert np.abs(a.coef - b.coef).max() == 0 and a.temperature == b.temperature


def test_the_played_round_filter_is_the_gates(world):
    """match_model.played_rounds keeps exactly the rows gate.PHANTOM_FILTER
    keeps (the line the gate documents), and removes every unplayed round:
    the moment of surrender and the padding after it."""
    mids = _surrendered(world)
    x, _ = _match_inputs(world, mids)
    rounds = x.rounds
    assert (~rounds["post_played"].astype(bool)).sum() > len(mids)   # padding too
    ns = {"rounds": rounds.copy()}
    exec(gate.PHANTOM_FILTER, {}, ns)
    want = ns["rounds"].reset_index(drop=True)
    got = match_model.played_rounds(rounds)
    pd.testing.assert_frame_equal(got, want)
    assert got["post_played"].astype(bool).all()


def test_model_b_inputs_drop_unplayed_rounds_and_their_events(world, round_models):
    """round_model.drop_unplayed keeps the gate's rows (gate.PHANTOM_FILTER)
    and drops events on unplayed rounds; MB-2's predictions are unchanged,
    since no state falls on an unplayed round."""
    mids = _surrendered(world)
    x, _ = _round_inputs(world, mids)
    ph = x.rounds.loc[~x.rounds["post_played"].astype(bool), ["match_id", "round_no"]]
    stray = x.events.iloc[:3].copy()             # events planted on unplayed rounds
    stray["match_id"] = ph["match_id"].to_numpy()[:3]
    stray["round_no"] = ph["round_no"].to_numpy()[:3]
    ev = pd.concat([x.events, stray], ignore_index=True)
    r, e = round_model.drop_unplayed(x.rounds, ev)
    ns = {"rounds": x.rounds.copy()}
    exec(gate.PHANTOM_FILTER, {}, ns)
    pd.testing.assert_frame_equal(r, ns["rounds"].reset_index(drop=True))
    pd.testing.assert_frame_equal(e, x.events)
    model = round_models["MB-2"]
    before = model.predict(x)["p"].to_numpy()
    after = model.predict(Inputs(r, e, x.matches, x.states))["p"].to_numpy()
    assert np.array_equal(before, after)


def test_duplicate_rounds_are_refused(world, match_models, round_models):
    x, _ = _match_inputs(world, ["M003"])
    dup = Inputs(pd.concat([x.rounds, x.rounds.iloc[[2]]], ignore_index=True),
                 x.events, x.matches, x.states)
    with pytest.raises(ValueError, match="duplicate"):
        match_models["MA-2"].predict(dup)
    xr, _ = _round_inputs(world, ["M003"])
    dup = Inputs(pd.concat([xr.rounds, xr.rounds.iloc[[2]]], ignore_index=True),
                 xr.events, xr.matches, xr.states)
    with pytest.raises(ValueError, match="duplicate"):
        round_models["MB-2"].predict(dup)


# --------------------------------------------------------------------------
# Model B


def test_the_round_model_is_marked_offline_only():
    assert round_model.OFFLINE_ONLY is True
    assert "OFFLINE ONLY" in round_model.__doc__


@pytest.mark.parametrize("design", round_model.DESIGNS)
def test_cutting_a_round_at_any_state_leaves_earlier_predictions_unchanged(
        world, round_models, design):
    model = round_models[design]
    x, _ = _round_inputs(world, ["M020"])
    full = model.predict(x).set_index(["round_no", "t_ms"])["p"]
    for r in sorted(x.states["round_no"].unique()):
        for t in x.states.loc[x.states["round_no"] == r, "t_ms"]:
            cut = model.predict(_truncate(x, r, int(t))).set_index(["round_no", "t_ms"])["p"]
            assert np.abs(cut - full.loc[cut.index]).max() <= 1e-12


def test_no_round_state_falls_on_a_phantom_round(world, round_models):
    """Model B's states come from the gate's grid over played rounds only, so a
    phantom round's economy cannot reach it: altering it changes nothing."""
    x, _ = _round_inputs(world, _surrendered(world))
    ph = x.rounds.loc[~x.rounds["post_played"].astype(bool), ["match_id", "round_no"]]
    assert len(ph)
    keys = set(zip(ph["match_id"], ph["round_no"]))
    assert not any(k in keys for k in zip(x.states["match_id"], x.states["round_no"]))
    for d, model in round_models.items():
        base = model.predict(x)["p"].to_numpy()
        for name, r in _phantom_variants(x.rounds).items():
            got = model.predict(Inputs(r, x.events, x.matches, x.states))["p"].to_numpy()
            assert np.abs(got - base).max() <= 1e-12, (d, name)
        r = x.rounds.copy()
        for c in _econ_cols(r):
            r.loc[~r["post_played"].astype(bool), c] = 7777
        got = model.predict(Inputs(r, x.events, x.matches, x.states))["p"].to_numpy()
        assert np.abs(got - base).max() <= 1e-12, (d, "arbitrary")


@pytest.mark.parametrize("design", round_model.DESIGNS)
def test_a_round_refit_on_disguised_inputs_reproduces_the_predictions(
        world, round_models, design):
    x, lab = _round_inputs(world)
    d = _Disguise.make(x.matches["match_id"], np.random.default_rng(5))
    refit = round_model.fit(d.inputs(x), d.frame(lab), design)
    got = refit.predict(d.inputs(x))["p"].to_numpy()
    want = round_models[design].predict(x)["p"].to_numpy()
    assert np.abs(got - want).max() <= 1e-9


def test_features_built_in_blocks_equal_features_built_at_once(world, monkeypatch):
    x, _ = _round_inputs(world)
    st = x.states[round_model.sample_mask(x.states)].reset_index(drop=True)
    whole = round_model.state_features(x, st)
    monkeypatch.setattr(round_model, "FIT_CHUNK_MATCHES", 17)
    parts = round_model._features_chunked(x, st)
    pd.testing.assert_frame_equal(whole, parts)


@pytest.mark.parametrize("design", round_model.DESIGNS)
def test_the_design_matrix_built_in_blocks_equals_the_whole(world, monkeypatch, design):
    x, _ = _round_inputs(world)
    st = x.states[round_model.sample_mask(x.states)].reset_index(drop=True)
    maps = ["Ascent", "Bind", "Haven"]
    whole = round_model.design_matrix(round_model.state_features(x, st), design, maps)
    monkeypatch.setattr(round_model, "FIT_CHUNK_MATCHES", 17)
    parts = round_model._design_chunked(x, st, design, maps)
    assert np.array_equal(whole, parts)
    # As the gate hands them over: categorical ids, with unused categories.
    def cat(df):
        ids = df["match_id"].astype(str)
        cats = sorted(set(ids) | {"zz-unused"})
        return df.assign(match_id=pd.Categorical(ids, categories=cats))
    xc = gate.Inputs(cat(x.rounds), cat(x.events), cat(x.matches), cat(x.states))
    stc = cat(st)
    assert np.array_equal(whole, round_model._design_chunked(xc, stc, design, maps))


def test_the_training_sample_is_a_third_and_ignores_match_ids(world):
    x, _ = _round_inputs(world)
    m = round_model.sample_mask(x.states)
    assert 0.30 < m.mean() < 0.37
    d = _Disguise.make(x.matches["match_id"], np.random.default_rng(1))
    assert (round_model.sample_mask(d.inputs(x).states) == m).all()


# --------------------------------------------------------------------------
# The prior


def _fake_parts(tmp_path, rng):
    t = np.sort(rng.integers(prior.C1 - 30 * 86400, prior.TRAIN_END, 3000))
    X = rng.normal(size=(3000, 4))
    y = (rng.random(3000) < 1 / (1 + np.exp(-X[:, 0]))).astype(int)
    df = pd.DataFrame({"match_id": [f"T{i}" for i in range(3000)], "started_at": t,
                       "target": y, **{f"d_f{j}": X[:, j] for j in range(4)}})
    parts = tmp_path / "parts"
    parts.mkdir()
    df.to_parquet(parts / "part-000.parquet")
    (parts / "_DONE.json").write_text('{"n_targets": 3000}')
    return df, parts


@pytest.mark.parametrize("scheme", [
    {"cutoffs": prior.CUTOFFS, "min_fit": 0, "gap": prior.GAP, "k": 2},
    {"cutoffs": prior.DAILY_CUTOFFS, "min_fit": 900, "gap": prior.GAP, "k": 12}],
    ids=["weekly", "daily"])
def test_every_prior_is_fitted_only_on_earlier_matches(tmp_path, monkeypatch, scheme):
    rng = np.random.default_rng(0)
    df, parts = _fake_parts(tmp_path, rng)
    # Committed-matrix rows the val/dev-test prior model must not learn from:
    # 4 train matches that started inside the gap before TRAIN_END, and 40
    # validation/dev-test matches (which it predicts).
    r2 = np.random.default_rng(1)
    late_t = np.r_[prior.TRAIN_END - 1800 + np.arange(4) * 60,
                   prior.TRAIN_END + 5 + np.arange(40) * 3600]
    later = pd.DataFrame({"match_id": [f"G{i}" for i in range(4)]
                          + [f"V{i}" for i in range(40)], "started_at": late_t,
                          "target": r2.integers(0, 2, 44),
                          **{f"d_f{j}": r2.normal(size=44) for j in range(4)}})
    committed = {"m": pd.concat([df, later], ignore_index=True)}
    monkeypatch.setattr(prior, "_committed_matrix", lambda: committed["m"].copy())
    index = pd.concat([df[["match_id", "started_at"]], later[["match_id", "started_at"]],
                       pd.DataFrame({"match_id": ["NOFEAT"], "started_at": [prior.C1 + 9]})])
    kw = {k: scheme[k] for k in ("cutoffs", "min_fit", "gap")}

    def table_of(parts_dir):
        return prior.prior_table(index, parts_dir, log=lambda *_: None, **kw)
    table = table_of(parts)
    st = index.set_index("match_id")["started_at"]
    assert (table["fitted_through"].to_numpy()
            < st.loc[table["match_id"]].to_numpy()).all()
    assert table.set_index("match_id").loc["NOFEAT", "p"] == prior.NO_PRIOR
    assert (table.set_index("match_id").loc[df.loc[df["started_at"] < prior.C1, "match_id"],
                                            "source"] == "none").all()
    if scheme["min_fit"]:
        assert (table["source"] == "thin").any()
    k = scheme["k"]
    cut = (*scheme["cutoffs"], prior.TRAIN_END)
    lo, hi = cut[k], cut[k + 1]
    fold = df.loc[(df["started_at"] >= lo) & (df["started_at"] < hi), "match_id"]
    t1 = table.set_index("match_id")
    assert len(fold) and (t1.loc[fold, "source"] == f"fold{k + 1}").all()
    assert (t1.loc[fold, "fitted_through"] == lo - scheme["gap"] - 1).all()
    # Flipping the outcomes of every match that started within the gap before
    # the cutoff, of the fold's own matches and of every later one, leaves
    # that fold's priors unchanged: a fold that trained on its own matches
    # (or on matches still running at its cutoff) fails here.
    df2 = df.copy()
    df2.loc[df2["started_at"] >= lo - scheme["gap"], "target"] ^= 1
    parts2 = tmp_path / "parts2"
    parts2.mkdir()
    df2.to_parquet(parts2 / "part-000.parquet")
    (parts2 / "_DONE.json").write_text('{"n_targets": 3000}')
    t2 = table_of(parts2).set_index("match_id")
    assert np.array_equal(t1.loc[fold, "p"].to_numpy(), t2.loc[fold, "p"].to_numpy())
    # The validation/dev-test prior: flipping every committed-matrix outcome
    # from TRAIN_END - gap on (the gap's train matches and every validation
    # and dev-test match) leaves it unchanged. A model fitted on all rows, or
    # without the gap, fails here.
    vids = [f"V{i}" for i in range(40)]
    assert (t1.loc[vids, "source"] == "train-model").all()
    assert (t1.loc[vids, "fitted_through"] == prior.TRAIN_END - scheme["gap"] - 1).all()
    m2 = committed["m"].copy()
    flip = m2["started_at"] >= prior.TRAIN_END - scheme["gap"]
    assert flip.sum() >= 44
    m2.loc[flip, "target"] ^= 1
    committed["m"] = m2
    t3 = table_of(parts).set_index("match_id")
    assert np.array_equal(t1.loc[vids, "p"].to_numpy(), t3.loc[vids, "p"].to_numpy())


# --------------------------------------------------------------------------
# Candidate files (imported only; paths not resolved, no data read)


def _candidate_module(name):
    import importlib.util
    from pathlib import Path
    path = Path(gate.__file__).resolve().parent / "candidates" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"cand_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _candidate(name):
    return _candidate_module(name).CANDIDATE


@pytest.mark.parametrize("name", ["match_ma2", "match_ml1", "round_mb2"])
def test_candidate_fit_reads_nothing_from_disk_and_follows_its_inputs(world, monkeypatch,
                                                                      name):
    """fit() learns from the inputs it is handed: it opens no file (the
    pickled model is read by predict() only, cached in the module's
    `_model`), and fitting on half the training matches moves predictions."""
    import builtins
    import pickle
    mod = _candidate_module(name)
    inputs = _round_inputs if name == "round_mb2" else _match_inputs
    x, lab = inputs(world)
    half = sorted(set(world[2]["match_id"]))[::2]
    xh, labh = inputs(world, half)

    def refuse(*a, **k):
        raise AssertionError("fit() touched the disk")
    real_open = builtins.open

    def only_linux_library_list(file, *a, **k):
        # threadpoolctl looks there for the loaded maths libraries; not a data file
        return real_open(file, *a, **k) if file == "/proc/self/maps" else refuse()
    monkeypatch.setattr(builtins, "open", only_linux_library_list)
    monkeypatch.setattr(pickle, "load", refuse)
    monkeypatch.setattr(pd, "read_parquet", refuse)
    sentinel = object()
    mod._model = sentinel
    full = mod.CANDIDATE.fit(x, lab)
    part = mod.CANDIDATE.fit(xh, labh)
    assert mod._model is sentinel
    p_full, p_part = full(x)["p"].to_numpy(), part(x)["p"].to_numpy()
    assert np.abs(p_full - p_part).max() > 1e-6


def test_candidate_files_declare_the_contract():
    from valwr.model.holdout import TRAIN_END
    a, b = _candidate("match_ma2"), _candidate("round_mb2")
    live = _candidate("match_ml1")
    assert (a.kind, live.kind, b.kind) == ("match", "match", "round")
    for c in (a, live, b):
        assert c.validation_fitted == []
        assert c.train_end == TRAIN_END
        assert callable(c.fit) and callable(c.predict)
        assert not c.name.startswith("known_answer_")
    assert a.prior["scheme"] == live.prior["scheme"] == "time-forward"
    assert gate.prior_manifest_path(a.prior["table"]).name == "prior.manifest.json"
    assert a.columns["events"] == [] and b.columns["events"]
    assert b.prior is None and b.notes["offline_only"] is True
    assert round_model.OFFLINE_ONLY is True


# --------------------------------------------------------------------------
# Dry judgement: the real candidate modules through the gate's whole judge,
# on the gate tests' synthetic world (no real data, no ledger).

DRY_MUST_NOT_FAIL = ("predictions", "surrender", "slice", "declared", "consistency",
                     "no_future", "antisymmetry", "refit", "half_refit", "opening", "sanity")


def _gate_tests():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parent / "test_inmatch_gate.py"
    spec = importlib.util.spec_from_file_location("gate_tests_for_dry_judgement", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def dry_world():
    """Synthetic development data in the real train / validation / dev-test
    windows (every fourth match surrendered), and a weak time-forward prior
    for every match, as tools/inmatch_prior.py would write it."""
    gt = _gate_tests()
    data = gt.synth(seed=5, per_day={"train": 20, "val": 40, "test": 10}, surrender_every=4)
    idx = data.index
    sp = gate._split_of(idx)
    rng = np.random.default_rng(11)
    p = 1 / (1 + np.exp(-rng.normal(0, 0.3, len(idx))))
    is_train = sp == "train"
    table = pd.DataFrame({
        "match_id": idx["match_id"].astype(str).to_numpy(object),
        "started_at": idx["started_at"].to_numpy(np.int64), "p": p,
        "fitted_through": np.where(is_train, prior.CUTOFFS[-1] - prior.GAP - 1,
                                   prior.TRAIN_END - prior.GAP - 1).astype(np.int64),
        "source": np.where(is_train, f"fold{len(prior.CUTOFFS)}", "train-model")})
    assert (table["fitted_through"] < table["started_at"]).all()
    return data, sp, table


def _dry_candidate(name, data, sp, table, out):
    """The real module, loaded as the gate loads it, with its files written by
    tools/inmatch_models.write_candidate (the code path of the real files)
    into `out`, and the module's paths pointed there."""
    import dataclasses
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(gate.ROOT) / "tools"))
    import inmatch_models as im
    path = Path(gate.__file__).resolve().parent / "candidates" / f"{name}.py"
    cand, _ = gate.load_candidate(path)
    kind = cand.kind
    tpath = out / "prior.parquet"
    table.to_parquet(tpath, index=False)
    prior.write_manifest(tpath, "tools/inmatch_prior.py table", prior.SCHEME)
    pr = dict(zip(table["match_id"], table["p"]))
    idx = data.index
    m = pd.DataFrame({"match_id": idx["match_id"].astype(str).to_numpy(object),
                      "started_at": idx["started_at"].to_numpy(np.int64),
                      "map": idx["map"].astype(str).to_numpy(object),
                      "winner": idx["winner"].astype(str).to_numpy(object)})
    m["prior_blue"] = m["match_id"].map(pr).to_numpy(np.float64)
    r_sp = gate._split_of(data.rounds)
    e_sp = gate._split_of(data.events) if len(data.events) else np.zeros(0, object)

    def inputs(s, sample):
        mm = m[sp == s].reset_index(drop=True)
        if kind == "match":
            cols = [*cand.columns["rounds"], "post_state_valid"]
            return im.assemble_match_inputs(mm, data.rounds.loc[r_sp == s, cols]
                                            .reset_index(drop=True))
        r = data.rounds.loc[r_sp == s, round_model.ROUND_COLUMNS].reset_index(drop=True)
        e = data.events.loc[e_sp == s, round_model.EVENT_COLUMNS].reset_index(drop=True)
        return im.assemble_round_inputs(mm.drop(columns=["winner", "prior_blue"]), r, e,
                                        sample=sample)
    xtr, lab = inputs("train", True)
    design = cand.notes["design"]
    im.write_candidate(kind, design, xtr, lab, lambda s: inputs(s, False)[0], out)
    stem = f"{kind}_{design}"
    cand.predict.__globals__["DIR"] = out          # where _predict reads its pickle
    cand.predict.__globals__["_model"] = None
    return dataclasses.replace(
        cand, predictions=out / f"{stem}.predictions.parquet",
        train_match_ids=out / f"{stem}.train_ids.txt",
        artifacts=[out / f"{stem}.model.pkl"],
        prior=None if cand.prior is None else {**cand.prior, "table": tpath})


@pytest.mark.parametrize("name", ["match_ma2", "match_ml1", "round_mb2"])
def test_the_real_candidate_modules_pass_the_gates_contract_on_synthetic_data(
        dry_world, tmp_path, monkeypatch, name):
    """Every requirement runs, and none fails for a contract, declaration,
    prior, refit, half-refit, no-future, swap, opening or sanity reason. (The
    primary and calibration are not asserted: the synthetic world is not the
    real one.)"""
    data, sp, table = dry_world
    monkeypatch.setattr(gate, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(gate, "ARTIFACT_ROOTS", (*gate.ARTIFACT_ROOTS, tmp_path))
    monkeypatch.setitem(gate.CHECK_MATCHES, "round", 3)
    cand = _dry_candidate(name, data, sp, table, tmp_path)
    res = gate.judge(cand, data, check_seed=7, report_draws=50)
    got = {r.name: r for r in res.requirements}
    assert {n for n, _ in gate.ALL_REQUIREMENTS} <= set(got)
    not_run = {n: r.detail for n, r in got.items() if r.status == "NOT RUN"}
    assert not not_run, not_run
    failed = {n: got[n].detail for n in DRY_MUST_NOT_FAIL if not got[n].ok}
    assert not failed, failed
    assert not (tmp_path / "ledger.jsonl").exists()


def test_prior_parts_are_never_reused_for_another_match_list(tmp_path):
    prior._same_targets(tmp_path, ["a", "b"])
    prior._same_targets(tmp_path, ["a", "b"])                   # a plain resume
    with pytest.raises(RuntimeError, match="another match list"):
        prior._same_targets(tmp_path, ["a", "new", "b"])
    (tmp_path / "_TARGETS.json").unlink()
    (tmp_path / "part-000.parquet").write_bytes(b"")
    with pytest.raises(RuntimeError, match="another match list"):
        prior._same_targets(tmp_path, ["a", "b"])               # parts of unknown origin


def test_an_unfinished_prior_build_is_not_read(tmp_path):
    row = pd.DataFrame({"match_id": ["a"], "started_at": [1], "target": [1.0]})
    row.to_parquet(tmp_path / "part-000.parquet")
    with pytest.raises(RuntimeError, match="unfinished"):
        prior._read_parts(tmp_path)
    (tmp_path / "_DONE.json").write_text(json.dumps({"n_targets": prior.CHUNK + 1}))
    with pytest.raises(RuntimeError, match="expected 2"):
        prior._read_parts(tmp_path)
    (tmp_path / "_DONE.json").write_text(json.dumps({"n_targets": prior.CHUNK}))
    assert list(prior._read_parts(tmp_path)["match_id"]) == ["a"]
