"""In-match baselines: symmetry of the score table, overtime, clustered SEs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from valwr.inmatch import baselines as bl
from valwr.inmatch import extract, features
from valwr.inmatch.synthetic import build_match, swap_teams

DAY = 86_400


def _frame(matches):
    """What the baselines read, built by valwr.inmatch.features by name."""
    return features.from_matches(matches, bl.ROUND_INPUTS, labels=bl.LABEL_COLS)


def _random_states(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    own = rng.integers(0, 13, n)
    opp = rng.integers(0, 13, n)
    att = rng.random(n) < 0.5
    maps = rng.choice(["Ascent", "Bind", "Haven"], n)
    p = 1 / (1 + np.exp(-(0.3 * (own - opp) + 0.1 * np.where(att, 1, -1))))
    y = (rng.random(n) < p).astype(int)
    return own, opp, att, maps, y


def test_the_score_table_gives_exactly_one_minus_p_to_the_other_team():
    own, opp, att, maps, y = _random_states()
    t = bl.ScoreTable().fit(own, opp, att, maps, y)
    grid = [(a, b, s, m) for a in range(15) for b in range(15)
            for s in (True, False) for m in ("Ascent", "Bind", "Lotus")]
    a, b, s, m = (np.array(x) for x in zip(*grid))
    p = t.predict(a, b, s, m)
    q = t.predict(b, a, ~s, m)
    assert np.max(np.abs(p + q - 1)) < 1e-12


def test_swapping_team_labels_in_the_raw_match_gives_exactly_one_minus_p():
    own, opp, att, maps, y = _random_states()
    t = bl.ScoreTable().fit(own, opp, att, maps, y)
    m = build_match(winners=["Blue", "Red"] * 12 + ["Blue", "Blue"])

    def blue_view(match):
        r = features.from_matches([match], bl.SCORE_STATE_INPUTS).X
        return t.predict(r["score_blue_before"].to_numpy(), r["score_red_before"].to_numpy(),
                         (r["attacker"] == "Blue").to_numpy(), r["map"].to_numpy())

    assert np.max(np.abs(blue_view(m) + blue_view(swap_teams(m)) - 1)) < 1e-12


def test_overtime_states_collapse_onto_twelve_all():
    own, opp = bl.canon_ot([12, 13, 14, 15, 3], [12, 13, 15, 14, 9])
    assert own.tolist() == [12, 12, 12, 13, 3]
    assert opp.tolist() == [12, 12, 13, 12, 9]


def test_an_overtime_match_yields_overtime_states_from_a_single_perspective():
    m = build_match(winners=["Blue", "Red"] * 12 + ["Blue", "Red", "Red", "Red"])
    idx, rows, _, _ = extract.extract_match(m)
    s = bl.score_states(_frame([m]), pd.DataFrame([idx]))
    assert len(s) == len(rows) and s["y"].nunique() == 1
    assert (s["own"] + s["opp"]).max() == 27


def test_surrender_padding_never_becomes_a_score_state_or_a_round_row():
    m = build_match(winners=["Red"] * 9 + ["Red"] * 4, surrender_from=9)
    idx = extract.extract_match(m)[0]
    r = _frame([m])
    assert len(bl.score_states(r, pd.DataFrame([idx]))) == 10   # 9 played + surrender
    assert len(bl.round_rows(r)) == 9


def test_standard_errors_are_clustered_by_match_not_by_row():
    rng = np.random.default_rng(0)
    n = 400
    p = rng.random(n)
    y = (rng.random(n) < p).astype(float)
    ids = np.arange(n)
    t = 1_780_000_000 + ids * DAY            # one match per calendar day
    one = bl.evaluate({"m": p}, y, t, ids, draws=300, metric_draws=20)
    # The same matches, each contributing twenty identical rows: a row-level
    # bootstrap would shrink the SE by ~sqrt(20); resampling days must not.
    rep = bl.evaluate({"m": np.repeat(p, 20)}, np.repeat(y, 20), np.repeat(t, 20),
                      np.repeat(ids, 20), draws=300, metric_draws=20)
    se1, se20 = one["log_loss_se"].iloc[0], rep["log_loss_se"].iloc[0]
    assert abs(rep["log_loss"].iloc[0] - one["log_loss"].iloc[0]) < 1e-12
    assert 0.9 < se20 / se1 < 1.1
    assert rep["n_days"].iloc[0] == n and rep["n_matches"].iloc[0] == n


def test_paired_differences_against_the_reference_are_reported():
    rng = np.random.default_rng(3)
    p = rng.random(500)
    y = (rng.random(500) < p).astype(float)
    res = bl.evaluate({"B0": np.full(500, 0.5), "B1": p}, y,
                      1_780_000_000 + (np.arange(500) // 10) * DAY,
                      np.arange(500) // 5,
                      {"half": np.where(np.arange(500) < 250, "a", "b")},
                      reference="B0", draws=50, metric_draws=10)
    b1 = res[(res.model == "B1") & (res.group_by == "pooled")].iloc[0]
    b0 = res[(res.model == "B0") & (res.group_by == "pooled")].iloc[0]
    assert np.isclose(b1["d_log_loss"], b1["log_loss"] - b0["log_loss"])
    assert b1["d_log_loss_se"] > 0 and set(res["group_by"]) == {"pooled", "half"}


def test_metrics_match_their_textbook_definitions_with_unit_weights():
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    rng = np.random.default_rng(5)
    p = np.round(rng.random(300), 2)          # ties, to exercise the AUC tie rule
    y = (rng.random(300) < p).astype(float)
    r = bl.evaluate({"m": p}, y, 1_780_000_000 + np.arange(300) * DAY,
                    np.arange(300), draws=5, metric_draws=5).iloc[0]
    assert np.isclose(r["log_loss"], log_loss(y, np.clip(p, bl.EPS, 1 - bl.EPS)))
    assert np.isclose(r["brier"], brier_score_loss(y, p))
    assert np.isclose(r["auc"], roc_auc_score(y, p))


def test_the_attacker_rate_and_economy_model_fit_and_predict_probabilities():
    ms = [build_match(f"M{i}", map_name="Ascent" if i % 2 else "Bind") for i in range(12)]
    rr = bl.round_rows(_frame(ms))
    r0 = bl.AttackerRate().fit(rr["map"], rr["y"])
    r1 = bl.EconLogit().fit(rr)
    for q in (r0.predict(rr["map"]), r1.predict(rr)):
        assert len(q) == len(rr) and ((q > 0) & (q < 1)).all()
