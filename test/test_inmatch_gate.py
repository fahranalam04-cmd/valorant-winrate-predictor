"""The in-match acceptance gate decides mechanically, from its own data.

Synthetic development data built from valwr.inmatch.synthetic: matches in the
real train, validation and dev-test windows. Each match has a hidden team
strength `s` that drives who wins its rounds. From round 1 on (pistol rounds
excepted), `s` is also visible in a round-start column, remaining credits.
B1 and the alive/spike/time table cannot see it, so a candidate that reads it
has a true, honest gain. The candidates here are written the way a builder
would write them, against the documented contract; the leaky ones (E1-E3, a
keyed side table, an undeclared calibrator) are the counterexamples an
independent review of the gate wrote.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from valwr.inmatch import baselines as bl
from valwr.inmatch import extract, features
from valwr.inmatch import gate as G
from valwr.inmatch import split
from valwr.inmatch.synthetic import build_match

ROOT = pathlib.Path(__file__).resolve().parent.parent
DAY = 86_400
B = split.boundaries()
SPANS = {"train": (B.train_end - 30 * DAY, 30), "val": (B.train_end, 24),
         "test": (B.val_end, 3)}
# Matches per day by split. Validation is the larger: calibration (ECE) is
# judged on it, and a match's rows share one outcome, so a small slice makes
# ECE noisy.
PER_DAY = {"train": 40, "val": 100, "test": 20}
MAPS = ("Ascent", "Bind", "Haven")
PISTOLS = (0, 12)
STRENGTH = 0.6        # per-round log-odds effect of team strength


def _winners(rng, s: float) -> list[str]:
    pb = 1 / (1 + np.exp(-STRENGTH * s))
    w, b, r = [], 0, 0
    while True:
        # A long overtime is cut short by awarding rounds to whoever leads
        # (Blue on a tie): every match has a winner, as eligible matches do.
        if len(w) >= 36:
            x = "Blue" if b >= r else "Red"
        else:
            x = "Blue" if rng.random() < pb else "Red"
        w.append(x)
        b, r = b + (x == "Blue"), r + (x == "Red")
        if max(b, r) >= 13 and abs(b - r) >= 2:
            return w


def _plant_signal(m: dict, s: float) -> dict:
    """Remaining credits carry the team strength from round 1 on (pistol
    rounds excepted): a round-start column, legitimately known before the
    round. Written into the raw match, so every reader sees the same."""
    for r in m["rounds"]:
        sig = 0 if r["id"] in PISTOLS else int(round(200 * s))
        for st in r["stats"]:
            blue = st["player"]["team"] == "Blue"
            st["economy"]["remaining"] = 600 + (sig if blue else -sig)
    return m


def synth(seed: int = 0, per_day: dict | None = None) -> G.DevData:
    per_day = per_day or PER_DAY
    rng = np.random.default_rng(seed)
    idx, rounds, events = [], [], []
    raw = {sp: [] for sp in SPANS}
    for sp, (t0, n_days) in SPANS.items():
        for d in range(n_days):
            for k in range(per_day[sp]):
                s = float(rng.normal())
                m = _plant_signal(build_match(f"{sp}{d:02d}x{k:03d}",
                                              t0 + d * DAY + 600 + 60 * k,
                                              _winners(rng, s), map_name=MAPS[k % 3]), s)
                i, r, e, _ = extract.extract_match(m)
                raw[sp].append(m)
                idx.append(i)
                rounds += r
                events += e
    frames = {sp: features.from_matches(ms, G.BASELINE_FEATURES, labels=G.BASELINE_LABELS)
              for sp, ms in raw.items()}
    return G.DevData(pd.DataFrame(idx), pd.DataFrame(rounds), pd.DataFrame(events), frames)


@pytest.fixture(autouse=True)
def private_ledger(tmp_path, monkeypatch):
    """No test may ever append to the real reports/inmatch_gate_ledger.jsonl."""
    path = tmp_path / "inmatch_gate_ledger.jsonl"
    monkeypatch.setattr(G, "LEDGER", path)
    return path


@pytest.fixture(scope="module")
def data():
    return synth()


@pytest.fixture(scope="module")
def prep_a(data):
    return G.prepare("match", data)


@pytest.fixture(scope="module")
def prep_b(data):
    return G.prepare("round", data)


def _inputs(prep, sp: str) -> G.Inputs:
    """The inputs a builder would assemble for one split."""
    r = prep.rounds[prep.rounds["split"] == sp].drop(columns="split")
    e = prep.events[prep.events["split"] == sp].drop(columns="split")
    st = prep.states[sp][G.KEYS[prep.kind]]
    m = prep.matches[prep.matches["match_id"].isin(set(st["match_id"]))]
    return G.Inputs(r, e, m.reset_index(drop=True), st.reset_index(drop=True))


def _labels(prep) -> pd.DataFrame:
    """The true training labels, as the gate hands them to fit."""
    if prep.kind == "match":
        i = prep.index[prep.index["split"] == "train"]
        return pd.DataFrame({"match_id": i["match_id"].astype(str),
                             "y": (i["winner"] == "Blue").astype(np.int8)})
    tr = prep.states["train"].drop_duplicates(["match_id", "round_no"])
    return tr[["match_id", "round_no", "y"]].reset_index(drop=True)


def _sig(z):
    return 1 / (1 + np.exp(-z))


def _logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def _offset_logit(offset, X, y, iters: int = 50) -> np.ndarray:
    """Logistic regression with a fixed offset and no intercept, by Newton.
    Symmetric in the labels: complement labels and a negated offset give
    exactly -beta."""
    X = np.atleast_2d(np.asarray(X, float).T).T
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = _sig(offset + X @ beta)
        g = X.T @ (y - p)
        h = X.T @ (X * (p * (1 - p))[:, None]) + 1e-9 * np.eye(X.shape[1])
        beta = beta + np.linalg.solve(h, g)
    return beta


# --------------------------------------------------------------------------
# Match-model candidates (kind A): P(Blue wins), round-start state only


def _blue_view(x: G.Inputs) -> pd.DataFrame:
    cols = ["match_id", "round_no", "map", "attacker", "score_blue_before",
            "score_red_before", "blue_remaining", "red_remaining"]
    r = x.rounds[cols].copy()
    r["match_id"] = r["match_id"].astype(str)
    st = x.states[["match_id", "round_no"]].copy()
    st["match_id"] = st["match_id"].astype(str)
    return st.merge(r, on=["match_id", "round_no"], how="left")


class ScoreModel:
    """B1's table seen from Blue, optionally plus remaining credits."""

    def __init__(self, table, beta=None, bias=0.0, peek=0.0):
        self.table, self.beta, self.bias, self.peek = table, beta, bias, peek

    def __call__(self, x: G.Inputs) -> pd.DataFrame:
        f = _blue_view(x)
        p = self.table.predict(f["score_blue_before"].to_numpy(), f["score_red_before"].to_numpy(),
                               (f["attacker"] == "Blue").to_numpy(), f["map"].to_numpy())
        if self.beta is not None:
            p = _sig(_stack(_logit(p), f) @ self.beta)
        if self.peek:
            # Reads THIS round's result: known only after the round is played.
            r = x.rounds[["match_id", "round_no", "post_winner"]].copy()
            r["match_id"] = r["match_id"].astype(str)
            w = f[["match_id", "round_no"]].merge(r, how="left")["post_winner"]
            p = _sig(_logit(p) + self.peek * np.where(w == "Blue", 1.0,
                                                      np.where(w == "Red", -1.0, 0.0)))
        p = np.clip(p + self.bias, 1e-6, 1 - 1e-6)
        return f[["match_id", "round_no"]].assign(p=p)


def fit_score(x: G.Inputs, labels: pd.DataFrame, *, gain=False, bias=0.0, peek=0.0,
              true_outcomes=False) -> ScoreModel:
    f = _blue_view(x)
    if true_outcomes:
        # A bad learner: ignores the labels it is handed and counts the
        # final score from the rounds instead.
        r = x.rounds[x.rounds["post_played"].astype(bool)]
        won = r.groupby(r["match_id"].astype(str))["post_winner"].agg(
            lambda w: int((w == "Blue").sum() > (w == "Red").sum()))
        y = f["match_id"].map(won).to_numpy(float)
    else:
        y = f["match_id"].map(dict(zip(labels["match_id"].astype(str),
                                       labels["y"]))).to_numpy(float)
    t = bl.ScoreTable().fit(f["score_blue_before"].to_numpy(), f["score_red_before"].to_numpy(),
                            (f["attacker"] == "Blue").to_numpy(), f["map"].to_numpy(), y)
    beta = None
    if gain:
        # Stacked on OUT-OF-FOLD table logits (two folds by start-day parity):
        # in-sample table logits are sharper than out-of-sample ones, and a
        # stage fitted on them comes out overconfident.
        fold = f["match_id"].map(dict(zip(x.matches["match_id"].astype(str),
                                          x.matches["started_at"] // DAY % 2))).to_numpy()
        l_oof = np.zeros(len(y))
        for k in (0, 1):
            a, b = fold != k, fold == k
            tk = bl.ScoreTable().fit(*_score_args(f[a]), y[a])
            l_oof[b] = _logit(tk.predict(*_score_args(f[b])))
        beta = _offset_logit(np.zeros(len(y)), _stack(l_oof, f), y)
    return ScoreModel(t, beta, bias, peek)


def _score_args(f):
    return (f["score_blue_before"].to_numpy(), f["score_red_before"].to_numpy(),
            (f["attacker"] == "Blue").to_numpy(), f["map"].to_numpy())


def _stack(logit_table, f) -> np.ndarray:
    """Features odd under a team swap (so no intercept keeps the model
    antisymmetric): the table's logit, the credit difference, and that
    difference scaled by how far the match has gone."""
    econ = (f["blue_remaining"] - f["red_remaining"]).to_numpy(float) / 1000
    rp = (f["score_blue_before"] + f["score_red_before"]).to_numpy(float) / 24
    return np.column_stack([logit_table, econ, econ * rp])


def match_candidate(prep, name="cand", **kw) -> G.Candidate:
    fit = lambda x, labels: fit_score(x, labels, **kw)            # noqa: E731
    model = fit(_inputs(prep, "train"), _labels(prep))
    preds = pd.concat([model(_inputs(prep, sp)) for sp in ("val", "test")])
    train_ids = sorted(set(prep.states["train"]["match_id"]))
    return G.Candidate("match", name, preds, predict=model, fit=fit,
                       train_match_ids=train_ids, train_end=B.train_end)


def run(cand, data, prep, **kw):
    res = G.judge(cand, data, prepared=prep, check_seed=kw.pop("check_seed", 7),
                  report_draws=50, **kw)
    return res, {r.name: r for r in res.requirements}


def statuses(reqs):
    return {k: (r.status, r.detail) for k, r in reqs.items()}


# --------------------------------------------------------------------------
# Round-model candidates (kind B): P(attackers win), in-round states


def _att_view(x: G.Inputs) -> pd.DataFrame:
    cols = ["match_id", "round_no", "map", "attacker", "score_blue_before",
            "score_red_before", "blue_remaining", "red_remaining", "blue_loadout",
            "red_loadout", "blue_econ_n", "red_econ_n"]
    r = x.rounds[cols].copy()
    r["match_id"] = r["match_id"].astype(str)
    st = x.states[["match_id", "round_no", "t_ms"]].copy()
    st["match_id"] = st["match_id"].astype(str)
    f = st.merge(r, on=["match_id", "round_no"], how="left")
    att = (f["attacker"] == "Blue").to_numpy()

    def side(col, attacking):
        return np.where(att == attacking, f[f"blue_{col}"], f[f"red_{col}"]).astype(float)
    f["att_loadout"], f["def_loadout"] = side("loadout", True), side("loadout", False)
    f["att_remaining"], f["def_remaining"] = side("remaining", True), side("remaining", False)
    f["econ_n"] = f["blue_econ_n"] + f["red_econ_n"]
    f["sdiff"] = np.where(att, f["score_blue_before"] - f["score_red_before"],
                          f["score_red_before"] - f["score_blue_before"]).astype(float)
    sit = G.state_situation(x.events, x.states)
    for c in sit.columns:
        f[c] = sit[c].to_numpy()
    return f


class RoundModel:
    def __init__(self, r1, table, gamma, beta, peek=False):
        self.r1, self.table, self.gamma, self.beta, self.peek = r1, table, gamma, beta, peek

    def __call__(self, x: G.Inputs) -> pd.DataFrame:
        f = _att_view(x)
        start = f["t_ms"].to_numpy() == 0
        p = self.table.predict(f)
        p0 = _sig(_logit(self.r1.predict(f)) + self.gamma * f["sdiff"].to_numpy())
        live = (~start) & (f["alive_att"] == G.ROSTER).to_numpy() \
            & (f["alive_def"] == G.ROSTER).to_numpy()
        econ = (f["att_remaining"] - f["def_remaining"]).to_numpy() / 1000
        z = _logit(p) + self.beta[0] * econ + self.beta[1] * f["sdiff"].to_numpy()
        p = np.where(start, p0, np.where(live, _sig(z), p))
        if self.peek:
            r = x.rounds[["match_id", "round_no", "attacker", "post_winner"]].copy()
            r["match_id"] = r["match_id"].astype(str)
            w = f[["match_id", "round_no"]].merge(r, how="left")
            known = w["post_winner"].notna().to_numpy()
            won = (w["post_winner"] == w["attacker"]).to_numpy()
            p = np.where(known, np.where(won, 0.8, 0.2), p)
        return f[["match_id", "round_no", "t_ms"]].assign(p=p)


def fit_round(x: G.Inputs, labels: pd.DataFrame, *, peek=False) -> RoundModel:
    f = _att_view(x)
    lab = labels.assign(match_id=labels["match_id"].astype(str))
    y = f[["match_id", "round_no"]].merge(lab, how="left")["y"].to_numpy(float)
    start = f["t_ms"].to_numpy() == 0
    table = G.SituationTable().fit(f, y)
    r1 = bl.EconLogit().fit(f[start].assign(y=y[start].astype(int)))
    gamma = _offset_logit(_logit(r1.predict(f[start])), f["sdiff"].to_numpy()[start],
                          y[start])[0]
    live = (~start) & (f["alive_att"] == G.ROSTER).to_numpy() \
        & (f["alive_def"] == G.ROSTER).to_numpy()
    econ = (f["att_remaining"] - f["def_remaining"]).to_numpy() / 1000
    beta = _offset_logit(_logit(table.predict(f[live])),
                         np.column_stack([econ[live], f["sdiff"].to_numpy()[live]]), y[live])
    return RoundModel(r1, table, gamma, beta, peek)


def round_candidate(prep, name="round cand", **kw) -> G.Candidate:
    fit = lambda x, labels: fit_round(x, labels, **kw)            # noqa: E731
    model = fit(_inputs(prep, "train"), _labels(prep))
    preds = pd.concat([model(_inputs(prep, sp)) for sp in ("val", "test")])
    return G.Candidate("round", name, preds, predict=model, fit=fit,
                       train_match_ids=sorted(set(prep.states["train"]["match_id"])),
                       train_end=B.train_end)


# --------------------------------------------------------------------------
# Kind A


def test_the_synthetic_matches_are_eligible_development_data(data):
    assert data.index["eligible"].all()
    assert (data.index["started_at"] < G.DEVELOPMENT_END).all()


def test_a_candidate_with_a_true_gain_passes(data, prep_a):
    res, out = run(match_candidate(prep_a, gain=True), data, prep_a)
    assert res.verdict == "PASS", statuses(out)
    assert out["primary"].numbers["gain"] > 2 * out["primary"].numbers["se"]
    assert out["refit"].numbers["max_error"] <= G.TOLERANCE
    assert out["consistency"].numbers["matches"] == prep_a.states["val"]["match_id"].nunique()
    # An honest learner on shuffled outcomes keeps little of its real gain.
    assert out["shuffled"].numbers["max_share"] < G.SHUFFLE_GAIN_SHARE


def test_a_candidate_identical_to_the_baseline_fails_for_want_of_gain(data, prep_a):
    cand = match_candidate(prep_a)
    p = G._align(prep_a.states["val"], G.read_predictions(cand.predictions, "match")[0],
                 G.KEYS["match"])
    blue = prep_a.states["val"]["blue_view"].to_numpy()
    assert np.max(np.abs(np.where(blue, p, 1 - p) - prep_a.base["val"])) < 1e-9, \
        "precondition: this candidate is B1"
    res, out = run(cand, data, prep_a)
    assert res.verdict == "FAIL"
    assert out["primary"].status == "FAIL" and out["primary"].numbers["gain"] == 0
    assert all(out[k].ok for k in ("predictions", "slice", "declared", "consistency",
                                   "no_future", "antisymmetry", "refit", "shuffled",
                                   "opening", "calibration")), statuses(out)


def test_a_candidate_that_peeks_at_the_current_round_fails_the_no_future_check(data, prep_a):
    res, out = run(match_candidate(prep_a, gain=True, peek=1.0), data, prep_a)
    assert res.verdict == "FAIL"
    assert out["no_future"].status == "FAIL", out["no_future"].detail
    assert out["no_future"].numbers["max_error"] > 0.01


def test_a_non_antisymmetric_candidate_fails(data, prep_a):
    res, out = run(match_candidate(prep_a, gain=True, bias=0.03), data, prep_a)
    assert out["antisymmetry"].status == "FAIL", out["antisymmetry"].detail
    assert abs(out["antisymmetry"].numbers["max_error"] - 0.06) < 0.01
    assert res.verdict == "FAIL"


def test_a_learner_that_ignores_the_labels_it_is_handed_fails_the_shuffled_check(
        data, prep_a):
    res, out = run(match_candidate(prep_a, gain=True, true_outcomes=True), data, prep_a)
    assert out["shuffled"].status == "FAIL", out["shuffled"].detail
    assert out["shuffled"].numbers["max_share"] > 0.95
    assert out["no_future"].ok, "its predictions use no future: only the refit betrays it"


def fit_sign_aligned(x, labels):
    """(E3) Targets from the final score counted in the inputs; the labels it
    is handed only choose the sign."""
    f = _blue_view(x)
    r = x.rounds[x.rounds["post_played"].astype(bool)]
    won = r.groupby(r["match_id"].astype(str))["post_winner"].agg(
        lambda w: int((w == "Blue").sum() > (w == "Red").sum()))
    lab = dict(zip(labels["match_id"].astype(str), labels["y"]))
    m = sorted(set(won.index) & set(lab))
    if np.corrcoef([won[k] for k in m], [lab[k] for k in m])[0, 1] < 0:
        won = 1 - won
    y = f["match_id"].map(won).to_numpy(float)
    return ScoreModel(bl.ScoreTable().fit(*_score_args(f), y))


def test_e3_a_learner_using_the_labels_only_for_a_sign_fails_the_shuffled_check(
        data, prep_a):
    cand = match_candidate(prep_a, "sign-aligned")
    cand.fit = fit_sign_aligned
    model = fit_sign_aligned(_inputs(prep_a, "train"), _labels(prep_a))
    cand.predict = model
    cand.predictions = pd.concat([model(_inputs(prep_a, sp)) for sp in ("val", "test")])
    out = run(cand, data, prep_a)[1]
    assert out["shuffled"].status == "FAIL", out["shuffled"].detail
    halves = [x["gain"] for x in out["shuffled"].numbers["draws"]]
    # One half of every pair keeps the full gain, whichever sign it picked.
    assert max(halves[0:2]) > 0.95 * out["shuffled"].numbers["true_gain"]
    assert max(halves[2:4]) > 0.95 * out["shuffled"].numbers["true_gain"]
    assert out["refit"].ok and out["consistency"].ok, "it is consistent; only rule 5 sees it"


def test_an_honest_monotone_learner_is_not_failed_by_the_shuffled_check(data, prep_a):
    """Isotonic in the score difference: not label-symmetric, so its two
    halves do not mirror; it must still pass rule 5."""
    fit = G.reference_learners("match")["isotonic in score difference (monotone, not "
                                        "label-symmetric)"]
    model = fit(_inputs(prep_a, "train"), _labels(prep_a))
    cand = G.Candidate("match", "isotonic", pd.concat([model(_inputs(prep_a, sp))
                                                       for sp in ("val", "test")]),
                       predict=model, fit=fit,
                       train_match_ids=sorted(set(prep_a.states["train"]["match_id"])),
                       train_end=B.train_end)
    out = run(cand, data, prep_a)[1]
    assert out["shuffled"].status == "PASS", out["shuffled"].detail
    aucs = [x["auc"] for x in out["shuffled"].numbers["draws"]]
    assert abs(aucs[0] + aucs[1] - 1) > 0.01, "precondition: the halves do not mirror"


def test_a_candidate_without_a_fit_callable_fails(data, prep_a):
    cand = match_candidate(prep_a, gain=True)
    cand.fit = None
    out = run(cand, data, prep_a)[1]
    assert out["shuffled"].status == "FAIL" and out["refit"].status == "FAIL"


def test_a_candidate_that_cannot_be_rerun_on_truncated_input_fails(data, prep_a):
    cand = match_candidate(prep_a, gain=True)
    full = cand.predict

    def needs_the_whole_match(x):
        if x.rounds.groupby("match_id")["post_winner"].apply(lambda w: w.isna().any()).any():
            raise RuntimeError("expects finished matches")
        return full(x)
    cand.predict = needs_the_whole_match
    out = run(cand, data, prep_a)[1]
    assert out["no_future"].status == "FAIL"
    assert "cannot be re-run on truncated input" in out["no_future"].detail


def test_metrics_supplied_by_the_candidate_are_ignored(data, prep_a):
    honest = match_candidate(prep_a)                       # ties B1: must FAIL
    boast = match_candidate(prep_a)
    p = boast.predictions.copy()
    p["y"] = 1                       # labels of its own choosing
    p["log_loss"] = 0.0001           # metrics of its own computing
    p["gain"] = 0.5
    boast.predictions = p
    boast.notes = {"val_log_loss": 0.01, "gain_over_b1": 0.3, "verdict": "PASS"}
    a, ra = run(honest, data, prep_a)
    b, rb = run(boast, data, prep_a)
    assert b.verdict == a.verdict == "FAIL"
    assert set(b.ignored) == {"y", "log_loss", "gain"}
    for k in ra:
        assert ra[k].status == rb[k].status, k
    assert rb["primary"].numbers["gain"] == ra["primary"].numbers["gain"] == 0


def test_predictions_must_cover_every_validation_state(data, prep_a):
    cand = match_candidate(prep_a, gain=True)
    val_rows = cand.predictions["match_id"].isin(set(prep_a.states["val"]["match_id"]))
    cand.predictions = cand.predictions[~val_rows | (cand.predictions["round_no"] != 3)]
    res, out = run(cand, data, prep_a)
    assert out["predictions"].status == "FAIL" and "have no prediction" in \
        out["predictions"].detail
    assert res.verdict == "FAIL"
    assert all(r.status == "NOT RUN" for r in res.requirements[1:])


def test_training_rows_must_all_precede_train_end(data, prep_a):
    cand = match_candidate(prep_a, gain=True)
    cand.train_match_ids = list(cand.train_match_ids) + [prep_a.states["val"]["match_id"].iloc[0]]
    out = run(cand, data, prep_a)[1]
    assert out["slice"].status == "FAIL" and "at or after TRAIN_END" in out["slice"].detail
    cand.train_match_ids = ["never-seen"]
    assert "not development matches" in run(cand, data, prep_a)[1]["slice"].detail
    cand = match_candidate(prep_a, gain=True)
    cand.train_end = B.train_end + 1
    assert run(cand, data, prep_a)[1]["slice"].status == "FAIL"


def test_declared_training_ids_that_are_not_what_the_model_saw_fail_the_refit(data, prep_a):
    """The declaration is not trusted: the gate refits on exactly the
    declared matches, and a model trained on others does not reproduce."""
    cand = match_candidate(prep_a, gain=True)
    cand.train_match_ids = list(cand.train_match_ids)[::2]      # half of what it used
    out = run(cand, data, prep_a)[1]
    assert out["slice"].status == "PASS"
    assert out["refit"].status == "FAIL", out["refit"].detail
    assert "wrong training ids" in out["refit"].detail


def test_a_stochastic_learner_must_fix_its_seed(data, prep_a):
    cand = match_candidate(prep_a, gain=True)
    cand.stochastic = True
    assert run(cand, data, prep_a)[1]["refit"].status == "FAIL"
    cand.seed = 11
    assert run(cand, data, prep_a)[1]["refit"].status == "PASS"


def test_a_component_fitted_on_validation_must_be_declared_out_of_fold(data, prep_a):
    cand = match_candidate(prep_a, gain=True)
    cand.validation_fitted = [{"name": "isotonic calibrator", "scheme": "in-sample"}]
    assert run(cand, data, prep_a)[1]["declared"].status == "FAIL"
    cand.validation_fitted = [{"name": "isotonic calibrator", "scheme": "time-forward"}]
    assert run(cand, data, prep_a)[1]["declared"].status == "PASS"


class Calibrated:
    def __init__(self, inner, a):
        self.inner, self.a = inner, a

    def __call__(self, x):
        out = self.inner(x)
        return out.assign(p=_sig(self.a * _logit(out["p"].to_numpy())))


def test_an_undeclared_calibrator_fitted_on_validation_fails_the_refit(data, prep_a):
    """The file and predict carry a calibrator fitted on validation outcomes;
    fit (all the gate can refit) does not, and nothing is declared."""
    cand = match_candidate(prep_a, gain=True)
    v = _inputs(prep_a, "val")
    pb = cand.predict(v)
    won = dict(zip(prep_a.index["match_id"].astype(str), prep_a.index["winner"] == "Blue"))
    yb = pb["match_id"].map(won).to_numpy(float)
    a = _offset_logit(np.zeros(len(yb)), _logit(pb["p"].to_numpy()), yb)[0]
    assert abs(a - 1) > 1e-3, "precondition: the calibrator changes the predictions"
    cand.predict = Calibrated(cand.predict, a)
    cand.predictions = pd.concat([cand.predict(_inputs(prep_a, sp)) for sp in ("val", "test")])
    out = run(cand, data, prep_a)[1]
    assert out["consistency"].ok
    assert out["refit"].status == "FAIL", out["refit"].detail


def keyed_side_table(prep, inner):
    """(E2) A per-match side table of the true winner keyed by match id,
    oriented by roster slots so that swapping team names keeps it
    antisymmetric."""
    blue_won = dict(zip(prep.index["match_id"].astype(str),
                        (prep.index["winner"] == "Blue").astype(int)))

    def predict(x):
        out = inner(x)
        ev = x.events
        swapped = {}
        if len(ev):
            k = ev[(ev["kind"].astype(str) == "kill") & ev["victim_slot"].notna()]
            for mid, g in k.groupby(k["match_id"].astype(str)):
                low = g["victim_slot"].to_numpy(float) < 5
                swapped[mid] = bool(((g["victim_team"].astype(str) == "Red").to_numpy()
                                     & low).any())
        p = out["p"].to_numpy().copy()
        for i, (m, r) in enumerate(zip(out["match_id"].astype(str), out["round_no"])):
            if r >= 1 and m in blue_won:
                pb = 0.999 if blue_won[m] else 0.001
                p[i] = 1 - pb if swapped.get(m, False) else pb
        out["p"] = p
        return out
    return predict


def test_e2_a_match_model_with_a_side_table_keyed_by_match_id_fails(data, prep_a):
    cand = match_candidate(prep_a, "keyed side table")
    cand.predict = keyed_side_table(prep_a, cand.predict)
    cand.predictions = pd.concat([cand.predict(_inputs(prep_a, sp)) for sp in ("val", "test")])
    res, out = run(cand, data, prep_a)
    assert res.verdict == "FAIL"
    assert out["consistency"].status == "FAIL", out["consistency"].detail
    assert out["refit"].status == "FAIL"


class PriorModel:
    """A wrapper that puts the declared prior at 0-0 and keeps the inner
    model's antisymmetry everywhere else."""

    def __init__(self, inner, prior_from_inputs=True, table=None):
        self.inner, self.from_inputs, self.table = inner, prior_from_inputs, table

    def __call__(self, x):
        out = self.inner(x)
        if self.from_inputs:
            prior = dict(zip(x.matches["match_id"].astype(str), x.matches["prior_blue"]))
        else:
            prior = self.table
        first = out["round_no"].to_numpy() == 0
        pr = out["match_id"].astype(str).map(prior).to_numpy(float)
        out["p"] = np.where(first, pr, out["p"].to_numpy())
        return out


def _prior_table(prep, rng, informative=0.0, in_sample=False):
    idx = prep.index
    blue_won = (idx["winner"] == "Blue").to_numpy(float)
    p = np.clip(0.5 + informative * (blue_won - 0.5) + rng.normal(0, 0.02, len(idx)),
                0.05, 0.95)
    ft = idx["started_at"].to_numpy() + (DAY if in_sample else -DAY)
    return pd.DataFrame({"match_id": idx["match_id"].astype(str), "p": p,
                         "fitted_through": ft})


def _with_prior(prep, table, **kw):
    cand = match_candidate(prep, gain=True)
    have = dict(zip(table["match_id"], table["p"]))
    cand.predict = PriorModel(cand.predict, **kw, table=have)
    cand.fit = lambda x, labels: PriorModel(fit_score(x, labels, gain=True), **kw,  # noqa: E731
                                            table=have)
    preds = cand.predictions.copy()
    first = preds["round_no"] == 0
    preds.loc[first, "p"] = preds.loc[first, "match_id"].map(have)
    cand.predictions = preds
    cand.prior = {"table": table, "scheme": "time-forward"}
    return cand


def test_a_declared_time_forward_prior_is_verified_at_zero_zero(data, prep_a):
    rng = np.random.default_rng(3)
    out = run(_with_prior(prep_a, _prior_table(prep_a, rng)), data, prep_a)[1]
    for k in ("declared", "antisymmetry", "no_future", "consistency", "refit"):
        assert out[k].status == "PASS", (k, out[k].detail)


def test_a_prior_fitted_in_sample_fails(data, prep_a):
    rng = np.random.default_rng(3)
    out = run(_with_prior(prep_a, _prior_table(prep_a, rng, in_sample=True)),
              data, prep_a)[1]
    assert out["declared"].status == "FAIL" and "in-sample" in out["declared"].detail


def test_an_undeclared_prior_keyed_by_match_id_fails_and_says_so(data, prep_a):
    rng = np.random.default_rng(3)
    cand = _with_prior(prep_a, _prior_table(prep_a, rng), prior_from_inputs=False)
    cand.prior = None
    out = run(cand, data, prep_a)[1]
    d = out["declared"]
    assert d.status == "FAIL" and "keyed by match id" in d.detail, d.detail
    assert "calendar" not in d.detail
    assert out["consistency"].status == "FAIL"


class CalendarOpening:
    """An honest-looking model whose opening reads the calendar: a drift
    with the match's start time."""

    def __init__(self, inner):
        self.inner = inner

    def __call__(self, x):
        out = self.inner(x)
        t = out["match_id"].astype(str).map(dict(zip(x.matches["match_id"].astype(str),
                                                     x.matches["started_at"])))
        first = out["round_no"].to_numpy() == 0
        drift = 0.5 + 1e-8 * (t.to_numpy(float) - B.train_end)
        out["p"] = np.where(first, drift, out["p"].to_numpy())
        return out


def test_an_opening_that_reads_the_calendar_is_told_so_not_told_to_declare_an_id_prior(
        data, prep_a):
    cand = match_candidate(prep_a, gain=True)
    cand.predict = CalendarOpening(cand.predict)
    cand.predictions = pd.concat([cand.predict(_inputs(prep_a, sp)) for sp in ("val", "test")])
    d = run(cand, data, prep_a)[1]["declared"]
    assert d.status == "FAIL" and "depends on the calendar" in d.detail, d.detail
    assert "keyed by match id" not in d.detail


def test_an_informative_opening_prediction_fails_the_pre_match_ceiling(data, prep_a):
    rng = np.random.default_rng(3)
    out = run(_with_prior(prep_a, _prior_table(prep_a, rng, informative=0.6)),
              data, prep_a)[1]
    assert out["declared"].status == "PASS", out["declared"].detail
    assert out["opening"].status == "FAIL", out["opening"].detail
    assert out["opening"].numbers["auc_opening"] > G.OPENING_AUC_MAX


def test_a_miscalibrated_candidate_fails_calibration(data, prep_a):
    """Overconfident: the true-gain model with its logit tripled, in predict,
    the file and fit alike. Still antisymmetric; only calibration objects."""
    cand = match_candidate(prep_a, "overconfident", gain=True)
    cand.predict = Calibrated(cand.predict, 3.0)
    cand.fit = lambda x, labels: Calibrated(fit_score(x, labels, gain=True), 3.0)  # noqa: E731
    cand.predictions = pd.concat([cand.predict(_inputs(prep_a, sp)) for sp in ("val", "test")])
    out = run(cand, data, prep_a)[1]
    c = out["calibration"]
    assert c.status == "FAIL", c.detail
    assert c.numbers["ece"] - c.numbers["ece_baseline"] - G.ECE_MARGIN > \
        G.ECE_SE_MULTIPLE * c.numbers["ece_diff_se"]
    assert out["antisymmetry"].status == "PASS" and out["refit"].status == "PASS"


def test_calibration_fails_only_beyond_two_standard_errors_of_the_margin():
    rng = np.random.default_rng(0)
    mids = np.repeat(np.arange(300).astype(str), 20)
    b = rng.uniform(0.1, 0.9, len(mids))
    y = (rng.random(len(mids)) < b).astype(float)
    # A candidate a touch off (ECE excess within noise) passes...
    near = G.calibration(y, np.clip(b + 0.004, 0, 1), b, mids)
    assert near.status == "PASS", near.detail
    # ...one far off fails.
    far = G.calibration(y, np.clip(b + 0.15, 0, 1), b, mids)
    assert far.status == "FAIL", far.detail


def test_a_suspiciously_high_auc_is_flagged_without_failing():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000).astype(float)
    c = np.clip(0.1 + 0.8 * y + rng.normal(0, 0.1, len(y)), 0.01, 0.99)
    r = G.sanity("match", y, c)
    assert r.numbers["auc_pooled"] > G.FLAG_AUC["match"]
    assert r.status == "FLAG" and r.ok and "FLAGGED" in r.detail
    res = G.Result("match", "x", [G.Requirement("primary", "1", "PASS", ""), r], {}, [], 0)
    assert res.verdict == "PASS"
    calm = G.sanity("match", y, np.clip(0.5 + 0.1 * (y - 0.5) + rng.normal(0, 0.2, len(y)),
                                        0.01, 0.99))
    assert calm.numbers["auc_pooled"] < G.FLAG_AUC["match"] and calm.status == "PASS"


# --------------------------------------------------------------------------
# Kind B


def _grid_case():
    """Four hand-made rounds, each ended a different way."""
    rows, ev = [], []
    for r in range(4):
        rows.append({"match_id": "g", "round_no": r, "started_at": B.train_end + 100,
                     "attacker": "Red", "post_played": True, "post_winner": "Blue",
                     "score_blue_before": r, "score_red_before": 0})

    def e(r, t, kind, victim_team=None, slot=None):
        ev.append({"match_id": "g", "round_no": r, "t_ms": t, "kind": kind,
                   "victim_team": victim_team, "victim_slot": slot, "attacker": "Red"})
    e(0, 20_000, "plant")
    e(0, 50_000, "defuse")                  # round 0: defused at 50 s
    e(1, 20_000, "plant")                   # round 1: planted at 20 s, never defused
    # round 2: nothing happens (time runs out at 100 s)
    for i, t in enumerate((10_000, 15_000, 20_000, 25_000, 35_000)):
        e(3, t, "kill", "Red", 5 + i)       # round 3: all five attackers die by 35 s
    return pd.DataFrame(rows), pd.DataFrame(ev)


def test_the_round_grid_ends_each_round_by_the_documented_rules():
    rounds, events = _grid_case()
    g = G.round_state_grid(rounds, events)
    last = g.groupby("round_no")["t_ms"].max().to_dict()
    assert last == {0: 40_000,              # defuse at 50 s: over from 50 s
                    1: 60_000,              # plant at 20 s + 45 s: over from 65 s
                    2: 100_000,             # no plant: over once t > 100 s
                    3: 30_000}              # last attacker dies at 35 s
    r3 = g[g["round_no"] == 3].set_index("t_ms")["alive_att"].to_dict()
    assert r3 == {0: 5, 10_000: 4, 20_000: 2, 30_000: 1}
    assert g.loc[(g["round_no"] == 1) & (g["t_ms"] >= 20_000), "planted"].all()


def test_the_round_grid_on_synthetic_data(prep_b):
    g = prep_b.states["val"]
    assert (g["t_ms"] % G.STATE_STEP_MS == 0).all()
    assert ((g["alive_att"] > 0) & (g["alive_def"] > 0)).all()
    r = prep_b.rounds[prep_b.rounds["split"] == "val"]
    played = int((r["post_played"].astype(bool) & r["post_winner"].notna()).sum())
    assert (g["t_ms"] == 0).sum() == played


def test_the_state_situation_is_the_same_on_truncated_events(prep_b):
    x = _inputs(prep_b, "val")
    full = G.state_situation(x.events, x.states)
    t = x.states["t_ms"].to_numpy()
    for cut in (0, 10_000, 40_000):
        keep = (x.events["t_ms"] <= cut).to_numpy()
        early = (t <= cut)
        part = G.state_situation(x.events[keep], x.states[early])
        assert part.reset_index(drop=True).equals(full[early].reset_index(drop=True))


def test_a_round_candidate_with_a_true_gain_passes(data, prep_b):
    res, out = run(round_candidate(prep_b), data, prep_b)
    assert res.verdict == "PASS", statuses(out)
    buckets = out["primary"].numbers["buckets"]
    assert buckets["0"]["gain"] > 0 and buckets["0-30s"]["gain"] > 0


def test_a_round_candidate_identical_to_the_baseline_fails(data, prep_b):
    st = prep_b.states
    preds = pd.concat([st[sp][["match_id", "round_no", "t_ms"]].assign(p=prep_b.base[sp])
                       for sp in ("val", "test")])
    cand = round_candidate(prep_b)
    cand.predictions = preds
    res, out = run(cand, data, prep_b)
    assert out["primary"].status == "FAIL" and out["primary"].numbers["gain"] == 0
    assert out["consistency"].status == "FAIL", "the file is not what predict gives"
    assert res.verdict == "FAIL"


def test_a_round_candidate_that_peeks_at_the_round_result_fails(data, prep_b):
    res, out = run(round_candidate(prep_b, peek=True), data, prep_b)
    assert out["no_future"].status == "FAIL", out["no_future"].detail
    assert res.verdict == "FAIL"


def test_a_round_candidate_that_peeks_at_later_events_fails():
    """Truncation inside the round: reading an event after t is caught."""
    d = synth(seed=1, per_day={"train": 6, "val": 6, "test": 2})
    prep = G.prepare("round", d)
    cand = round_candidate(prep)
    inner = cand.predict

    def sees_the_whole_round(x):
        out = inner(x)
        n = x.events.groupby(["match_id", "round_no"]).size().rename("n").reset_index()
        n["match_id"] = n["match_id"].astype(str)
        k = out[["match_id", "round_no"]].merge(n, how="left")["n"].fillna(0).to_numpy()
        out["p"] = np.clip(out["p"].to_numpy() + 1e-3 * k, 0, 1)
        return out
    cand.predict = sees_the_whole_round
    out = run(cand, d, prep)[1]
    assert out["no_future"].status == "FAIL", out["no_future"].detail


def test_e1_a_round_model_with_a_keyed_lookup_of_the_round_winner_fails(data, prep_b):
    """(E1) The honest model plus a table of true round winners keyed by
    (match_id, round_no), standing in for any per-key memory."""
    truth = {}
    for sp in ("val", "test"):
        s = prep_b.states[sp].drop_duplicates(["match_id", "round_no"])
        truth.update(dict(zip(zip(s["match_id"].astype(str), s["round_no"].astype(int)),
                              s["y"])))
    cand = round_candidate(prep_b, "keyed round winner")
    inner = cand.predict

    def leaky(x):
        out = inner(x)
        keys = list(zip(out["match_id"].astype(str), out["round_no"].astype(int)))
        y = np.array([truth.get(k, np.nan) for k in keys], float)
        use = (out["round_no"].to_numpy() >= 1) & np.isfinite(y)
        out["p"] = np.where(use, np.where(y == 1, 0.999, 0.001), out["p"].to_numpy())
        return out
    cand.predict = leaky
    cand.predictions = pd.concat([leaky(_inputs(prep_b, sp)) for sp in ("val", "test")])
    res, out = run(cand, data, prep_b)
    assert res.verdict == "FAIL"
    assert out["consistency"].status == "FAIL", out["consistency"].detail
    assert out["refit"].status == "FAIL"


def test_a_round_model_whose_opening_is_keyed_by_match_id_fails_the_opening_check(
        data, prep_b):
    rng = np.random.default_rng(5)
    table = dict(zip(prep_b.index["match_id"].astype(str),
                     rng.uniform(0.4, 0.6, len(prep_b.index))))
    cand = round_candidate(prep_b, "keyed opening")
    inner = cand.predict

    def opening(x):
        out = inner(x)
        first = (out["round_no"].to_numpy() == 0) & (out["t_ms"].to_numpy() == 0)
        pr = out["match_id"].astype(str).map(table).fillna(0.5).to_numpy(float)
        out["p"] = np.where(first, pr, out["p"].to_numpy())
        return out
    cand.predict = opening
    cand.predictions = pd.concat([opening(_inputs(prep_b, sp)) for sp in ("val", "test")])
    out = run(cand, data, prep_b)[1]
    assert out["declared"].status == "FAIL" and "keyed by match id" in out["declared"].detail


def test_a_round_model_cannot_declare_a_prior(data, prep_b):
    cand = round_candidate(prep_b)
    cand.prior = {"table": pd.DataFrame({"match_id": ["x"], "p": [0.5],
                                         "fitted_through": [0]}), "scheme": "time-forward"}
    d = run(cand, data, prep_b)[1]["declared"]
    assert d.status == "FAIL" and "match models only" in d.detail


# --------------------------------------------------------------------------
# The decision itself, and the simulated rates


def test_the_bucket_floor_fails_a_gain_bought_with_a_loss_late_in_the_round(data, prep_b):
    cand = round_candidate(prep_b)
    p = cand.predictions.copy()
    late = (p["t_ms"] > 90_000).to_numpy()
    p.loc[late, "p"] = 0.5                     # throws away the late states
    inner = cand.predict

    def worse_late(x):
        out = inner(x)
        out.loc[(out["t_ms"] > 90_000).to_numpy(), "p"] = 0.5
        return out
    cand.predictions, cand.predict = p, worse_late
    out = run(cand, data, prep_b)[1]
    assert out["primary"].status == "FAIL"
    assert "NEGATIVE" in out["primary"].detail and "90s+" in out["primary"].detail


def test_the_primary_test_needs_enough_days():
    t = B.train_end + np.repeat(np.arange(10), 100) * DAY
    ok, info = G.primary_decision(np.full(1000, 0.05) + np.random.default_rng(0)
                                  .normal(0, 0.01, 1000), t)
    assert not ok and info["n_days"] == 10


def test_the_simulated_rates_are_the_constants_the_gate_prints():
    """Zero true gain at the real validation shape: the primary test's
    false-PASS counts and the bucket floor's wrong-FAIL counts are exactly
    the constants every run prints and the doc quotes."""
    assert sum(G.VAL_MATCHES_PER_DAY) == 36_840 and len(G.VAL_MATCHES_PER_DAY) == 24
    got = {k: G.simulate_zero_gain(rho) for k, rho in G.FALSE_PASS_RHO.items()}
    print(got)
    assert {k: v[0] for k, v in got.items()} == G.FALSE_PASS_COUNTS
    assert {k: v[1] for k, v in got.items()} == G.BUCKET_WRONG_FAIL_COUNTS
    assert got["independent days"][0] / G.FALSE_PASS_SIMS <= 0.05


def test_the_doc_quotes_the_simulated_rates():
    doc = (ROOT / "docs" / "INMATCH.md").read_text(encoding="utf-8")
    section = doc[doc.index("## How in-match models are judged"):]
    for counts, text in ((G.FALSE_PASS_COUNTS, G.false_pass_text()),
                         (G.BUCKET_WRONG_FAIL_COUNTS, G.bucket_wrong_fail_text())):
        for label, pct in text.items():
            assert pct in section, f"INMATCH.md does not quote {label} {pct}"
            assert f"{counts[label]} of {G.FALSE_PASS_SIMS:,}" in section


# --------------------------------------------------------------------------
# The command line, the ledger, and who may touch real data


REAL_LEDGER = G.LEDGER          # read at import, before any fixture patches it


def _cli():
    spec = importlib.util.spec_from_file_location("inmatch_gate_cli",
                                                  ROOT / "tools" / "inmatch_gate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["inmatch_gate_cli"] = mod
    spec.loader.exec_module(mod)
    return mod


def _ledger(path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def _verdicts(path) -> list[dict]:
    return [e for e in _ledger(path) if e.get("event") == "verdict"]


@pytest.fixture
def cand_dir(tmp_path, monkeypatch):
    d = tmp_path / "candidates"
    d.mkdir()
    monkeypatch.setattr(G, "CANDIDATE_DIRS", (d,))
    monkeypatch.setattr(G, "ARTIFACT_ROOTS", (G.ROOT, tmp_path))
    return d


@pytest.fixture
def printed(monkeypatch, private_ledger):
    """Every print of the CLI, with how many ledger lines existed when it
    happened."""
    cli = _cli()
    seen = []

    def fake_print(*a, **k):
        seen.append((len(_ledger(private_ledger)), " ".join(str(x) for x in a)))
    monkeypatch.setattr(cli, "print", fake_print, raising=False)
    return cli, seen


def test_every_exit_path_writes_its_ledger_lines_before_printing(
        data, prep_a, private_ledger, monkeypatch, printed):
    cli, seen = printed
    good = match_candidate(prep_a, "good", gain=True)
    tie = match_candidate(prep_a, "tie")
    monkeypatch.setattr(G, "load_development", lambda token, kind, columns=None: data)
    which = {"good.py": good, "tie.py": tie}
    monkeypatch.setattr(G, "load_candidate", lambda p: (which[str(p)], b"source"))

    def boom(token, kind, columns=None):
        raise MemoryError("out of memory")

    def interrupted(token, kind, columns=None):
        raise KeyboardInterrupt

    calls = [
        (["--kind", "match", "--candidate", "good.py"], 0, None),
        (["--kind", "match", "--candidate", "tie.py"], 1, None),
        (["--kind", "round", "--candidate", "good.py"], 2, None),        # wrong kind
        (["--kind", "match", "--candidate", "good.py"], 2, boom),
        (["--kind", "match", "--candidate", "good.py"], KeyboardInterrupt, interrupted),
        (["--kind", "match", "--candidate", "good.py", "--ledger", "x.jsonl"], 2, None),
        (["--candidate", "good.py"], 2, None),                           # no --kind
        (["--kind", "match", "--candidate", "good.py", "--help"], 2, None),
    ]
    for argv, want, loader in calls:
        if loader is not None:
            monkeypatch.setattr(G, "load_development", loader)
        n_before = len(seen)
        if want is KeyboardInterrupt:
            with pytest.raises(KeyboardInterrupt):
                cli.main(argv)
        else:
            assert cli.main(argv) == want, argv
        lines_now = len(_ledger(private_ledger))
        assert len(seen) > n_before, f"{argv} printed nothing"
        assert all(n == lines_now for n, _ in seen[n_before:]), \
            f"{argv}: a ledger line was written after printing"
        monkeypatch.setattr(G, "load_development", lambda token, kind, columns=None: data)
    lines = _ledger(private_ledger)
    started = [e for e in lines if e["event"] == "started"]
    verdicts = [e for e in lines if e["event"] == "verdict"]
    assert len(started) == len(verdicts) == len(calls)
    assert [v["run_id"] for v in verdicts] == [s["run_id"] for s in started]
    assert [v["verdict"] for v in verdicts] == ["PASS", "FAIL"] + ["ERROR"] * 6
    assert [s["kind"] for s in started] == ["match", "match", "round", "match", "match",
                                           "match", None, "match"]
    for s in started:
        assert {"timestamp", "commit", "dirty", "argv", "attempt", "gate_sha256",
                "cli_sha256", "candidate_file_sha256"} <= set(s)
    assert verdicts[0]["requirements"]["primary"]["status"] == "PASS"
    assert verdicts[0]["candidate_sha256"] != verdicts[1]["candidate_sha256"]
    assert "MemoryError" in verdicts[3]["error"]
    text = "\n".join(t for _, t in seen)
    assert "attempt 2 for match models" in text
    for pct in G.false_pass_text().values():
        assert pct in text


def test_a_run_killed_outright_leaves_a_started_line_that_counts_as_a_fail(
        private_ledger, cand_dir, printed):
    """os._exit skips every handler: only the line written before the
    candidate was imported survives. The next run counts it and says so."""
    quitter = cand_dir / "vanishing.py"
    quitter.write_text("import os\nos._exit(0)\n", encoding="utf-8")
    script = (
        "import importlib.util, sys\n"
        "from pathlib import Path\n"
        f"spec = importlib.util.spec_from_file_location('cli', r'{ROOT / 'tools' / 'inmatch_gate.py'}')\n"
        "cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)\n"
        f"cli.gate.LEDGER = Path(r'{private_ledger}')\n"
        f"cli.gate.CANDIDATE_DIRS = (Path(r'{cand_dir}'),)\n"
        f"cli.main(['--kind', 'match', '--candidate', r'{quitter}'])\n"
        "print('unreachable')\n")
    r = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0 and "unreachable" not in r.stdout, r.stderr
    (line,) = _ledger(private_ledger)
    assert line["event"] == "started" and line["kind"] == "match"
    assert line["candidate_file_sha256"] == hashlib.sha256(quitter.read_bytes()).hexdigest()
    cli, seen = printed
    assert cli.main(["--kind", "match"]) == 2               # any next run
    text = "\n".join(t for _, t in seen)
    assert "attempt 2 for match models" in text
    assert "1 earlier match run(s) never finished and count as FAIL attempts" in text


def test_a_candidate_file_that_raises_or_exits_on_import_is_recorded(
        private_ledger, cand_dir, printed):
    cli, _ = printed
    bad = cand_dir / "broken_candidate.py"
    bad.write_text("raise RuntimeError('half-written candidate')\n", encoding="utf-8")
    assert cli.main(["--kind", "round", "--candidate", str(bad)]) == 2
    quitter = cand_dir / "quitting_candidate.py"
    quitter.write_text("import sys\nsys.exit(0)\n", encoding="utf-8")
    assert cli.main(["--kind", "match", "--candidate", str(quitter)]) == 2
    v = _verdicts(private_ledger)
    assert [x["verdict"] for x in v] == ["ERROR", "ERROR"]
    assert v[0]["kind"] == "round" and "half-written candidate" in v[0]["error"]
    assert "SystemExit" in v[1]["error"]


def test_a_candidate_that_exits_inside_predict_fails_without_exiting(
        data, prep_a, private_ledger, monkeypatch, printed):
    cli, _ = printed
    cand = match_candidate(prep_a, "exits in predict")

    def leave(x):
        raise SystemExit(0)
    cand.predict = leave
    monkeypatch.setattr(G, "load_development", lambda token, kind, columns=None: data)
    monkeypatch.setattr(G, "load_candidate", lambda p: (cand, b"source"))
    assert cli.main(["--kind", "match", "--candidate", "x.py"]) == 1
    (v,) = _verdicts(private_ledger)
    assert v["verdict"] == "FAIL"
    assert v["requirements"]["consistency"]["status"] == "FAIL"


def test_a_damaged_ledger_line_does_not_stop_a_run_being_recorded(private_ledger):
    private_ledger.parent.mkdir(parents=True, exist_ok=True)
    private_ledger.write_text('{"kind": "match", "verdict": "FAIL"}\n{half a line\n',
                              encoding="utf-8")
    tok = G.start_run(["--kind", "match"], "match")
    assert tok.attempt == 3          # the old-style line and the unreadable one count
    info = G.finish_run(tok, {"kind": "match", "verdict": "ERROR"})
    assert info["attempt"] == 3
    assert _ledger_lines_parse(private_ledger)[-1]["event"] == "verdict"


def _ledger_lines_parse(path):
    out = []
    for x in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(x))
        except ValueError:
            pass
    return out


def test_the_ledger_belongs_to_the_gate_s_repository_whatever_the_working_directory(
        tmp_path, private_ledger, monkeypatch, printed):
    assert REAL_LEDGER == ROOT / "reports" / "inmatch_gate_ledger.jsonl"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    r = subprocess.run([sys.executable, "-c",
                        f"import sys; sys.path.insert(0, r'{ROOT}'); "
                        f"import valwr.inmatch.gate as G; print(G.LEDGER)"],
                       cwd=elsewhere, capture_output=True, text=True, timeout=300)
    assert pathlib.Path(r.stdout.strip()) == REAL_LEDGER, r.stderr
    cli, seen = printed
    # No option redirects it...
    assert cli.main(["--kind", "match", "--candidate", "x.py",
                     "--ledger", str(elsewhere / "mine.jsonl")]) == 2
    assert not (elsewhere / "mine.jsonl").exists()
    # ...and the gate refuses to run from another directory tree.
    monkeypatch.chdir(elsewhere)
    assert cli.main(["--kind", "match", "--candidate", "x.py"]) == 2
    v = _verdicts(private_ledger)
    assert "unrecognized arguments: --ledger" in v[0]["error"]
    assert "its own repository" in v[1]["error"]
    assert list(elsewhere.iterdir()) == []


def test_help_alone_is_not_an_attempt_but_help_with_arguments_is_a_usage_error(
        private_ledger, printed):
    cli, _ = printed
    assert cli.main(["--help"]) == 0
    assert not private_ledger.exists()
    assert cli.main(["--kind", "match", "--help"]) == 2
    (v,) = _verdicts(private_ledger)
    assert v["verdict"] == "ERROR" and "--help cannot be combined" in v["error"]


def test_development_data_cannot_be_loaded_or_judged_without_a_ledger_line(data, prep_a):
    with pytest.raises(G.GateRefused):
        G.load_development(None, "match")
    with pytest.raises(G.GateRefused):
        G.load_development(G.RunToken("forged", "match", 1), "match")
    real = G.DevData(data.index, data.rounds, data.events, data.frames,
                     origin="development")
    with pytest.raises(G.GateRefused):
        G.judge(match_candidate(prep_a), real, prepared=prep_a)
    with pytest.raises(G.GateRefused):
        G.baseline_report(real, "match")
    # A token from start_run (a ledger line) unlocks judging such data.
    tok = G.start_run(["test"], "match")
    real.token = tok
    assert G.judge(match_candidate(prep_a, gain=True), real, prepared=prep_a,
                   report_draws=20).verdict == "PASS"


def test_candidate_files_and_artifacts_must_live_in_sanctioned_places(
        tmp_path, data, prep_a):
    stray = tmp_path / "stray_candidate.py"
    stray.write_text("CANDIDATE = None\n", encoding="utf-8")
    with pytest.raises(G.CandidateError, match="refused"):
        G.load_candidate(stray)
    with pytest.raises(G.CandidateError, match="refused"):
        G.confine(tmp_path / "p.csv", "prediction file")
    with pytest.raises(G.CandidateError, match="refused"):
        G.confine(G.DATA_HOME / "data" / "anything.csv", "prediction file")
    assert G.confine(ROOT / "reports" / "p.csv", "f") == (ROOT / "reports" / "p.csv").resolve()
    assert G.confine(G.DATA_HOME / "models" / "p.csv", "f")
    cand = match_candidate(prep_a, gain=True)
    path = tmp_path / "preds.csv"
    cand.predictions.to_csv(path, index=False)
    cand.predictions = str(path)
    out = run(cand, data, prep_a)[1]
    assert out["predictions"].status == "FAIL" and "refused" in out["predictions"].detail
