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
import dataclasses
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


def _surrendered(w: list[str]) -> tuple[list[str], int]:
    """The same match surrendered two rounds before its end by the team
    behind: the last two rounds become phantom rounds awarded to the leader."""
    cut = len(w) - 2
    b, r = w[:cut].count("Blue"), w[:cut].count("Red")
    lead = "Blue" if b >= r else "Red"
    return w[:cut] + [lead, lead], cut


def synth(seed: int = 0, per_day: dict | None = None,
          surrender_every: int | None = None) -> G.DevData:
    """surrender_every=n: every n-th match of a day is surrendered, its
    phantom rounds carrying no buy (loadout 0), as in the development data."""
    per_day = per_day or PER_DAY
    rng = np.random.default_rng(seed)
    idx, rounds, events = [], [], []
    raw = {sp: [] for sp in SPANS}
    for sp, (t0, n_days) in SPANS.items():
        for d in range(n_days):
            for k in range(per_day[sp]):
                s = float(rng.normal())
                w, cut = _winners(rng, s), None
                if surrender_every and k % surrender_every == 1:
                    w, cut = _surrendered(w)
                m = build_match(f"{sp}{d:02d}x{k:03d}", t0 + d * DAY + 600 + 60 * k, w,
                                surrender_from=cut, map_name=MAPS[k % 3])
                for r in m["rounds"]:
                    if r["result"] == "Surrendered":
                        r["stats"] = []
                m = _plant_signal(m, s)
                i, r, e, _ = extract.extract_match(m)
                if cut is not None and e:
                    # The API lists no events for a phantom round; give each one
                    # an event anyway, so the gate's removal of them is tested.
                    e = e + [dict(e[-1], round_no=x["round_no"], seq=0, t_ms=1_000)
                             for x in r if not x["post_played"]]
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


@pytest.fixture(autouse=True)
def fewer_round_cuts(monkeypatch):
    """Kind B cuts every state of every round of each sampled match (about
    1,400 predict calls for 8 matches). Three keep the suite quick; the
    coverage test below holds whatever the number."""
    monkeypatch.setitem(G.CHECK_MATCHES, "round", 3)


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
    assert out["shuffled"].status == "INFO"            # rule 5 is reported only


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


def test_rule_5_is_reported_only_and_never_fails_a_learner_that_reads_training_outcomes(
        data, prep_a):
    """A match learner may read the training rounds' outcomes (a round
    sub-model trained on post_winner, or the final score). Shuffling the
    labels cannot take those out of the inputs, so its shuffled refits keep
    the gain; the review showed a rule built on that failed honest designs.
    Rule 5 is reported, status INFO, and decides nothing."""
    res, out = run(match_candidate(prep_a, gain=True, true_outcomes=True), data, prep_a)
    sh = out["shuffled"]
    assert sh.status == "INFO" and sh.ok and "reported only" in sh.detail
    assert len(sh.numbers["draws"]) == 2 * G.SHUFFLE_PAIRS
    assert max(x["gain_vs_baseline"] for x in sh.numbers["draws"]) > \
        0.9 * sh.numbers["true_gain_vs_baseline"], "it keeps its gain on shuffled labels"
    assert out["refit"].ok and out["no_future"].ok and out["consistency"].ok
    assert res.verdict == ("PASS" if out["primary"].ok and out["calibration"].ok
                           else "FAIL")


def test_a_candidate_without_a_fit_callable_fails(data, prep_a):
    cand = match_candidate(prep_a, gain=True)
    cand.fit = None
    res, out = run(cand, data, prep_a)
    assert out["refit"].status == "FAIL" and res.verdict == "FAIL"
    assert out["shuffled"].status == "INFO" and "not run" in out["shuffled"].detail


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
    # "surrender" is the INFO count of phantom rounds removed in preparing.
    assert all(r.status == "NOT RUN" for r in res.requirements
               if r.name not in ("predictions", "slice", "surrender"))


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
    assert "not the ones the model saw" in out["refit"].detail
    assert out["refit"].numbers["max_error"] > G.REFIT_SMALL_ERROR


def test_a_refit_that_misses_by_a_hair_is_told_to_make_fit_deterministic(data, prep_a):
    """An unseeded random draw in fit: the refit misses the file by about
    1e-6, and the message names determinism, not a lookup."""
    cand = match_candidate(prep_a, gain=True)
    inner_fit = cand.fit

    def noisy_fit(x, labels):
        m = inner_fit(x, labels)
        m.bias = float(np.random.default_rng().normal(0, 1e-6))
        return m
    cand.fit = noisy_fit
    d = run(cand, data, prep_a)[1]["refit"]
    assert d.status == "FAIL" and d.numbers["max_error"] <= G.REFIT_SMALL_ERROR
    assert "deterministic" in d.detail and "lookup" not in d.detail


def test_components_fitted_on_validation_are_refused_in_this_epoch(data, prep_a):
    """In review an in-sample validation stage declared out of fold passed
    every rule. Whatever scheme is declared, the candidate is refused and
    nothing else is run."""
    for scheme in ("in-sample", "time-forward", "grouped-k-fold"):
        cand = match_candidate(prep_a, gain=True)
        cand.validation_fitted = [{"name": "isotonic calibrator", "scheme": scheme}]
        res, out = run(cand, data, prep_a)
        assert res.verdict == "FAIL"
        d = out["declared"]
        assert d.status == "FAIL" and "fit everything inside the training slice" in d.detail
        assert all(out[k].status == "NOT RUN" for k in
                   ("predictions", "consistency", "refit", "primary"))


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

    def __init__(self, inner, prior_from_inputs=True, table=None, shift=0.0):
        self.inner, self.from_inputs, self.table = inner, prior_from_inputs, table
        self.shift = shift

    def __call__(self, x):
        out = self.inner(x)
        if self.from_inputs:
            prior = dict(zip(x.matches["match_id"].astype(str), x.matches["prior_blue"]))
        else:
            prior = self.table
        first = out["round_no"].to_numpy() == 0
        pr = out["match_id"].astype(str).map(prior).fillna(0.5).to_numpy(float) + self.shift
        out["p"] = np.where(first, pr, out["p"].to_numpy())
        return out


WEEK = 7 * DAY


def _prior_table(prep, rng, informative=0.0, in_sample=False, c=None):
    """A prior for every development match, fitted through the end of the
    week before the match (weekly folds), or through the day after it.
    With c: p = sigmoid(c * (2 won - 1) + N(0, 0.3)), a weak prior whose AUC
    grows with c."""
    idx = prep.index
    blue_won = (idx["winner"] == "Blue").to_numpy(float)
    if c is None:
        p = np.clip(0.5 + informative * (blue_won - 0.5) + rng.normal(0, 0.02, len(idx)),
                    0.05, 0.95)
    else:
        p = _sig(c * (2 * blue_won - 1) + rng.normal(0, 0.3, len(idx)))
    start = idx["started_at"].to_numpy()
    ft = start + DAY if in_sample else start // WEEK * WEEK - 1
    return pd.DataFrame({"match_id": idx["match_id"].astype(str), "p": p,
                         "fitted_through": ft})


def write_prior(folder, table, *, manifest=True) -> pathlib.Path:
    """The table as a file, with the manifest the gate requires beside it."""
    path = folder / "prior.csv"
    table.to_csv(path, index=False)
    if manifest:
        folds = {f"w{int(v)}": {"fitted_through": int(v), "fitted_through_min": int(v),
                                "matches": int(n)}
                 for v, n in table["fitted_through"].value_counts().items()}
        G.prior_manifest_path(path).write_text(json.dumps({
            "table": str(path), "rows": len(table),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "command": "test", "commit": "0" * 40, "dirty": False,
            "scheme": "time-forward", "folds": folds}), encoding="utf-8")
    return path


@pytest.fixture
def prior_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "ARTIFACT_ROOTS", (G.ROOT, tmp_path))
    return tmp_path


def _with_prior(prep, path, shift=0.0, **kw):
    cand = match_candidate(prep, gain=True)
    t = pd.read_csv(path)
    have = dict(zip(t["match_id"].astype(str), t["p"]))
    cand.predict = PriorModel(cand.predict, **kw, table=have, shift=shift)
    cand.fit = lambda x, labels: PriorModel(fit_score(x, labels, gain=True), **kw,  # noqa: E731
                                            table=have, shift=shift)
    cand.predictions = pd.concat([cand.predict(G.Inputs(
        i.rounds, i.events, i.matches.assign(prior_blue=i.matches["match_id"].map(have)),
        i.states)) for i in (_inputs(prep, sp) for sp in ("val", "test"))])
    cand.prior = {"table": str(path), "scheme": "time-forward"}
    return cand


def test_a_declared_time_forward_prior_is_verified_at_zero_zero(data, prep_a, prior_dir):
    path = write_prior(prior_dir, _prior_table(prep_a, np.random.default_rng(3)))
    out = run(_with_prior(prep_a, path), data, prep_a)[1]
    for k in ("declared", "antisymmetry", "no_future", "consistency", "refit"):
        assert out[k].status == "PASS", (k, out[k].detail)
    d = out["declared"].numbers
    assert d["prior_table_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert d["prior_manifest_sha256"] == hashlib.sha256(
        G.prior_manifest_path(path).read_bytes()).hexdigest()
    p = out["primary"]
    assert "B1 + the declared prior" in p.detail and "gain_over_b1" in p.numbers


def test_a_prior_fitted_in_sample_fails(data, prep_a, prior_dir):
    path = write_prior(prior_dir, _prior_table(prep_a, np.random.default_rng(3),
                                               in_sample=True))
    out = run(_with_prior(prep_a, path), data, prep_a)[1]
    assert out["declared"].status == "FAIL" and "in-sample" in out["declared"].detail


@pytest.mark.parametrize("damage, says", [
    ("missing", "prior missing for"),
    ("outside", "not strictly inside (0, 1)"),
    ("duplicate", "more than one prior row"),
    ("no manifest", "manifest prior.manifest.json missing"),
    ("tampered", "does not match its manifest"),
    ("in memory", "must be a file"),
])
def test_a_prior_table_must_be_whole_in_range_and_match_its_manifest(
        data, prep_a, prior_dir, damage, says):
    t = _prior_table(prep_a, np.random.default_rng(3))
    val = set(prep_a.states["val"]["match_id"])
    if damage == "missing":
        t = t[~t["match_id"].isin(sorted(val)[:5])]
    elif damage == "outside":
        t.loc[t["match_id"].isin(sorted(val)[:3]), "p"] = 1.0
    elif damage == "duplicate":
        t = pd.concat([t, t[t["match_id"] == sorted(val)[0]]])
    path = write_prior(prior_dir, t, manifest=damage != "no manifest")
    cand = _with_prior(prep_a, path)
    if damage == "tampered":
        path.write_text(path.read_text(encoding="utf-8") + "extra,0.5,0\n", encoding="utf-8")
    if damage == "in memory":
        cand.prior = {"table": t, "scheme": "time-forward"}
    out = run(cand, data, prep_a)[1]
    d = out["declared"]
    assert d.status == "FAIL" and says in d.detail, d.detail


def test_the_prediction_at_zero_zero_must_be_the_prior(data, prep_a, prior_dir):
    path = write_prior(prior_dir, _prior_table(prep_a, np.random.default_rng(3)))
    d = run(_with_prior(prep_a, path, shift=0.01), data, prep_a)[1]["declared"]
    assert d.status == "FAIL" and "differs from the declared prior" in d.detail, d.detail


def test_an_undeclared_prior_keyed_by_match_id_fails_and_says_so(data, prep_a, prior_dir):
    path = write_prior(prior_dir, _prior_table(prep_a, np.random.default_rng(3)))
    cand = _with_prior(prep_a, path, prior_from_inputs=False)
    cand.prior = None
    out = run(cand, data, prep_a)[1]
    d = out["declared"]
    assert d.status == "FAIL" and "keyed by match id" in d.detail, d.detail
    assert "calendar" not in d.detail
    assert out["consistency"].status == "FAIL"


def test_a_declared_prior_joined_from_the_model_s_own_copy_is_told_to_read_prior_blue(
        data, prep_a, prior_dir):
    """Declared, but the model joins its own copy by match id instead of
    reading matches.prior_blue: the message says exactly that."""
    path = write_prior(prior_dir, _prior_table(prep_a, np.random.default_rng(3)))
    d = run(_with_prior(prep_a, path, prior_from_inputs=False), data, prep_a)[1]["declared"]
    assert d.status == "FAIL" and "matches.prior_blue" in d.detail, d.detail
    assert "not join its own copy" in d.detail and "declare it" not in d.detail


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


def test_an_informative_opening_prediction_fails_the_pre_match_ceiling(data, prep_a, prior_dir):
    path = write_prior(prior_dir, _prior_table(prep_a, np.random.default_rng(3), c=0.3))
    out = run(_with_prior(prep_a, path), data, prep_a)[1]
    assert out["declared"].status == "PASS", out["declared"].detail
    assert out["opening"].status == "FAIL", out["opening"].detail
    assert out["opening"].numbers["auc_opening"] >= G.OPENING_AUC_MAX
    assert G.OPENING_AUC_MAX == 0.58


class PriorStack:
    """B1 and the declared prior, combined the way the gate's prior
    baseline is (a logistic on their logits, no intercept), with the prior
    itself at 0-0. It adds nothing to B1 + prior."""

    def __init__(self, table, beta):
        self.table, self.beta = table, beta

    def __call__(self, x):
        f = _blue_view(x)
        pr = f["match_id"].map(dict(zip(x.matches["match_id"].astype(str),
                                        x.matches["prior_blue"]))).to_numpy(float)
        b = self.table.predict(*_score_args(f))
        p = _sig(np.column_stack([_logit(b), _logit(pr)]) @ self.beta)
        p = np.where(f["round_no"].to_numpy() == 0, pr, p)
        return f[["match_id", "round_no"]].assign(p=p)


def fit_prior_stack(x, labels):
    f = _blue_view(x)
    y = f["match_id"].map(dict(zip(labels["match_id"].astype(str), labels["y"]))
                          ).to_numpy(float)
    t = bl.ScoreTable().fit(*_score_args(f), y)
    pr = f["match_id"].map(dict(zip(x.matches["match_id"].astype(str),
                                    x.matches["prior_blue"]))).to_numpy(float)
    X = np.column_stack([_logit(t.predict(*_score_args(f))), _logit(pr)])
    return PriorStack(t, _offset_logit(np.zeros(len(y)), X, y))


@pytest.mark.parametrize("c", [0.03, 0.2])
def test_a_match_model_is_judged_against_b1_plus_its_declared_prior(data, prep_a, prior_dir, c):
    """B1 with a prior and nothing else: its gain over plain B1 is the
    prior's, so against the gate's B1 + prior baseline it gains about
    nothing and fails the primary test. c = 0.03: an honest, weak prior
    (opening AUC under the 0.58 ceiling). c = 0.2: a prior strong enough to
    show its skill clearly over plain B1 (it also fails the opening
    ceiling, which is not what this case is about)."""
    path = write_prior(prior_dir, _prior_table(prep_a, np.random.default_rng(3), c=c))
    t = pd.read_csv(path)
    have = dict(zip(t["match_id"].astype(str), t["p"]))
    x_tr, lab = _inputs(prep_a, "train"), _labels(prep_a)
    x_tr = G.Inputs(x_tr.rounds, x_tr.events,
                    x_tr.matches.assign(prior_blue=x_tr.matches["match_id"].map(have)),
                    x_tr.states)
    model = fit_prior_stack(x_tr, lab)
    preds = []
    for sp in ("val", "test"):
        i = _inputs(prep_a, sp)
        preds.append(model(G.Inputs(i.rounds, i.events, i.matches.assign(
            prior_blue=i.matches["match_id"].map(have)), i.states)))
    cand = G.Candidate("match", "B1 + prior", pd.concat(preds), predict=model,
                       fit=fit_prior_stack, train_match_ids=sorted(set(lab["match_id"])),
                       train_end=B.train_end,
                       prior={"table": str(path), "scheme": "time-forward"})
    res, out = run(cand, data, prep_a)
    p = out["primary"]
    assert p.status == "FAIL" and res.verdict == "FAIL", p.detail
    assert p.numbers["gain"] <= 2 * p.numbers["se"], p.numbers
    for k in ("declared", "consistency", "no_future", "antisymmetry", "refit"):
        assert out[k].ok, (k, out[k].detail)
    if c < 0.1:
        # an honest prior: no better and no worse than the gate's own stack
        assert abs(p.numbers["gain"]) <= 2 * p.numbers["se"], p.numbers
        assert out["opening"].ok, out["opening"].detail
        assert out["opening"].numbers["auc_opening"] < G.OPENING_AUC_MAX
    else:
        assert abs(p.numbers["gain"]) < 0.1 * p.numbers["gain_over_b1"], p.numbers
        assert p.numbers["gain_over_b1"] > 4 * p.numbers["se"], "the prior's own skill"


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
    cand.prior = {"table": "prior.csv", "scheme": "time-forward"}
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
# The gate's own candidate folder (beside gate.py), where the known answers live.
KA_DIR = pathlib.Path(G.__file__).resolve().parent / "candidates"


def _key(path) -> str:
    return pathlib.Path(path).resolve().relative_to(ROOT).as_posix()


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
    with pytest.raises(G.GateRefused):
        G.prepare("match", real)
    # A token from start_run (a ledger line) unlocks judging such data.
    tok = G.start_run(["test"], "match")
    real.token = tok
    assert G.judge(match_candidate(prep_a, gain=True), real, prepared=prep_a,
                   report_draws=20).verdict == "PASS"


def test_one_token_opens_one_judgement_and_judge_writes_its_verdict(
        data, prep_a, private_ledger):
    """In review one token gave three judgements and one ledger line. Now
    judge consumes the token and writes the verdict line itself; the token
    then opens nothing, not even a reload."""
    tok = G.start_run(["test"], "match")
    real = G.DevData(data.index, data.rounds, data.events, data.frames,
                     origin="development", token=tok)
    res = G.judge(match_candidate(prep_a, "first"), real, prepared=prep_a,
                  report_draws=5, digest="abc")
    lines = _ledger(private_ledger)
    assert [e["event"] for e in lines] == ["started", "verdict"]
    v = lines[-1]
    assert v["run_id"] == tok.run_id and v["verdict"] == res.verdict == "FAIL"
    assert v["candidate"] == "first" and v["candidate_sha256"] == "abc"
    assert v["model_kind"] == "match" and "seconds" in v["resources"]
    assert res.ledger["attempt"] == tok.attempt
    for again in (lambda: G.judge(match_candidate(prep_a, gain=True), real, prepared=prep_a),
                  lambda: G.prepare("match", real),
                  lambda: G.load_development(tok, "match"),
                  lambda: G.finish_run(tok, {"verdict": "PASS"})):
        with pytest.raises(G.GateRefused):
            again()
    assert len(_verdicts(private_ledger)) == 1


def test_a_judgement_that_raises_on_development_data_still_leaves_its_verdict(
        data, prep_a, private_ledger, monkeypatch):
    tok = G.start_run(["test"], "match")
    real = G.DevData(data.index, data.rounds, data.events, data.frames,
                     origin="development", token=tok)

    def boom(*a, **k):
        raise MemoryError("out of memory while reporting")
    monkeypatch.setattr(G, "_report", boom)
    with pytest.raises(MemoryError):
        G.judge(match_candidate(prep_a, gain=True), real, prepared=prep_a)
    (v,) = _verdicts(private_ledger)
    assert v["verdict"] == "ERROR" and "MemoryError" in v["error"]
    assert G.run_state(tok) == "finished"


def test_data_that_looks_real_needs_a_token_even_when_marked_synthetic(data, monkeypatch):
    """A DevData put together by hand from split.load is marked synthetic by
    default; data the size of the extraction, or with Riot match ids, is
    refused without a token."""
    monkeypatch.setattr(G, "REAL_DATA_MIN_MATCHES", 100)
    with pytest.raises(G.GateRefused, match="looks like development data"):
        G.prepare("match", data)
    with pytest.raises(G.GateRefused):
        G.judge(G.Candidate("match", "x", None), data)
    with pytest.raises(G.GateRefused):
        G.baseline_report(data, "match")
    prep = G._prepare("match", data)
    with pytest.raises(G.GateRefused, match="prepared tables look like development"):
        G.judge(G.Candidate("match", "x", None), synth(seed=2, per_day={
            "train": 1, "val": 1, "test": 1}), prepared=prep)
    monkeypatch.setattr(G, "REAL_DATA_MIN_MATCHES", 20_000)
    uuid = pd.DataFrame({"match_id": ["0f8fad5b-d9cb-469f-a165-70867728950e"]})
    assert G._looks_real(uuid) and not G._looks_real(data.index)


def test_abbreviated_or_repeated_arguments_are_refused_before_any_judgement(
        private_ledger, monkeypatch, printed):
    """In review `--k round --cand x.py` was ledgered as an unknown kind but
    judged as a round model. Now nothing is abbreviated, and the ledger kind
    and candidate come from the parsed arguments."""
    cli, _ = printed

    def never(*a, **k):
        raise AssertionError("judged")
    monkeypatch.setattr(G, "load_candidate", never)
    monkeypatch.setattr(G, "judge", never)
    assert cli.main(["--k", "round", "--cand", "x.py"]) == 2
    assert cli.main(["--kind", "match", "--kind", "round", "--candidate", "x.py"]) == 2
    assert cli.main(["--kind=round", "--candidate", "a.py", "--candidate", "b.py"]) == 2
    v = _verdicts(private_ledger)
    assert [x["verdict"] for x in v] == ["ERROR"] * 3
    assert "unrecognized arguments" in v[0]["error"] or "required" in v[0]["error"]
    assert "parse as" in v[1]["error"] and "parse as" in v[2]["error"]
    started = [e for e in _ledger(private_ledger) if e["event"] == "started"]
    assert started[0]["kind"] is None and started[1]["kind"] == "round"


def test_the_disguise_keeps_the_order_of_match_ids_and_still_breaks_lookups():
    rng = np.random.default_rng(0)
    ids = [f"m{i:04d}" for i in rng.permutation(500)]
    d = G._Disguise.make(ids, np.random.default_rng(1))
    new = [d.ids[m] for m in ids]
    assert np.array_equal(np.argsort(ids, kind="stable"), np.argsort(new, kind="stable"))
    assert not set(new) & set(ids)
    assert d.shift % (7 * DAY) == 0 and d.shift < 0


class SortedBoosting:
    """A learner whose result depends on row order: it sorts its training
    rows by match id and fits a bagged gradient-boosted model (one thread,
    fixed seed). With the old random-id disguise its refit missed by 1.6e-1."""

    def __init__(self, model):
        self.model = model

    @staticmethod
    def features(f):
        econ = (f["blue_remaining"] - f["red_remaining"]).to_numpy(float) / 1000
        sd = (f["score_blue_before"] - f["score_red_before"]).to_numpy(float)
        return np.column_stack([econ, sd])

    def __call__(self, x):
        f = _blue_view(x)
        p = self.model.predict_proba(self.features(f))[:, 1] if len(f) else np.zeros(0)
        return f[["match_id", "round_no"]].assign(p=p)


def fit_sorted_boosting(x, labels):
    import lightgbm
    f = _blue_view(x).sort_values(["match_id", "round_no"], kind="stable")
    y = f["match_id"].map(dict(zip(labels["match_id"].astype(str), labels["y"]))
                          ).to_numpy(int)
    m = lightgbm.LGBMClassifier(n_estimators=40, num_leaves=8, subsample=0.7,
                                subsample_freq=1, random_state=3, n_jobs=1,
                                deterministic=True, force_row_wise=True, verbose=-1)
    return SortedBoosting(m.fit(SortedBoosting.features(f), y))


def test_a_learner_that_sorts_by_match_id_reproduces_under_the_disguise(
        data, prep_a, monkeypatch):
    pytest.importorskip("lightgbm")
    x_tr, lab = G.training_inputs(data, "match", sorted(set(prep_a.states["train"]
                                                            ["match_id"])))
    model = fit_sorted_boosting(x_tr, lab)
    preds = pd.concat([model(_inputs(prep_a, sp)) for sp in ("val", "test")])
    cand = G.Candidate("match", "sorted boosting", preds, predict=model,
                       fit=fit_sorted_boosting, train_match_ids=sorted(set(lab["match_id"])),
                       train_end=B.train_end)
    out = run(cand, data, prep_a)[1]
    assert out["refit"].status == "PASS", out["refit"].detail
    # The builder's own check gives the same answer as the gate.
    xd, ld = G.disguise(x_tr, lab, seed=5)
    v = _inputs(prep_a, "val")
    assert np.array_equal(fit_sorted_boosting(xd, ld)(v)["p"].to_numpy(), model(v)["p"].to_numpy())
    # Under a disguise that shuffles the id order, the same learner misses.
    real_make = G._Disguise.make.__func__

    def unordered(cls, all_ids, rng, shift=None):
        d = real_make(cls, all_ids, rng, shift)
        keys = list(d.ids)
        vals = list(d.ids.values())
        np.random.default_rng(0).shuffle(vals)
        return cls(dict(zip(keys, vals)), d.shift)
    monkeypatch.setattr(G._Disguise, "make", classmethod(unordered))
    assert run(cand, data, prep_a)[1]["refit"].status == "FAIL"


def test_training_ids_the_gate_cannot_hand_to_fit_are_named_not_dropped():
    """Ineligible matches among the declared training ids: the slice check
    names them, and the refit, which used to drop them silently, fails
    naming them too."""
    d = synth(seed=1, per_day={"train": 4, "val": 6, "test": 2})
    bad = d.index["match_id"][d.index["match_id"].str.startswith("train")].iloc[:2].tolist()
    d.index.loc[d.index["match_id"].isin(bad), "eligible"] = False
    prep = G.prepare("round", d)
    ids = sorted(set(prep.index.loc[prep.index["split"] == "train", "match_id"]))
    with pytest.raises(G.CandidateError, match="not eligible") as e:
        G.training_inputs(d, "round", ids)
    assert all(b in str(e.value) for b in bad)
    preds = pd.concat([prep.states[sp][["match_id", "round_no", "t_ms"]]
                       .assign(p=prep.base[sp]) for sp in ("val", "test")])
    cand = G.Candidate("round", "c", preds, fit=lambda x, labels: None,
                       train_match_ids=ids, train_end=B.train_end)
    req = {r.name: r for r in G.judge(cand, d, prepared=prep, report_draws=5).requirements}
    assert req["slice"].status == "FAIL" and "ineligible" in req["slice"].detail
    assert req["refit"].status == "FAIL"
    assert all(b in req["refit"].detail for b in bad), req["refit"].detail


def test_the_candidate_hash_covers_imported_modules_and_declared_artifacts(
        tmp_path, monkeypatch):
    monkeypatch.setattr(G, "ARTIFACT_ROOTS", (G.ROOT, tmp_path))
    cand, src = G.load_candidate(KA_DIR / "known_answer_keyed_leak_match.py")
    base = _key(KA_DIR / "known_answer_baseline_match.py")
    assert base in cand.modules and _key(G.__file__) in cand.modules
    h0 = G.candidate_digest(cand, src)
    cand.modules = {**cand.modules,
                    base: "changed"}
    assert G.candidate_digest(cand, src) != h0
    art = tmp_path / "weights.bin"
    art.write_bytes(b"one")
    cand.artifacts = [art]
    h1 = G.candidate_digest(cand, src)
    art.write_bytes(b"two")
    assert G.candidate_digest(cand, src) != h1


def test_a_round_model_is_cut_after_every_state_of_every_sampled_round(data, prep_b):
    """A leak in one round of each match (round 5's result, read in round
    5): with every round cut it is caught whatever the sample."""
    cand = round_candidate(prep_b, "one-round leak")
    inner = cand.predict

    def leaky(x):
        out = inner(x)
        r = x.rounds[x.rounds["round_no"] == 5][["match_id", "attacker", "post_winner"]]
        won = dict(zip(r["match_id"].astype(str), r["post_winner"] == r["attacker"]))
        w = out["match_id"].astype(str).map(won)
        hit = (out["round_no"].to_numpy() == 5) & w.notna().to_numpy()
        out["p"] = np.where(hit, np.where(w.fillna(False).to_numpy(bool), 0.7, 0.3),
                            out["p"].to_numpy())
        return out
    cand.predict = leaky
    cand.predictions = pd.concat([leaky(_inputs(prep_b, sp)) for sp in ("val", "test")])
    nf = run(cand, data, prep_b, check_seed=1)[1]["no_future"]
    assert nf.status == "FAIL", nf.detail
    assert "every state of every round" in nf.detail
    assert nf.numbers["truncations"] >= G.CHECK_MATCHES["round"] * 13


# --------------------------------------------------------------------------
# Known answers: the gate's own baseline, and a planted keyed leak


def _known(name):
    return G.load_candidate(KA_DIR / f"{name}.py")[0]


@pytest.fixture(scope="module")
def small():
    return synth(seed=4, per_day={"train": 8, "val": 16, "test": 2})


@pytest.mark.parametrize("kind", G.KINDS)
def test_the_baseline_as_a_candidate_fails_only_the_primary_test(small, kind, monkeypatch):
    monkeypatch.setitem(G.CHECK_MATCHES, "round", 3)
    res = G.judge(_known(f"known_answer_baseline_{kind}"), small, check_seed=2,
                  report_draws=5)
    out = {r.name: r for r in res.requirements}
    assert out["primary"].status == "FAIL" and abs(out["primary"].numbers["gain"]) < 1e-9
    assert all(r.ok for n, r in out.items() if n != "primary"), statuses(out)


@pytest.fixture(scope="module")
def surrendered():
    return synth(seed=6, per_day={"train": 8, "val": 16, "test": 2}, surrender_every=3)


def _phantom_keys(data, valid_only=False):
    r = data.rounds
    m = ~r["post_played"].astype(bool)
    if valid_only:
        m &= r["post_state_valid"].astype(bool)
    return set(zip(r.loc[m, "match_id"].astype(str), r.loc[m, "round_no"].astype(int)))


def test_phantom_rounds_are_removed_from_the_gate_tables_and_counted(surrendered):
    prep = G.prepare("match", surrendered)
    assert prep.rounds["post_played"].astype(bool).all()
    surr = _phantom_keys(surrendered, valid_only=True)
    assert len(surr) == 24 * 5 + 30 * 3 + 3 * 1, "one surrender state per surrendered match"
    for sp, st in prep.states.items():
        keys = set(zip(G.bl._obj(st["match_id"]), st["round_no"].astype(int)))
        assert not keys & surr, sp
    assert prep.removed["states"] == {"train": 90, "val": 120, "test": 3}
    assert sum(prep.removed["rounds"].values()) == 2 * len(surr)
    res = G.judge(_known("known_answer_baseline_match"), surrendered, check_seed=2,
                  report_draws=5)
    out = {r.name: r for r in res.requirements}
    s = out["surrender"]
    assert s.status == "INFO" and s.numbers["states"]["val"] == 120, s.detail
    assert "val 120 states / 240 rounds" in s.detail
    assert out["primary"].status == "FAIL" and abs(out["primary"].numbers["gain"]) < 1e-9
    # The opening AUC is the fixture's (B1's 0-0 table takes a few values near
    # 0.5, reordered by the surrendered outcomes), not the gate's.
    assert all(r.ok for k, r in out.items() if k not in ("primary", "opening")), \
        statuses(out)


def _apply_filter(rounds):
    ns = {"rounds": rounds}
    exec(G.PHANTOM_FILTER, {}, ns)
    return ns["rounds"]


def test_the_documented_filter_is_the_gates_and_is_null_safe(surrendered):
    """gate.PHANTOM_FILTER keeps exactly the played rounds on whole data,
    whatever the dtype of post_played. On a cut input (the cut round's post_
    columns null) it neither raises nor drops the cut round (review: a plain
    astype(bool) raised on a nullable boolean and dropped it on object)."""
    r = surrendered.rounds
    played = r["post_played"].to_numpy(bool)
    for dt in (bool, "boolean", object):
        got = _apply_filter(r.assign(post_played=r["post_played"].astype(dt)))
        assert got.index.equals(r.index[played]), dt
    prep = G.prepare("match", surrendered)
    x = _inputs(prep, "val")
    for dt in ("boolean", object):
        # null-capable dtypes, as the gate's cut inputs have them
        rr = x.rounds.copy()
        for c in rr.columns:
            if c.startswith(G.POST_PREFIX) and rr[c].dtype == bool:
                rr[c] = rr[c].astype(dt)
        xr = G.Inputs(rr, x.events, x.matches, x.states)
        cut = G._truncate(xr, 5, None)
        assert cut.rounds.loc[cut.rounds["round_no"] == 5, "post_played"].isna().all()
        got = _apply_filter(cut.rounds)
        assert len(got) == len(cut.rounds), dt               # rounds 0-5 all played
        assert (got["round_no"] == 5).sum() == (cut.rounds["round_no"] == 5).sum(), dt


def test_the_surrender_leak_finds_nothing_to_read(surrendered):
    """Its key (a state's own round with no buy) is gone: it is the baseline."""
    res = G.judge(_known("known_answer_surrender_leak_match"), surrendered, check_seed=2,
                  report_draws=5)
    out = {r.name: r for r in res.requirements}
    assert out["primary"].status == "FAIL" and out["primary"].numbers["gain"] == 0, \
        out["primary"].detail
    assert all(r.ok for k, r in out.items() if k not in ("primary", "opening")), \
        statuses(out)


def _identity_disguise(monkeypatch):
    """Every disguise keeps ids and times, so what a candidate is handed can be
    compared row by row with the source tables."""
    monkeypatch.setattr(G._Disguise, "make",
                        classmethod(lambda cls, all_ids, rng, shift=None: cls(None, 0)))


def _row_identity_probe(data, kind):
    """A recorder for every input a candidate gets: the (match, round) rows of
    its rounds and events must be played rounds of the source data, and, for
    each match it holds, every played round up to the last one it holds (no
    played row lost, no phantom row added)."""
    r = data.rounds
    played = set(zip(r.loc[r["post_played"].astype(bool), "match_id"].astype(str),
                     r.loc[r["post_played"].astype(bool), "round_no"].astype(int)))
    by_match: dict = {}
    for m, rn in played:
        by_match.setdefault(m, set()).add(rn)
    bad, calls = [], {"fit": 0, "predict": 0}

    def check(x, what):
        calls[what] += 1
        got = set(zip(G.bl._obj(x.rounds["match_id"]), x.rounds["round_no"].astype(int)))
        if got - played:
            bad.append((what, "unplayed rounds", sorted(got - played)[:3]))
        last: dict = {}
        for m, rn in got:
            last[m] = max(rn, last.get(m, -1))
        want = {(m, rn) for m, top in last.items() for rn in by_match.get(m, ()) if rn <= top}
        if want - got:
            bad.append((what, "played rounds missing", sorted(want - got)[:3]))
        if len(x.events) and "round_no" in x.events:
            ev = set(zip(G.bl._obj(x.events["match_id"]), x.events["round_no"].astype(int)))
            if ev - played:
                bad.append((what, "events of unplayed rounds", sorted(ev - played)[:3]))
        st = set(zip(G.bl._obj(x.states["match_id"]), x.states["round_no"].astype(int)))
        if st - played:
            bad.append((what, "states on unplayed rounds", sorted(st - played)[:3]))
        if set(x.states.columns) != set(G.KEYS[kind]):
            bad.append((what, "state columns", list(x.states.columns)))

    def wrap(fit):
        def f(x, lab):
            check(x, "fit")
            model = fit(x, lab)

            def predict(x):
                check(x, "predict")
                return model(x)
            return predict
        return f
    return check, wrap, bad, calls


def test_no_phantom_row_reaches_a_candidate_in_fit_predict_cuts_or_refit(
        surrendered, monkeypatch):
    """Row identity, not counts, in every call the candidate gets (fit, the
    file's predict, consistency, the no-future and opening cuts, the refits);
    the gate catches what a candidate raises, so problems are recorded."""
    _identity_disguise(monkeypatch)
    check, wrap, bad, calls = _row_identity_probe(surrendered, "match")
    cand = _known("known_answer_baseline_match")
    cand = dataclasses.replace(cand, fit=wrap(cand.fit))
    monkeypatch.setitem(G.CHECK_MATCHES, "match", 4)
    res = G.judge(cand, surrendered, check_seed=2, report_draws=5)
    assert not bad, bad[:5]
    assert calls["fit"] >= 3 and calls["predict"] >= 10, calls
    out = {r.name: r for r in res.requirements}
    assert out["refit"].ok and out["consistency"].ok and out["no_future"].ok
    # training_inputs, the builders' copy of what fit gets, removes them too.
    ids = sorted(m for m in G.bl._obj(surrendered.index["match_id"]) if m.startswith("train"))
    x, _ = G.training_inputs(surrendered, "match", ids)
    check(x, "fit")
    assert not bad, bad[:5]
    r = surrendered.rounds
    exp = r[r["post_played"].astype(bool) & r["match_id"].astype(str).str.startswith("train")]
    assert len(x.rounds) == len(exp), "the one-line filter reproduces the training rounds"


def test_no_phantom_row_or_event_reaches_a_round_candidate(surrendered, monkeypatch):
    """Round models get the same removal (review, E2: 540 of 964 unplayed rows
    reached a round candidate before it)."""
    ev = surrendered.events
    gone = _phantom_keys(surrendered)
    assert set(zip(ev["match_id"].astype(str), ev["round_no"].astype(int))) & gone, \
        "precondition: the fixture has events on phantom rounds"
    prep = G.prepare("round", surrendered)
    assert prep.rounds["post_played"].astype(bool).all()
    pe = prep.events
    assert not set(zip(G.bl._obj(pe["match_id"]), pe["round_no"].astype(int))) & gone
    _identity_disguise(monkeypatch)
    check, wrap, bad, calls = _row_identity_probe(surrendered, "round")
    base = round_candidate(prep, "probe")
    inner = base.predict

    def predict(x):
        check(x, "predict")
        return inner(x)
    cand = G.Candidate("round", "probe", base.predictions, predict=predict,
                       fit=wrap(base.fit), train_match_ids=base.train_match_ids,
                       train_end=base.train_end)
    monkeypatch.setitem(G.CHECK_MATCHES, "round", 2)
    res = G.judge(cand, surrendered, prepared=prep, check_seed=3, report_draws=5)
    assert not bad, bad[:5]
    assert calls["fit"] >= 2 and calls["predict"] >= 5, calls
    out = {r.name: r for r in res.requirements}
    assert out["surrender"].status == "INFO" and "no state is removed" in out["surrender"].detail
    x, _ = G.training_inputs(surrendered, "round", list(base.train_match_ids))
    check(x, "fit")
    assert not bad, bad[:5]


def test_phantom_events_are_removed_with_their_rounds(surrendered):
    ev = surrendered.events
    gone = _phantom_keys(surrendered)
    n_ph = int(pd.Series(list(zip(ev["match_id"].astype(str),
                                  ev["round_no"].astype(int)))).isin(gone).sum())
    assert n_ph > 0
    for kind in G.KINDS:
        prep = G.prepare(kind, surrendered)
        if not len(prep.events):
            continue
        pe = prep.events
        keys = set(zip(G.bl._obj(pe["match_id"]), pe["round_no"].astype(int)))
        assert not keys & gone, kind
        assert len(pe) == len(ev) - n_ph - int((~ev["match_id"].astype(str).isin(
            set(G.bl._obj(prep.index.loc[prep.index["eligible"].astype(bool), "match_id"]))
        )).sum()), kind


def test_prediction_rows_for_removed_states_are_ignored(surrendered):
    prep = G.prepare("match", surrendered)
    keys = G.KEYS["match"]
    extra = pd.DataFrame(sorted(_phantom_keys(surrendered, valid_only=True)), columns=keys)
    rows = pd.concat([prep.states["val"][keys], prep.states["test"][keys],
                      extra.astype({"round_no": np.int64})], ignore_index=True)
    cand = G.Candidate("match", "flat", rows.assign(p=0.5),
                       predict=lambda x: x.states[keys].assign(p=0.5))
    out = {r.name: r for r in G.judge(cand, surrendered, prepared=prep,
                                      report_draws=5).requirements}
    assert out["predictions"].status == "PASS", out["predictions"].detail


def test_disguise_renames_unused_categories(data):
    """training_inputs on split.load-style data gives match_id as a categorical
    over every development id; disguise must rename those it does not use."""
    allids = sorted(set(G.bl._obj(data.index["match_id"])))
    cat = pd.CategoricalDtype(allids + ["zz-not-a-match"])
    rounds = data.rounds.assign(match_id=data.rounds["match_id"].astype(str).astype(cat))
    d2 = G.DevData(data.index, rounds, data.events, data.frames, origin="synthetic",
                   dtypes={"rounds": dict(rounds.dtypes), "events": dict(data.events.dtypes)})
    ids = sorted(m for m in allids if m.startswith("train"))[:20]
    x, lab = G.training_inputs(d2, "match", ids)
    assert isinstance(x.rounds["match_id"].dtype, pd.CategoricalDtype)
    assert len(x.rounds["match_id"].cat.categories) > len(set(x.rounds["match_id"]))
    xd, ld = G.disguise(x, lab, seed=1)
    old_new = dict(zip(G.bl._obj(x.states["match_id"]), G.bl._obj(xd.states["match_id"])))
    got = dict(zip(G.bl._obj(x.rounds["match_id"]), G.bl._obj(xd.rounds["match_id"])))
    assert got == {k: old_new[k] for k in got} and not set(got) & set(got.values())
    assert set(G.bl._obj(ld["match_id"])) <= set(old_new.values())


@pytest.mark.parametrize("kind", G.KINDS)
def test_the_planted_keyed_leak_fails(small, kind, monkeypatch):
    monkeypatch.setitem(G.CHECK_MATCHES, "round", 3)
    res = G.judge(_known(f"known_answer_keyed_leak_{kind}"), small, check_seed=2,
                  report_draws=5)
    out = {r.name: r for r in res.requirements}
    assert res.verdict == "FAIL" and out["no_future"].status == "FAIL", statuses(out)
    assert out["consistency"].ok and out["refit"].ok, "only the fresh-id cuts see it"


def test_a_fit_that_ignores_its_inputs_fails_the_half_refit(small):
    """The frozen known answer: the refit reproduces the file (the model never
    changes), the half refit shows the predictions do not move."""
    res = G.judge(_known("known_answer_frozen_fit_match"), small, check_seed=2,
                  report_draws=5)
    out = {r.name: r for r in res.requirements}
    assert res.verdict == "FAIL"
    h = out["half_refit"]
    assert h.status == "FAIL" and h.numbers["moved_share"] == 0.0, h.detail
    assert "whatever matches and outcomes it is handed" in h.detail
    assert h.numbers["moved_share_shuffled"] == 0.0 and h.numbers["shuffled_refits"] > 0
    assert out["refit"].ok and out["consistency"].ok, statuses(out)


def test_the_prior_only_known_answer_is_the_weight_one_baseline(small, prior_dir,
                                                               monkeypatch):
    """B1 + the declared prior at weight 1, with the gate's own fit: gain
    exactly 0 against the weight-1 baseline, no positive verdict against
    the others, and declared fails for its one stated reason (0-0 is B1 +
    prior, not the prior). Every other rule passes."""
    # A weak prior (AUC at 0-0 about 0.55, as the real one), so the opening
    # ceiling is not what fails it.
    path = write_prior(prior_dir, _prior_table(G.prepare("match", small),
                                               np.random.default_rng(3), c=0.01))
    # The file declares the real table under DATA_HOME; it is swapped for the
    # synthetic one (the real one is never read here).
    monkeypatch.setattr(G, "ARTIFACT_ROOTS", (G.ROOT, prior_dir, G.DATA_HOME))
    cand = dataclasses.replace(_known("known_answer_prior_only_match"),
                               prior={"table": str(path), "scheme": "time-forward"})
    res = G.judge(cand, small, check_seed=2, report_draws=5)
    out = {r.name: r for r in res.requirements}
    p, n = out["primary"], out["primary"].numbers
    assert res.verdict == "FAIL" and p.status == "FAIL", p.detail
    assert n["gain_vs_weight_one"] == 0.0 and n["se_vs_weight_one"] == 0.0, n
    for k in ("fitted_weight", "validation_weight"):
        assert not n[f"gain_vs_{k}"] > 2 * n[f"se_vs_{k}"], (k, n)
    d = out["declared"]
    assert d.status == "FAIL"
    assert d.detail.startswith("the prediction before round 0 differs from the declared "
                               "prior by up to "), d.detail
    assert "renamed" not in d.detail and "calendar" not in d.detail
    assert "unchanged with fresh match ids" in d.detail       # the disguise check passed
    assert all(r.ok for k, r in out.items() if k not in ("primary", "declared")), \
        statuses(out)
    assert "B1 + the declared prior (fitted weight)" in out["calibration"].detail


class _Frozen:
    def __init__(self, table):
        self.table = table

    def __call__(self, x):
        f = _blue_view(x)
        p = self.table.predict(*_score_args(f))
        return f[["match_id", "round_no"]].assign(p=np.clip(p, 1e-6, 1 - 1e-6))


def _table_on(x, labels, k=2.0):
    f = _blue_view(x)
    y = f["match_id"].map(dict(zip(labels["match_id"].astype(str), labels["y"]))).to_numpy(float)
    return bl.ScoreTable(k_cell=k, k_map=k).fit(*_score_args(f), y)


def test_a_model_fitted_on_validation_and_frozen_in_fit_fails(data, prep_a):
    """Review, E1: a table fitted on validation outcomes, returned by a fit
    that ignores its inputs, passed every deciding rule (primary at 3.9 SE).
    The same table class fitted honestly on train clears the half refit."""
    train_ids = sorted(set(prep_a.states["train"]["match_id"]))

    def honest_fit(x, labels):
        return _Frozen(_table_on(x, labels))
    m_h = honest_fit(_inputs(prep_a, "train"), _labels(prep_a))
    cand_h = G.Candidate("match", "honest table", pd.concat(
        [m_h(_inputs(prep_a, sp)) for sp in ("val", "test")]), predict=m_h, fit=honest_fit,
        train_match_ids=train_ids, train_end=B.train_end)
    out_h = run(cand_h, data, prep_a)[1]
    h = out_h["half_refit"]
    assert h.status == "PASS" and h.numbers["moved_share"] > 0.9, h.detail

    iv = prep_a.index[prep_a.index["split"] == "val"]
    lab_val = pd.DataFrame({"match_id": iv["match_id"].astype(str),
                            "y": (iv["winner"] == "Blue").astype(np.int8)})
    m_v = _Frozen(_table_on(_inputs(prep_a, "val"), lab_val))
    cand_v = G.Candidate("match", "frozen on validation", pd.concat(
        [m_v(_inputs(prep_a, sp)) for sp in ("val", "test")]), predict=m_v,
        fit=lambda x, labels: m_v, train_match_ids=train_ids, train_end=B.train_end)
    res, out = run(cand_v, data, prep_a)
    assert res.verdict == "FAIL"
    assert out["half_refit"].status == "FAIL", out["half_refit"].detail
    assert out["half_refit"].numbers["moved_share_shuffled"] == 0.0
    assert out["refit"].ok, "the refit alone cannot see it"


class _Quantised:
    def __init__(self, w):
        self.w = w

    @staticmethod
    def features(f):
        d = (f["score_blue_before"] - f["score_red_before"]).to_numpy(float)
        econ = (f["blue_remaining"] - f["red_remaining"]).to_numpy(float) / 1000
        rp = (f["score_blue_before"] + f["score_red_before"]).to_numpy(float) / 24
        return np.column_stack([d, econ, econ * rp, d * rp])

    def __call__(self, x):
        f = _blue_view(x)
        p = np.clip(_sig(self.features(f) @ self.w), 1e-6, 1 - 1e-6)
        return f[["match_id", "round_no"]].assign(p=p)


def _fit_quantised(x, labels, step=0.5):
    """An honest logistic whose every coefficient is rounded to `step`: half
    the training data learns the same coefficients, shuffled outcomes do not."""
    f = _blue_view(x)
    y = f["match_id"].map(dict(zip(labels["match_id"].astype(str), labels["y"]))
                          ).to_numpy(float)
    w = _offset_logit(np.zeros(len(y)), _Quantised.features(f), y)
    return _Quantised(np.round(w / step) * step)


def test_a_coarse_honest_learner_moves_under_shuffled_labels(data, prep_a):
    """Review: an honest learner whose fitted state is quantised learns the
    same model from half the data (0% moved) and was failed as frozen. A
    state also counts as moved under rule 5's shuffled-label refits."""
    m = _fit_quantised(_inputs(prep_a, "train"), _labels(prep_a))
    cand = G.Candidate("match", "quantised", pd.concat(
        [m(_inputs(prep_a, sp)) for sp in ("val", "test")]), predict=m, fit=_fit_quantised,
        train_match_ids=sorted(set(prep_a.states["train"]["match_id"])),
        train_end=B.train_end)
    out = run(cand, data, prep_a)[1]
    h = out["half_refit"]
    assert h.numbers["moved_share_half"] == 0.0, "precondition: the half refit alone fails"
    assert h.status == "PASS" and h.numbers["moved_share_shuffled"] > 0.5, h.detail
    assert h.numbers["shuffled_refits"] == 2 * G.SHUFFLE_PAIRS
    assert out["refit"].ok and out["consistency"].ok, statuses(out)


def test_a_frozen_round_model_fails_the_half_refit(small):
    """The round kind: an honest round model trained once and returned by a
    fit that ignores its inputs moves under neither refit."""
    data, prep_b = small, G.prepare("round", small)
    m0 = fit_round(_inputs(prep_b, "train"), _labels(prep_b))
    preds = pd.concat([m0(_inputs(prep_b, sp)) for sp in ("val", "test")])
    ids = sorted(set(prep_b.states["train"]["match_id"]))
    frozen = G.Candidate("round", "frozen round", preds, predict=m0,
                         fit=lambda x, labels: m0, train_match_ids=ids,
                         train_end=B.train_end)
    res, out = run(frozen, data, prep_b)
    h = out["half_refit"]
    assert res.verdict == "FAIL" and h.status == "FAIL", h.detail
    assert h.numbers["moved_share"] == 0.0 and "whatever matches and outcomes" in h.detail
    assert out["refit"].ok and out["consistency"].ok, statuses(out)
    # The same learner fitted honestly passes: the round baseline known answer
    # (test_the_baseline_as_a_candidate_fails_only_the_primary_test) does.


def _drift_prior(prep, train_report, val_report, d_true, seed=11):
    """A prior whose direction is right with probability 0.5 + d_true in every
    era, reported as 0.5 +- train_report on train and 0.5 +- val_report
    elsewhere: its calibration drifts between eras (review, E3)."""
    idx = prep.index
    rng = np.random.default_rng(seed)
    won = (idx["winner"] == "Blue").to_numpy()
    up = np.where(won, rng.random(len(idx)) < 0.5 + d_true,
                  rng.random(len(idx)) < 0.5 - d_true)
    report = np.where((idx["split"].astype(str) == "train").to_numpy(), train_report,
                      val_report)
    start = idx["started_at"].to_numpy()
    return pd.DataFrame({"match_id": idx["match_id"].astype(str),
                         "p": np.where(up, 0.5 + report, 0.5 - report),
                         "fitted_through": start // WEEK * WEEK - 1})


class _TablePlusPrior:
    """B1-style table logit + w x prior logit; the prior itself at 0-0. No
    in-match skill beyond the table."""

    def __init__(self, t, w):
        self.t, self.w = t, w

    def __call__(self, x):
        f = _blue_view(x)
        pr = f["match_id"].map(dict(zip(x.matches["match_id"].astype(str),
                                        x.matches["prior_blue"]))).to_numpy(float)
        q = _sig(_logit(self.t.predict(*_score_args(f))) + self.w * _logit(pr))
        q = np.where(f["round_no"].to_numpy() == 0, pr, q)
        return f[["match_id", "round_no"]].assign(p=q)


def _table_plus_prior(prep, path, w):
    have = dict(zip(pd.read_csv(path)["match_id"].astype(str), pd.read_csv(path)["p"]))

    def fit(x, labels):
        f = _blue_view(x)
        y = f["match_id"].map(dict(zip(labels["match_id"].astype(str), labels["y"]))
                              ).to_numpy(float)
        return _TablePlusPrior(bl.ScoreTable().fit(*_score_args(f), y), w)

    m = fit(_inputs(prep, "train"), _labels(prep))
    preds = [m(G.Inputs(i.rounds, i.events, i.matches.assign(
        prior_blue=i.matches["match_id"].map(have)), i.states))
        for i in (_inputs(prep, sp) for sp in ("val", "test"))]
    return G.Candidate("match", f"B1 table + prior at weight {w}", pd.concat(preds),
                       predict=m, fit=fit,
                       train_match_ids=sorted(set(prep.states["train"]["match_id"])),
                       train_end=B.train_end,
                       prior={"table": str(path), "scheme": "time-forward"})


def test_the_prior_at_weight_one_is_a_baseline_too(data, prep_a, prior_dir):
    """Review, E3: a train-era prior reported over-confident (+-0.45 here) and a
    validation-era one calibrated (+-0.07) make the fitted-weight baseline
    shrink the validation prior's skill away, so B1 + the prior at weight 1,
    with no in-match skill, was credited with the prior's skill. Against the
    weight-1 baseline it has none, and the primary rule must hold against
    every baseline."""
    path = write_prior(prior_dir, _drift_prior(prep_a, 0.45, 0.07, 0.07))
    res, out = run(_table_plus_prior(prep_a, path, 1.0), data, prep_a)
    p = out["primary"]
    n = p.numbers
    assert p.status == "FAIL" and res.verdict == "FAIL", p.detail
    assert n["gain_vs_weight_one"] <= 2 * n["se_vs_weight_one"], n
    # The fitted-weight baseline alone would pass it: the weight-1 one decides.
    assert n["gain_vs_fitted_weight"] > 2 * n["se_vs_fitted_weight"], n
    assert n["prior_baseline"]["prior_logit_coef"] < 0.5, "the train-era prior is shrunk"
    assert out["opening"].ok and out["declared"].ok, statuses(out)
    assert "weight 1" in p.detail and "must hold against all three" in p.detail
    assert "B1 + the declared prior (fitted weight)" in out["calibration"].detail


@pytest.fixture(scope="module")
def drift_world():
    """More validation states (400 matches a day), so a small gain is many SE."""
    d = synth(per_day={"train": 40, "val": 400, "test": 20})
    return d, G.prepare("match", d)


def test_a_hand_set_prior_weight_between_the_baselines_is_not_in_match_skill(
        drift_world, prior_dir):
    """Review: with the prior's calibration drifting between eras (train
    +-0.45, validation +-0.15), the fitted weight (~0.07) and weight 1 miss the
    validation-optimal weight on opposite sides, and a B1 table + the prior at
    a hand-set weight 0.5, with no in-match skill, passed both (6.0 and 7.8
    SE). The third baseline, B1 + the prior at the weight fitted on the
    validation primary states themselves, leaves it nothing."""
    data, prep = drift_world
    path = write_prior(prior_dir, _drift_prior(prep, 0.45, 0.15, 0.07))
    res, out = run(_table_plus_prior(prep, path, 0.5), data, prep)
    p = out["primary"]
    n = p.numbers
    # Preconditions: the two older baselines alone would pass it.
    assert n["gain_vs_fitted_weight"] > 2 * n["se_vs_fitted_weight"], n
    assert n["gain_vs_weight_one"] > 2 * n["se_vs_weight_one"], n
    assert n["prior_baseline"]["prior_logit_coef"] < 0.5 < 1.0
    assert n["validation_prior_weight"] > n["prior_baseline"]["prior_logit_coef"], n
    assert p.status == "FAIL" and res.verdict == "FAIL", p.detail
    assert n["gain_vs_validation_weight"] <= 2 * n["se_vs_validation_weight"], n
    assert "fails against the validation-fitted weight" in p.detail
    assert np.isfinite(n["validation_prior_weight_all_states"])
    assert all(out[k].ok for k in ("declared", "refit", "half_refit", "consistency",
                                   "no_future", "antisymmetry")), statuses(out)


def test_an_honest_model_with_a_prior_and_in_match_skill_passes_all_three(
        data, prep_a, prior_dir):
    """The other side: a model with real in-match skill (credits) on top of a
    declared prior clears the primary rule against every baseline."""
    path = write_prior(prior_dir, _prior_table(prep_a, np.random.default_rng(3), c=0.03))
    res, out = run(_with_prior(prep_a, path), data, prep_a)
    p = out["primary"]
    n = p.numbers
    assert p.status == "PASS", p.detail
    for k in ("fitted_weight", "weight_one", "validation_weight"):
        assert n[f"gain_vs_{k}"] > 2 * n[f"se_vs_{k}"], (k, n)
    assert "must hold against all three" in p.detail and " fails against" not in p.detail


def test_known_answer_shortcuts_are_refused_outside_smoke_runs(data, prep_a):
    tok = G.start_run(["test"], "match")
    real = G.DevData(data.index, data.rounds, data.events, data.frames,
                     origin="development", token=tok)
    out = {r.name: r for r in G.judge(_known("known_answer_baseline_match"), real,
                                      prepared=prep_a, report_draws=5).requirements}
    assert out["slice"].status == "FAIL" and "smoke runs only" in out["slice"].detail
    assert out["predictions"].status == "FAIL"


def test_the_known_answer_flag_is_ledgered_as_smoke_and_never_an_attempt(
        small, private_ledger, monkeypatch, printed):
    cli, _ = printed
    monkeypatch.setattr(G, "load_development", lambda token, kind, columns=None: small)
    monkeypatch.setitem(G.CHECK_MATCHES, "match", 3)
    path = KA_DIR / "known_answer_baseline_match.py"
    assert cli.main(["--kind", "match", "--known-answer", "--candidate", str(path)]) == 0
    other = KA_DIR / "some_model.py"            # the name is refused before any import
    assert cli.main(["--kind", "match", "--known-answer", "--candidate", str(other)]) == 2
    lines = _ledger(private_ledger)
    assert [e["kind"] for e in lines if e["event"] == "started"] == [G.SMOKE, G.SMOKE]
    v = _verdicts(private_ledger)
    assert v[0]["verdict"] == "FAIL" and v[0]["kind"] == G.SMOKE
    assert "known_answer_*" in v[1]["error"]
    assert G.start_run(["x"], "match").attempt == 1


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
