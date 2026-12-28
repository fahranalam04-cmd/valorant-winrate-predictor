"""The acceptance gate decides mechanically, and errs toward FAIL.

Synthetic matrices with a known signal: a candidate that genuinely carries
more of it must pass, one that merely ties must not, and each of the hard
requirements -- symmetry, the leak ceiling, a slice neither model trained on
-- must fail on its own when violated.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

from valwr.features import build as fb
from valwr.model import evaluate, split, train

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("gate", ROOT / "tools" / "gate.py")
gate = importlib.util.module_from_spec(_spec)
sys.modules["gate"] = gate          # dataclasses look their module up by name
_spec.loader.exec_module(gate)

T0 = 1_700_006_400 - 1_700_006_400 % 86400        # midnight UTC
DAYS, PER_DAY = 80, 400
TRAIN_END = T0 + 45 * 86400
VAL_END = T0 + 70 * 86400            # 25 validation days, above MIN_DAYS
# The candidate carries the signal in two of thirty features. Realistic
# dimensionality matters to the shuffled-target check: with two features a
# model fitted to shuffled labels points in a random direction of a plane
# that holds the real signal, and its AUC swings by the signal's own size,
# so "no draw over 0.55" fails on an honest model. The production matrix
# has 52 features, where that swing is small.
NOISE = [f"d_n{i}" for i in range(28)]
SIGNAL = ["d_a", "d_b", *NOISE]


def frame(seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = DAYS * PER_DAY
    a, b = rng.normal(0, 1, n), rng.normal(0, 1, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-0.20 * (a + b)))).astype(int)
    noise = {c: rng.normal(0, 1, n) for c in NOISE}
    return pd.DataFrame({**noise,
        "match_id": [f"m{i}" for i in range(n)],
        "started_at": T0 + np.repeat(np.arange(DAYS), PER_DAY) * 86400
                      + np.tile(np.arange(PER_DAY), DAYS) * 300,
        "target": y, "margin": np.where(y == 1, 3, -3), "coverage": 10,
        "d_a": a, "d_b": b, "d_noise": rng.normal(0, 1, n),
        "d_leak": (2 * y - 1) + rng.normal(0, 0.7, n),
        "d_tier_mean": rng.normal(0, 1, n), "d_tier_max": rng.normal(0, 1, n),
        "d_rating_mean": rng.normal(0, 1, n)})


META = fb.matrix_meta(norms_as_of=TRAIN_END,
                      boundaries=split.Boundaries(TRAIN_END, VAL_END, DAYS * PER_DAY),
                      min_coverage=5)


@pytest.fixture(autouse=True)
def _epoch_at_the_synthetic_split(monkeypatch):
    """The gate takes its boundaries from the holdout constants; here they
    are the synthetic frame's."""
    from valwr.model import holdout
    monkeypatch.setattr(holdout, "TRAIN_END", TRAIN_END)
    monkeypatch.setattr(holdout, "VAL_END", VAL_END)


def bundle(df, cols, fit=train.fit_logistic, **extra) -> dict:
    tr = df[df["started_at"] < TRAIN_END]
    model = fit(tr[cols].to_numpy(float), tr["target"].to_numpy(int))
    return {"estimators": {"logistic": model}, "best": "logistic regression",
            "columns": cols, "norms_as_of": TRAIN_END, "min_coverage": 5,
            "epoch": META["epoch"],
            "boundaries": {"train_end": TRAIN_END, "val_end": VAL_END,
                           "development_end": META["development_end"]},
            "slices": split.slice_digests(df, split.Boundaries(TRAIN_END, VAL_END, len(df))),
            "fitted_on_validation": [],
            **extra}


def run(cand, inc, df):
    return {r.name: r for r in gate.evaluate_gate(
        cand, inc, df, META, df, META, draws=25, boot=500)}


@pytest.fixture(scope="module")
def df():
    return frame()


def test_the_gate_passes_a_genuinely_better_candidate(df):
    out = run(bundle(df, SIGNAL), bundle(df, ["d_noise"]), df)
    assert all(r.status == "PASS" for r in out.values()), {
        k: (r.status, r.detail) for k, r in out.items()}


def test_the_gate_fails_a_candidate_that_only_ties(df):
    same = bundle(df, SIGNAL)
    out = run(same, same, df)
    assert out["paired"].status == "FAIL"
    assert all(out[k].ok for k in ("slice", "shuffled", "mirror", "ceiling"))


def test_the_gate_fails_an_asymmetric_candidate_unless_exempt(df, monkeypatch):
    from sklearn.linear_model import LogisticRegression

    def with_intercept(X, y):
        return LogisticRegression(max_iter=1000).fit(X + 0.5, y)

    lopsided = bundle(df, SIGNAL, fit=with_intercept)
    assert run(lopsided, bundle(df, ["d_noise"]), df)["mirror"].status == "FAIL"

    # A candidate cannot exempt itself...
    lopsided["mirror_exempt"] = "trust me"
    assert run(lopsided, bundle(df, ["d_noise"]), df)["mirror"].status == "FAIL"
    # ...only the gate's own allow-list can.
    monkeypatch.setattr(gate, "MIRROR_EXEMPT",
                        {"logistic regression": "in-match: sides differ"})
    out = run(lopsided, bundle(df, ["d_noise"]), df)
    assert out["mirror"].status == "EXEMPT" and out["mirror"].ok


@pytest.mark.parametrize("name, parts", [
    ("gradient boosting", ("gbm",)),                     # early-stopped on it
    ("margin regression", ("margin_reg", "margin_link")),  # link fitted on it
    ("logistic + margin blend", ("logistic", "margin_reg", "margin_link")),
])
def test_the_gate_refuses_a_candidate_fitted_on_its_validation_slice(df, name, parts):
    from sklearn.linear_model import LinearRegression, LogisticRegression
    cand = bundle(df, SIGNAL)
    tr = df[df["started_at"] < TRAIN_END]
    X, y = tr[SIGNAL].to_numpy(float), tr["target"].to_numpy(int)
    reg = LinearRegression().fit(X, tr["margin"].to_numpy(float))
    link = LogisticRegression().fit(reg.predict(X).reshape(-1, 1), y)
    have = {"gbm": cand["estimators"]["logistic"], "logistic": cand["estimators"]["logistic"],
            "margin_reg": reg, "margin_link": link}
    cand.update(best=name, estimators={k: have[k] for k in parts})
    out = run(cand, bundle(df, ["d_noise"]), df)
    assert out["fit"].status == "FAIL", out["fit"].detail
    assert out["shuffled"].status == "FAIL", "no learner to refit for it here"


@pytest.mark.parametrize("change, why", [
    (lambda b: b.update(epoch=b["epoch"] - 1), "from epoch"),
    (lambda b: b.update(boundaries={**b["boundaries"], "train_end": TRAIN_END + 1}),
     "recorded train end"),
    (lambda b: b.pop("boundaries"), "recorded train end None"),
    (lambda b: b["slices"]["train"].update(last=TRAIN_END), "train slice ends"),
    (lambda b: b.pop("slices"), "train slice ends at None"),
])
def test_the_gate_refuses_a_candidate_whose_record_reaches_the_slice(df, change, why):
    """A genuinely better candidate (it passes untouched) refused on its own
    record alone: wrong epoch, or a train end or train slice past the slice."""
    cand = bundle(df, SIGNAL)
    assert run(cand, bundle(df, ["d_noise"]), df)["fit"].status == "PASS"
    change(cand)
    out = run(cand, bundle(df, ["d_noise"]), df)
    assert out["fit"].status == "FAIL" and why in out["fit"].detail, out["fit"].detail


@pytest.mark.parametrize("change, why", [
    (lambda b: b.update(best="mystery model", estimators={"mystery model": lambda f: np.full(len(f), 0.5)}),
     "not a model the gate knows"),
    (lambda b: b.update(fitted_on_validation=["calibrator"]), "uses calibrator"),
    (lambda b: b.pop("fitted_on_validation"), "does not record fitted_on_validation"),
])
def test_the_gate_refuses_what_it_cannot_place_or_what_the_bundle_admits(df, change, why):
    cand = bundle(df, SIGNAL)
    change(cand)
    out = gate.evaluate_gate(cand, bundle(df, ["d_noise"]), df, META, df, META,
                             draws=5, boot=200)
    fit = next(r for r in out if r.name == "fit")
    assert fit.status == "FAIL" and why in fit.detail, fit.detail


def test_the_gate_takes_its_boundaries_from_the_epoch_not_the_matrix(df, monkeypatch):
    """A matrix built at other boundaries is refused, whatever it says."""
    from valwr.model import holdout
    monkeypatch.setattr(holdout, "VAL_END", VAL_END + 86400)
    out = run(bundle(df, SIGNAL), bundle(df, ["d_noise"]), df)
    assert out["slice"].status == "FAIL" and "val_end" in out["slice"].detail


def test_a_gate_run_that_crashes_is_still_ledgered(df, tmp_path, monkeypatch):
    path = tmp_path / "features.parquet"
    fb.write_matrix(df, path, META)
    good = tmp_path / "good.joblib"
    joblib.dump(bundle(df, SIGNAL), good)
    ledger = tmp_path / "gate_ledger.jsonl"
    monkeypatch.setattr(gate, "GATE_LEDGER", ledger)
    monkeypatch.setattr(gate, "evaluate_gate", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        gate.main(["--candidate", str(good), "--incumbent", str(good), "--matrix", str(path)])
    with pytest.raises(FileNotFoundError):
        gate.main(["--candidate", str(tmp_path / "missing.joblib"), "--incumbent",
                   str(good), "--matrix", str(path)])
    import json
    runs = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines()]
    assert [r["verdict"] for r in runs] == ["error", "error"]
    assert "ZeroDivisionError" in runs[0]["requirements"]["error"]["detail"]
    assert runs[1]["candidate_sha256"] is None


def test_the_gate_refuses_matrices_that_disagree_on_a_target(df):
    flipped = df.copy()
    i = flipped.index[(flipped["started_at"] >= TRAIN_END)
                      & (flipped["started_at"] < VAL_END)][:3]
    flipped.loc[i, "target"] = 1 - flipped.loc[i, "target"]
    out = {r.name: r for r in gate.evaluate_gate(
        bundle(df, SIGNAL), bundle(df, ["d_noise"]), df, META, flipped, META,
        draws=5, boot=200)}
    assert out["paired"].status == "FAIL"
    assert "disagree on the target of 3 " in out["paired"].detail
    # Outside the validation slice too: every shared id must agree.
    early = df.copy()
    j = early.index[early["started_at"] < TRAIN_END][:2]
    early.loc[j, "target"] = 1 - early.loc[j, "target"]
    out = {r.name: r for r in gate.evaluate_gate(
        bundle(df, SIGNAL), bundle(df, ["d_noise"]), df, META, early, META,
        draws=5, boot=200)}
    assert "disagree on the target of 2 " in out["paired"].detail


def test_the_false_pass_figures_are_quoted_from_the_gate():
    """docs/MODELING.md and the ledger quote the rates the gate prints, from
    the counts in tools/gate.py -- one source."""
    text = gate.false_pass_text()
    assert list(text.values()) == ["2.3%", "14.3%", "24.3%"]
    doc = (ROOT / "docs" / "MODELING.md").read_text(encoding="utf-8")
    acceptance = doc[doc.index("**Acceptance.**"):doc.index("**Metrics.**")]
    ledger = (ROOT / "reports" / "failure_ledger.json").read_text(encoding="utf-8")
    for label, pct in text.items():
        assert pct in acceptance, f"MODELING.md does not quote {label} {pct}"
        assert pct in ledger, f"the ledger does not quote {label} {pct}"
        n = gate.FALSE_PASS_COUNTS[label]
        assert f"{n} of {gate.FALSE_PASS_SIMS}" in acceptance


def test_the_gate_pairs_only_validation_matches_both_models_were_scored_on(df):
    fewer = df[~df["match_id"].isin([f"m{i}" for i in range(50 * PER_DAY, 50 * PER_DAY + 40)])]
    out = {r.name: r for r in gate.evaluate_gate(
        bundle(df, SIGNAL), bundle(df, ["d_noise"]), df, META, fewer, META,
        draws=5, boot=200)}
    assert "40 candidate-only" in out["paired"].detail
    assert out["paired"].numbers["dropped_candidate"] == 40


def test_a_gain_from_half_the_window_does_not_pass():
    """Positive in quarters 1 and 3 only: big enough on both standard errors,
    so only the quarters rule can refuse it."""
    t = T0 + np.repeat(np.arange(24), 300) * 86400
    quarter = np.minimum((t - T0) // 86400 // 6, 3)
    rng = np.random.default_rng(0)
    d = rng.normal(0, 0.01, len(t)) + np.where(quarter % 2 == 0, 0.02, -0.001)
    ok, info = gate.paired_decision(d, t, boot=300)
    assert info["gain"] > 2 * info["se"], "precondition: passes on SE alone"
    assert not ok and info["quarters_positive"] == 2


def _zero_gain(seed, rho, days=24, per=300, noise=0.03, day_sd=0.002):
    r = np.random.default_rng(seed)
    e = np.zeros(days)
    e[0] = r.normal(0, day_sd)
    for i in range(1, days):
        e[i] = rho * e[i - 1] + r.normal(0, day_sd * np.sqrt(1 - rho ** 2))
    t = T0 + np.repeat(np.arange(days), per) * 86400
    return np.repeat(e, per) + r.normal(0, noise, days * per), t


def test_the_false_pass_rate_under_zero_gain_is_what_the_gate_prints():
    """Zero true gain; how often does the paired rule say PASS?

    Independent days must stay at or below 5%. Persistent (AR(0.7)) day
    effects are where the rule is known to be weak -- 24 days hold about three
    7-day blocks -- so that rate is not asserted to be small, only to be no
    worse than gate.FALSE_PASS_MEASURED, the figure every gate run prints."""
    sims = 300
    rates = {}
    for label, rho in (("independent days", 0.0), ("AR(0.7) day effects", 0.7),
                       ("AR(0.9) day effects", 0.9)):
        rates[label] = np.mean([gate.paired_decision(*_zero_gain(i, rho), boot=300)[0]
                                for i in range(sims)])
    print(rates)
    assert rates["independent days"] <= 0.05
    for label, rate in rates.items():
        assert rate <= gate.FALSE_PASS_MEASURED[label], (label, rate)


def test_the_shuffled_check_refits_a_baseline_candidates_own_learner(df):
    from valwr.model.baselines import FittedBaseline
    tr = df[df["started_at"] < TRAIN_END]
    base = {**bundle(df, ["d_tier_mean"]), "best": "avg rank (fitted)",
            "estimators": {"avg rank (fitted)": FittedBaseline("d_tier_mean").fit(tr).predict}}
    lcols, _ = gate._shuffle_learner(base)
    assert lcols == ["d_tier_mean"]
    assert run(base, bundle(df, ["d_noise"]), df)["shuffled"].ok


def test_the_gate_fails_above_the_leak_ceiling(df):
    out = run(bundle(df, [*SIGNAL, "d_leak"]), bundle(df, ["d_noise"]), df)
    assert out["ceiling"].status == "FAIL"


def test_the_gate_fails_when_the_incumbent_trained_on_the_slice(df):
    late = bundle(df, ["d_noise"])
    late["norms_as_of"] = VAL_END
    out = gate.evaluate_gate(bundle(df, SIGNAL), late, df, META, df,
                             {**META, "norms_as_of": VAL_END}, draws=25, boot=200)
    assert gate.MIN_DAYS == 21
    assert next(r for r in out if r.name == "slice").status == "FAIL"


def test_day_block_standard_error_is_wider_than_naive_when_days_cluster():
    rng = np.random.default_rng(2)
    days = np.repeat(np.arange(30), 200)
    values = rng.normal(0, 1, 30)[days] * 0.5 + rng.normal(0, 1, len(days))
    se, k = evaluate.day_block_mean_se(values, days * 86400, draws=2000)
    naive = values.std(ddof=1) / np.sqrt(len(values))
    assert k == 30
    assert se > 3 * naive, "shared-day noise must widen the interval"


def test_the_gate_exits_non_zero_on_any_failure(df, tmp_path, monkeypatch):
    path = tmp_path / "features.parquet"
    fb.write_matrix(df, path, META)
    good, base = tmp_path / "good.joblib", tmp_path / "base.joblib"
    joblib.dump(bundle(df, SIGNAL), good)
    joblib.dump(bundle(df, ["d_noise"]), base)
    ledger = tmp_path / "gate_ledger.jsonl"
    monkeypatch.setattr(gate, "GATE_LEDGER", ledger)
    common = ["--matrix", str(path), "--draws", "25", "--boot", "300"]
    with pytest.raises(SystemExit):
        gate.main(["--candidate", str(good), "--incumbent", str(base), *common,
                   "--ledger", str(tmp_path / "elsewhere.jsonl")])
    assert gate.main(["--candidate", str(good), "--incumbent", str(base), *common]) == 0
    assert gate.main(["--candidate", str(good), "--incumbent", str(good), *common]) == 1
    assert gate.main(["--candidate", str(base), "--incumbent", str(base), *common]) == 1

    # Every run is on the record, so attempts against an incumbent count.
    import json
    runs = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines()]
    assert [r["verdict"] for r in runs] == ["PASS", "FAIL", "FAIL"]
    assert runs[0]["requirements"]["paired"]["numbers"]["n_paired"] > 0
    assert sum(r["incumbent_sha256"] == runs[0]["incumbent_sha256"] for r in runs) == 2
