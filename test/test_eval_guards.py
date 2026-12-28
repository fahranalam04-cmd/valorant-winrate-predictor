"""Evaluation flaws an audit found, each pinned so it cannot come back.

Every one of these let a run look better, or more trustworthy, than it was:
choosing the shipped model on the test slice, training on matches that were
not ranked 5v5s, a leak check that printed and shipped anyway, a feature matrix
reusable under someone else's split, a symmetry check that only ran on a
machine with a trained model, and experiments whose "validation" rows were not
bounded by the split.

Training runs here end to end on a synthetic matrix: the database supplies
only what train.main reads besides the matrix (roles and norms), and every
output -- results.json, the bundle, the README -- is redirected to tmp.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

from valwr.features import build as fb
from valwr.model import evaluate, holdout, split, train
from valwr.store import schema

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


leakage = _load("test_leakage", ROOT / "test" / "test_leakage.py")

T0 = 1_700_000_000
N = 3000
# Deliberately unequal slices (validation 600, test 300), so a check on how
# many rows the selection saw can tell the two apart.
TRAIN_END, VAL_END = T0 + int(N * 0.7) * 600, T0 + int(N * 0.9) * 600


def synthetic(seed=0, leak=False, test_labels=None) -> pd.DataFrame:
    """A matrix with a weak, realistic signal (AUC near 0.55)."""
    rng = np.random.default_rng(seed)
    d_rating, d_tier = rng.normal(0, 1, N), rng.normal(0, 1, N)
    p = 1 / (1 + np.exp(-(0.15 * d_rating + 0.10 * d_tier)))
    y = (rng.random(N) < p).astype(int)
    noise = rng.integers(-3, 4, N)
    t = T0 + np.arange(N) * 600
    if test_labels is not None:
        # Its own generator, so changing the test labels changes nothing else.
        y = y.copy()
        test = t >= VAL_END
        y[test] = test_labels(np.random.default_rng(99), int(test.sum()))
    df = pd.DataFrame({
        "match_id": [f"m{i}" for i in range(N)], "started_at": t, "target": y,
        "margin": np.where(y == 1, 4, -4) + noise,
        "coverage": rng.integers(5, 11, N),
        "d_rating_mean": d_rating, "d_tier_mean": d_tier,
        "d_tier_max": d_tier + rng.normal(0, 0.5, N),
        "d_noise": rng.normal(0, 1, N)})
    if leak:
        df["d_leak"] = (2 * y - 1) + rng.normal(0, 0.8, N)
    return df


CLEAN = {"mean": 0.5, "std": 0.01, "min": 0.48, "max": 0.52,
         "sigmas_from_chance": 0.3, "draws_over_threshold": 0, "draws": 25}
DIRTY = {**CLEAN, "mean": 0.58, "sigmas_from_chance": 9.0,
         "draws_over_threshold": 20}


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A tmp database with roles, tmp models/reports, and the README left alone."""
    db = tmp_path / "data" / "valwr.db"
    conn = schema.connect(db)
    schema.create_all(conn)
    conn.execute("INSERT INTO ref_agents (uuid,name,role) VALUES ('u1','Jett','Duelist')")
    conn.commit()
    monkeypatch.setenv("DATABASE_PATH", str(db))
    monkeypatch.setenv("MODELS_PATH", str(tmp_path / "models"))
    monkeypatch.setattr(train, "REPORTS", tmp_path / "reports")
    from valwr.model import report
    monkeypatch.setattr(report, "main", lambda argv=None: 0)
    monkeypatch.setattr(split, "compute", lambda c: split.Boundaries(TRAIN_END, VAL_END, N))
    return {"tmp": tmp_path, "db": db, "conn": conn}


def run_train(env, monkeypatch, frame, shuffled=CLEAN, args=("--rebuild",)):
    monkeypatch.setattr(fb, "build_all", lambda conn, **kw: [])
    monkeypatch.setattr(fb, "to_frame", lambda rows: frame.copy())
    monkeypatch.setattr(train, "shuffled_target_check", lambda *a, **k: dict(shuffled))
    return train.main(list(args))


def outputs(env):
    res = env["tmp"] / "reports" / "results.json"
    return (json.loads(res.read_text(encoding="utf-8")) if res.exists() else None,
            (env["tmp"] / "models" / "model.joblib").exists())


class _AllExempt(dict):
    def __contains__(self, name):
        return True


# --- B1. the shipped model is chosen on validation ---------------------

def test_model_selection_uses_validation_not_test(env, monkeypatch):
    seen = {}
    real = train.choose_model

    def spy(val_results, se):
        seen["n"] = {r.n for r in val_results}
        seen["se"] = se
        return real(val_results, se)

    monkeypatch.setattr(train, "choose_model", spy)
    assert run_train(env, monkeypatch, synthetic()) == 0
    n_val = int(((synthetic()["started_at"] >= TRAIN_END)
                 & (synthetic()["started_at"] < VAL_END)).sum())
    n_test = int((synthetic()["started_at"] >= VAL_END).sum())
    assert n_val != n_test
    assert seen["n"] == {n_val}, "selection must be handed validation scores only"
    res, _ = outputs(env)
    assert res["selected_on"] == "validation"

    # Selection only considers what the gate would accept: servable and
    # mirror-symmetric. Baselines (one feature, with an intercept) are not,
    # so they are measured and shown but never shipped.
    import joblib
    bundle = joblib.load(env["tmp"] / "models" / "model.joblib")
    assert bundle["symmetric"] and bundle["mirror_error_validation"] < 1e-9
    assert all(res["mirror_error_validation"][n] < 1e-9 for n in res["shippable"])
    assert any(v >= 1e-9 for v in res["mirror_error_validation"].values()), (
        "precondition: some candidate fails the mirror rule")
    assert "avg rank (fitted)" not in res["shippable"]
    assert bundle["min_coverage"] == 5 and bundle["epoch"] == 1
    assert bundle["slices"]["val"]["n"] == n_val

    # And the rule itself: simplest model within one SE of the best.
    S = evaluate.Scores
    val = [S("logistic regression", 100, 0.6900, 0, 0.55, 0.5, 0),
           S("gradient boosting", 100, 0.6895, 0, 0.55, 0.5, 0),
           S("coin flip", 100, 0.6931, 0, 0.5, 0.5, 0)]
    name, eligible = train.choose_model(val, se=0.001)
    assert name == "logistic regression" and len(eligible) == 2


def test_a_trained_bundle_carries_everything_inference_needs(env, monkeypatch):
    """The bundle train writes, not the one that happens to sit in models/
    (test_model.py checks that one and skips without it): live features need
    the norms, prior, role map and cutoff as well as the estimator."""
    import joblib

    from valwr.model import serving
    assert run_train(env, monkeypatch, synthetic()) == 0
    b = joblib.load(env["tmp"] / "models" / "model.joblib")
    for key in ("estimators", "best", "columns", "norms", "prior_rate",
                "roles", "norms_as_of", "boundaries"):
        assert key in b, f"bundle is missing {key}; live features would drift"
    assert b["roles"] == {"Jett": "Duelist"}
    assert serving.servable(b["best"], b["estimators"]), "selected model is not servable"


def test_scrambling_test_labels_does_not_change_what_ships(env, monkeypatch):
    # Every model made shippable, so selection has real choices to make: with
    # only the mirror-symmetric logistic eligible, any selection rule -- even
    # one reading test -- would ship the same thing and this would prove
    # nothing.
    from valwr.model import train
    monkeypatch.setattr(train, "MIRROR_EXEMPT", _AllExempt())
    run_train(env, monkeypatch, synthetic(test_labels=lambda r, n: r.integers(0, 2, n)))
    first, _ = outputs(env)
    run_train(env, monkeypatch, synthetic(test_labels=lambda r, n: np.ones(n, int)))
    second, _ = outputs(env)
    assert len(first["shippable"]) > 1, "precondition: a real choice"
    assert first["shipped"] == second["shipped"]
    assert first["log_loss_se"] == second["log_loss_se"]
    assert first["n_tied"] == second["n_tied"]


# --- B2. only ranked, clean, 5v5 matches are targets --------------------

def test_swiftplay_and_incomplete_matches_are_not_targets(tmp_path):
    conn = schema.connect(tmp_path / "t.db")
    schema.create_all(conn)
    conn.execute("INSERT INTO ref_agents (uuid,name,role) VALUES ('u1','Jett','Duelist')")
    good = [leakage.make_match(f"g{i}", f"2026-08-{i + 1:02d}T00:00:00Z")
            for i in range(10)]
    swift = leakage.make_match("swift", "2026-08-12T00:00:00Z")
    swift["metadata"]["queue"]["id"] = "swiftplay"
    incomplete = leakage.make_match("incomplete", "2026-08-13T00:00:00Z")
    incomplete["metadata"]["is_completed"] = False
    short = leakage.make_match("short", "2026-08-14T00:00:00Z")
    short["players"] = short["players"][:9]                 # a 4v5
    leakage.ingest(conn, *good, swift, incomplete, short)

    # All three carry a winner, which is all the old filter asked.
    winners = {r[0] for r in conn.execute(
        "SELECT match_id FROM matches WHERE winner IN ('Blue','Red')")}
    assert {"swift", "incomplete", "short"} <= winners

    assert split.compute(conn).n_matches == 10
    built = {r.match_id for r in fb.build_all(
        conn, norms_as_of=holdout.DEVELOPMENT_END, verbose=False)}
    assert built == {f"g{i}" for i in range(10)}


# --- B3. leak checks refuse instead of printing -------------------------

def test_training_refuses_when_the_shuffled_target_check_fails(env, monkeypatch):
    assert run_train(env, monkeypatch, synthetic(), shuffled=DIRTY) == 2
    assert outputs(env) == (None, False), "a refused run writes nothing"
    assert train.leak_failures(DIRTY, {})
    assert not train.leak_failures(CLEAN, {})


def test_training_refuses_above_the_leak_ceiling(env, monkeypatch):
    assert train.LEAK_CEILING_AUC == 0.60
    assert run_train(env, monkeypatch, synthetic(leak=True)) == 2
    assert outputs(env) == (None, False)

    S = evaluate.Scores
    over = S("logistic regression", 100, 0.6, 0, 0.61, 0.6, 0)
    under = S("logistic regression", 100, 0.69, 0, 0.56, 0.53, 0)
    assert train.leak_failures(CLEAN, {"test": [over]})
    assert not train.leak_failures(CLEAN, {"validation": [under]})


# --- B4. a matrix carries the build it came from ------------------------

def test_a_matrix_from_another_build_is_refused(env, monkeypatch, tmp_path):
    b = split.Boundaries(TRAIN_END, VAL_END, N)
    meta = fb.matrix_meta(norms_as_of=TRAIN_END, boundaries=b, min_coverage=5)
    path = tmp_path / "m.parquet"
    fb.write_matrix(synthetic(), path, meta)
    df, got = fb.read_matrix(path, expect=meta)
    assert got["val_end"] == VAL_END and len(df) == N

    other = fb.matrix_meta(norms_as_of=TRAIN_END - 1, boundaries=b, min_coverage=5)
    with pytest.raises(fb.MatrixMismatch, match="norms_as_of"):
        fb.read_matrix(path, expect=other)
    # The coverage floor is part of the identity: a cov-0 sweep matrix is not
    # the training matrix.
    with pytest.raises(fb.MatrixMismatch, match="min_coverage"):
        fb.read_matrix(path, expect={**meta, "min_coverage": 0})
    with pytest.raises(TypeError):
        fb.read_matrix(path)                   # an expectation is required
    bare = tmp_path / "bare.parquet"
    synthetic().to_parquet(bare, index=False)
    with pytest.raises(fb.MatrixMismatch, match="no build parameters"):
        fb.read_matrix(bare, expect=meta)

    # train.main reusing a cache from another build refuses and writes nothing.
    cache = env["db"].parent / "features.parquet"
    shifted = split.Boundaries(TRAIN_END, VAL_END + 600, N)
    fb.write_matrix(synthetic(), cache, fb.matrix_meta(
        norms_as_of=TRAIN_END, boundaries=shifted, min_coverage=5))
    assert run_train(env, monkeypatch, synthetic(), args=()) == 1
    assert outputs(env) == (None, False)


# --- B5. symmetry, without a trained model on disk ----------------------

def test_the_training_logistic_mirrors_exactly_on_antisymmetric_data():
    rng = np.random.default_rng(5)
    X = rng.normal(0, 1, (2000, 12))
    y = (rng.random(2000) < 1 / (1 + np.exp(-X[:, 0] * 0.3))).astype(int)
    model = train.fit_logistic(X, y)
    probe = rng.normal(0, 2, (500, 12))
    p = model.predict_proba(probe)[:, 1]
    q = model.predict_proba(-probe)[:, 1]
    assert np.max(np.abs(p + q - 1)) < 1e-12


def test_training_refuses_an_agent_with_no_role(env, monkeypatch):
    leakage.ingest(env["conn"], leakage.make_match("hush", "2026-08-01T00:00:00Z",
                                                   agent="Hush"))
    assert run_train(env, monkeypatch, synthetic()) == 1
    assert outputs(env) == (None, False)


# --- B6. experiments see validation, nothing later ----------------------

def test_experiment_validation_rows_stop_before_the_split_and_holdout():
    sys.path.insert(0, str(ROOT))
    ex = _load("experiments", ROOT / "tools" / "experiments.py")
    df = synthetic()
    extra = df.iloc[:3].copy()
    extra["match_id"] = ["h0", "h1", "h2"]
    extra["started_at"] = holdout.DEVELOPMENT_END + np.arange(3)
    df = pd.concat([df, extra], ignore_index=True)
    meta = fb.matrix_meta(norms_as_of=TRAIN_END,
                          boundaries=split.Boundaries(TRAIN_END, VAL_END, N),
                          min_coverage=5)

    sliced, b = ex.matrix_split(df, meta)
    va = sliced[sliced["slice"] == "val"]
    assert va["started_at"].max() < VAL_END
    assert (sliced.loc[sliced["match_id"].str.startswith("h"), "slice"]
            == "holdout").all()
    ex.assert_validation_rows(va, b.val_end)

    with pytest.raises(AssertionError, match="val_end"):
        ex.assert_validation_rows(sliced[sliced["slice"] == "test"], b.val_end)
    with pytest.raises(holdout.HoldoutViolation):
        ex.assert_validation_rows(extra, holdout.DEVELOPMENT_END + 10)


# --- trial runs: a candidate's results never overwrite the shipped ones ----

def test_a_trial_run_writes_only_where_it_is_told(env, monkeypatch):
    """A run with --feature-set, --matrix or --reports is a trial: it must
    name a --models-dir that is not the shipped models directory, or it is
    refused before anything is written. --reports alone once redirected
    results.json while the bundle still overwrote the shipped model."""
    import joblib

    from valwr.model import report

    def no_readme(argv=None):
        raise AssertionError("a trial run regenerated the README")

    monkeypatch.setattr(report, "main", no_readme)
    shipped = env["tmp"] / "models" / "model.joblib"     # MODELS_PATH here
    shipped.parent.mkdir()
    shipped.write_bytes(b"the shipped model")
    trial = env["tmp"] / "trial"
    trial.mkdir()
    matrix = trial / "m.parquet"

    shipped_matrix = env["db"].parent / "features.parquet"
    for args in (("--rebuild", "--matrix", str(matrix)),
                 ("--rebuild", "--reports", str(trial / "reports")),
                 ("--rebuild", "--feature-set", "v1+rank"),
                 ("--rebuild", "--min-coverage", "3"),
                 ("--rebuild", "--allow-code-drift"),
                 ("--rebuild", "--matrix", str(matrix),
                  "--models-dir", str(env["tmp"] / "models")),
                 # a trial may not (re)write the shipped matrix either
                 ("--rebuild", "--models-dir", str(trial / "models"))):
        assert run_train(env, monkeypatch, synthetic(), args=args) == 2, args
    assert shipped.read_bytes() == b"the shipped model"
    assert not matrix.exists() and not shipped_matrix.exists()
    assert not (env["tmp"] / "reports").exists()
    assert not (trial / "models").exists()

    assert run_train(env, monkeypatch, synthetic(), args=(
        "--rebuild", "--matrix", str(matrix),
        "--models-dir", str(trial / "models"))) == 0
    assert shipped.read_bytes() == b"the shipped model"
    assert (trial / "models" / "reports" / "results.json").exists()
    assert not (env["tmp"] / "reports").exists()
    assert not shipped_matrix.exists()
    meta = fb.read_matrix_meta(matrix)
    assert meta["feature_set"] == "v1" and meta["code_digest"] == fb.code_digest()
    bundle = joblib.load(trial / "models" / "model.joblib")
    assert bundle["feature_set"] == "v1" and not bundle["code_drift_allowed"]
    assert fb.expect_for_bundle(bundle)["feature_set"] == "v1"

    # The same matrix read as another feature set is refused, writing nothing.
    (trial / "models" / "model.joblib").unlink()
    assert run_train(env, monkeypatch, synthetic(), args=(
        "--matrix", str(matrix), "--feature-set", "v1+rank",
        "--models-dir", str(trial / "models"))) == 1
    assert not (trial / "models" / "model.joblib").exists()


def test_a_matrix_built_by_other_code_is_refused_unless_overridden(env, monkeypatch):
    import joblib
    trial = env["tmp"] / "trial"
    matrix = trial / "m.parquet"
    trial.mkdir()
    b = split.Boundaries(TRAIN_END, VAL_END, N)
    meta = fb.matrix_meta(norms_as_of=TRAIN_END, boundaries=b, min_coverage=5)
    fb.write_matrix(synthetic(), matrix, {**meta, "code_digest": "other code"})
    args = ("--matrix", str(matrix), "--models-dir", str(trial / "models"))
    assert run_train(env, monkeypatch, synthetic(), args=args) == 1
    assert not (trial / "models" / "model.joblib").exists()
    assert run_train(env, monkeypatch, synthetic(),
                     args=args + ("--allow-code-drift",)) == 0
    bundle = joblib.load(trial / "models" / "model.joblib")
    assert bundle["code_drift_allowed"] and bundle["matrix_code_digest"] == "other code"


def test_a_directory_holding_the_shipped_bundle_is_refused_wherever_it_is(tmp_path, monkeypatch):
    """The shipped directory may be configured somewhere this process does
    not look (.env is not read under test, or MODELS_PATH overridden); the
    bundle itself is recognised by the manifest's sha256."""
    import hashlib
    reports = tmp_path / "reports"
    reports.mkdir()
    monkeypatch.setattr(train, "REPORTS", reports)
    elsewhere = tmp_path / "D" / "shipped"
    elsewhere.mkdir(parents=True)
    (elsewhere / "model.joblib").write_bytes(b"shipped bytes")
    (reports / "model_manifest.json").write_text(json.dumps({"artifacts": {
        "model.joblib": {"sha256": hashlib.sha256(b"shipped bytes").hexdigest()}}}))
    assert train.trial_models_refusal(None, tmp_path / "cfg")
    assert train.trial_models_refusal(str(tmp_path / "cfg"), tmp_path / "cfg")
    assert "shipped model" in train.trial_models_refusal(str(elsewhere), tmp_path / "cfg")
    (elsewhere / "model.joblib").write_bytes(b"a trial's bytes")
    assert train.trial_models_refusal(str(elsewhere), tmp_path / "cfg") is None
