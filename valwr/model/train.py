"""The training pipeline: python -m valwr.model.train

Climbs the baseline ladder in order. What ships is chosen on the VALIDATION
slice; the test slice is scored and reported, and never chooses between
models. It can only veto: see the leak ceiling below.

Ordering matters and is the whole reason this is one script rather than
several: the split boundary is computed first, the feature matrix is built at
that cutoff, and only then is anything fitted. Building first and splitting
afterwards fits population statistics on held-out rows.

The test slice is scored once, at the end. Tuning against it repeatedly is a
slower form of overfitting -- and choosing the shipped model on it, as this
script did until the selection was moved to validation, is tuning against it.

Two checks refuse the run outright rather than printing a warning nobody acts
on: the shuffled-target check, and a hard AUC ceiling (LEAK_CEILING_AUC). A
refused run writes no results.json and no bundle.

**The test slice can veto a run, deliberately.** The ceiling is checked on
validation AND test, so a model that crosses it on test stops the run. That
is test data influencing whether anything ships, which the alternative --
deciding on validation alone and merely flagging a test breach -- would
avoid. The stricter choice was taken: a leak alarm should not be silenceable
by where the leak happens to show, and the veto cannot pick a model, only
refuse all of them. What it costs is that a refused run's test slice has been
looked at once more before the next attempt.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from valwr import config
from valwr.features import build as fb
from valwr.model import baselines, evaluate, holdout, serving, split
from valwr.model.holdout import open_development

# The repository's reports/, where everything that reads results.json looks.
# This was "two folders above the database", which was the repository only
# while the database sat in data/: moved to another drive, training wrote its
# report there and the next step judged the new model by the old report.
REPORTS = Path(__file__).resolve().parent.parent.parent / "reports"

RANDOM_STATE = 17

# Swept on validation over C in [0.003, 1.0]. The curve is almost flat --
# 0.6889 at the optimum against 0.6890 at the previous 0.1 -- which is
# itself the finding: regularisation is not what is limiting this model.
LOGISTIC_C = 0.03

# A pre-match model scoring above this AUC is assumed to be leaking, and the
# run is refused. A measured diagnostic of how much lobby-relative past
# performance can predict at all put the realistic pre-match ceiling at about
# 0.56 (range 0.55-0.58) on this data, and published honest benchmarks for
# matchmade games sit below 0.70. 0.60 leaves headroom above everything
# measured while still catching a feature that encodes the outcome.
LEAK_CEILING_AUC = 0.60

# Models exempt from the ceiling because they are *meant* to see the outcome
# (an oracle used as a sanity bound). Train fits none; kept explicit so adding
# one is a visible decision.
ORACLE_MODELS: frozenset[str] = frozenset()

# Swapping the two teams must give exactly 1 - p. Shared with tools/gate.py,
# which applies the same rule: train only ships what the gate would accept.
MIRROR_TOLERANCE = 1e-9
# Model name -> why it may be non-symmetric. Empty: every model here predicts
# a pre-match outcome whose sides are interchangeable. An in-match model would
# be added by name, in review -- never by the bundle declaring itself exempt.
MIRROR_EXEMPT: dict[str, str] = {}


def mirror_error(bundle: dict, frame) -> float:
    """max |p(X) + p(-X) - 1| over `frame`, for the model `bundle` ships."""
    cols = bundle["columns"]
    neg = frame.copy()
    neg[cols] = -neg[cols]
    p = serving.probabilities(bundle, frame)
    q = serving.probabilities(bundle, neg)
    return float(np.max(np.abs(p + q - 1))) if len(p) else 0.0


def selection_se(y, p, started_at) -> tuple[float, str]:
    """The standard error the one-SE band is drawn with, and which one it is.

    The larger of the day-cluster and 7-day moving-block bootstraps -- the same
    interval tools/gate.py judges by. Falls back to the naive SE, loudly, only
    when the slice is too short for either (a toy fixture, never real data).
    """
    c = evaluate.cluster_mean_se(evaluate.per_match_log_loss(y, p), started_at)
    if np.isfinite(c["se"]):
        kind = "7-day block" if c["se"] == c["se_block"] else "day cluster"
        return c["se"], f"{kind} over {c['n_days']} days"
    print("  WARNING: validation too short for a cluster SE; using the naive one")
    return evaluate.log_loss_standard_error(y, p), "naive (slice too short)"


# Bundle components fitted or early-stopped on the validation slice: the
# booster (early stopping) and the margin link (fitted on validation).
VALIDATION_FITTED = frozenset({"gbm", "margin_link"})

# Folds for scoring validation-fitted stages out of fold. See cross_fit().
VAL_FOLDS = 5

# Preference order when models are statistically tied. Lower is simpler, and
# simpler wins ties: fewer moving parts to explain, and less to go wrong in
# the live path.
COMPLEXITY = {
    "coin flip": 0,
    "avg rank (fitted)": 1,
    "best player rank": 1,
    "avg rating (fitted)": 2,
    "logistic regression": 3,
    "logistic + platt": 4,
    "logistic + isotonic": 4,
    "margin regression": 5,
    "logistic + margin blend": 6,
    "gradient boosting": 7,
    "gbm + platt": 8,
    "gbm + isotonic": 8,
}


def feature_columns(df) -> list[str]:
    """Difference features only, dropping any with no variance in training.

    A constant column teaches nothing and upsets some solvers. Twenty of them
    appeared once when the rating pipeline was silently dead, so this also
    doubles as a canary.
    """
    cols = [c for c in df.columns if c.startswith("d_")]
    train = df[df["slice"] == "train"]
    keep = [c for c in cols if train[c].nunique() > 1]
    dropped = sorted(set(cols) - set(keep))
    if dropped:
        print(f"  dropping {len(dropped)} zero-variance features: "
              f"{', '.join(dropped[:5])}{'...' if len(dropped) > 5 else ''}")
    return keep


def fit_logistic(X, y):
    """Logistic on the difference features, symmetric by construction.

    No mean-centering and no intercept, which together make the mirror exact:
    swapping the two teams negates the feature vector, so P(A) + P(B) == 1
    holds to machine precision rather than to a documented tolerance.

    Neither omission is free-floating. `StandardScaler()` subtracts a non-zero
    training mean, so the *standardised* vector stops negating even though the
    raw one negates exactly; the intercept then adds a constant that does not
    negate either. Together they cost 1.8e-03 of mirror error. Removing both
    measured 7.2e-18 at +0.0000 validation log loss -- free, because the
    difference features are already centred near zero by their own
    construction. Measured in docs/MODEL-CHOICE.md.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    model = make_pipeline(
        StandardScaler(with_mean=False),
        LogisticRegression(max_iter=2000, C=LOGISTIC_C, fit_intercept=False,
                           random_state=RANDOM_STATE),
    )
    model.fit(X, y)
    return model


def fit_gbm(X, y, X_val, y_val):
    import lightgbm as lgb
    model = lgb.LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.02,
        num_leaves=15,          # small: the signal is weak and easily overfit
        min_child_samples=60,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=5.0,
        random_state=RANDOM_STATE,
        verbose=-1,
    )
    model.fit(X, y, eval_set=[(X_val, y_val)], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def fit_margin_model(Xtr, m_tr, Xva, m_va, Xte, y_va, p_shape=None):
    """Regress on round margin, then convert the prediction to a probability.

    A binary label carries one bit. The margin carries far more -- 13-3 and
    13-11 are the same bit but very different evidence about which side was
    stronger -- and a classifier discards all of it. Regressing on margin and
    mapping back is standard practice in sports modelling, and it matters most
    exactly here: weak signal and limited data, where every sample has to work
    harder.

    The margin-to-probability mapping is fitted on validation, never on test.
    """
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    reg = make_pipeline(StandardScaler(), Ridge(alpha=50.0))
    reg.fit(Xtr, m_tr)

    # Map predicted margin -> P(win) using held-out data.
    mhat_va = reg.predict(Xva).reshape(-1, 1)
    link = LogisticRegression(max_iter=1000)
    link.fit(mhat_va, y_va)

    return reg, link, link.predict_proba(reg.predict(Xte).reshape(-1, 1))[:, 1]


CALIBRATION_METHODS = ("none", "platt", "isotonic")   # ties go to the earlier


def _calibrator(method: str):
    """fit(p, y) -> predict(p) for one calibration method ("none" = identity)."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    def fit(p, y):
        p = np.asarray(p, dtype=float)
        if method == "none":
            return lambda q: np.clip(np.asarray(q, dtype=float), 1e-6, 1 - 1e-6)
        if method == "isotonic":
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.02, y_max=0.98)
            iso.fit(p, y)
            return lambda q: np.clip(iso.predict(np.asarray(q, dtype=float)),
                                     1e-6, 1 - 1e-6)
        platt = LogisticRegression(max_iter=1000)
        platt.fit(p.reshape(-1, 1), y)
        return lambda q: platt.predict_proba(
            np.asarray(q, dtype=float).reshape(-1, 1))[:, 1]
    return fit


def calibrate(p_val, y_val, p_test):
    """Calibrate on validation, applied to test. Never fitted on test.

    Chooses among no calibration, Platt and isotonic by OUT-OF-FOLD log loss
    on validation. Isotonic is the most flexible and, on a signal this weak,
    it overfits: fitted blindly it made log loss WORSE than the uncalibrated
    model (0.6976 against 0.6922). Comparing the methods on the same rows they
    were fitted on repeated that mistake one level up: on a signal this weak
    isotonic nearly always "wins" in-sample and then loses on fresh rows (see
    test_calibration_is_chosen_on_validation_not_assumed). Each method is
    therefore scored by cross_fit, and "none" is a candidate.

    Returns (calibrated test probabilities, (method, fitted calibrator)).
    """
    from sklearn.metrics import log_loss

    oof = {m: log_loss(y_val, cross_fit(p_val, y_val, _calibrator(m)), labels=[0, 1])
           for m in CALIBRATION_METHODS}
    method = min(CALIBRATION_METHODS, key=lambda m: oof[m])
    fit = _calibrator(method)(p_val, y_val)
    return fit(p_test), (method, fit)


def cross_fit(x, y, fit, folds: int = VAL_FOLDS) -> np.ndarray:
    """Out-of-fold predictions within one slice, in contiguous time folds.

    The calibrators and the margin link are fitted ON validation, so scoring
    them on validation is scoring them on their own training data: optimistic,
    and an optimistic "best" narrows the one-standard-error band and can push
    the simpler models out of it. Each fold is predicted by a copy fitted on
    the other folds instead. `fit(x, y)` returns a predict function.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    out = np.empty(len(x), dtype=float)
    for idx in np.array_split(np.arange(len(x)), folds):
        keep = np.ones(len(x), dtype=bool)
        keep[idx] = False
        out[idx] = fit(x[keep], y[keep])(x[idx])
    return out


def _margin_link_fit(m, y):
    from sklearn.linear_model import LogisticRegression
    link = LogisticRegression(max_iter=1000)
    link.fit(np.asarray(m, dtype=float).reshape(-1, 1), y)
    return lambda q: link.predict_proba(np.asarray(q, dtype=float).reshape(-1, 1))[:, 1]


def choose_model(val_results, se: float):
    """The one-standard-error rule, on validation scores only.

    Returns (name, eligible). `val_results` must be scores on the validation
    slice; train.main asserts that before calling.
    """
    ranked = sorted(val_results, key=lambda r: r.log_loss)
    threshold = ranked[0].log_loss + se
    eligible = [r for r in ranked if r.log_loss <= threshold]
    return min(eligible, key=lambda r: COMPLEXITY.get(r.name, 99)).name, eligible


def shuffled_clean(shuf: dict) -> bool:
    return shuf["sigmas_from_chance"] < 3.0 and shuf["draws_over_threshold"] == 0


def leak_failures(shuf: dict, scored: dict[str, list]) -> list[str]:
    """Every reason this run must not ship, empty when it may.

    `scored` maps a slice name to the Scores computed on it.
    """
    out = []
    if not shuffled_clean(shuf):
        out.append(
            f"shuffled-target check failed: mean AUC {shuf['mean']:.4f}, "
            f"{shuf['sigmas_from_chance']:.1f} sigma from chance, "
            f"{shuf['draws_over_threshold']}/{shuf['draws']} draws over 0.55")
    for slice_name, results in scored.items():
        for r in results:
            if r.name in ORACLE_MODELS or not np.isfinite(r.auc):
                continue
            if r.auc > LEAK_CEILING_AUC:
                out.append(f"{r.name} scored AUC {r.auc:.3f} on {slice_name}, "
                           f"above the {LEAK_CEILING_AUC} leak ceiling")
    return out


def shuffled_target_check(X, y, X_test, y_test, draws: int = 25,
                          fit=None) -> dict:
    """Retrain on shuffled labels repeatedly; the AUCs must centre on 0.5.

    If a model can predict shuffled labels, a feature encodes the outcome.

    Deliberately many draws rather than one. A single shuffle has a standard
    deviation around 0.014 at this sample size, so one draw landing at 0.518
    looks alarming and means nothing -- which happened, and cost a round of
    investigation. The distribution is the test; a single sample is a rumour.
    """
    from sklearn.metrics import roc_auc_score
    aucs = []
    for seed in range(draws):
        rng = np.random.default_rng(seed)
        model = (fit or fit_logistic)(X, rng.permutation(y))
        aucs.append(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
    a = np.asarray(aucs)
    se = a.std() / max(len(a) ** 0.5, 1e-9)
    return {
        "mean": float(a.mean()),
        "std": float(a.std()),
        "min": float(a.min()),
        "max": float(a.max()),
        # No spread (one draw) cannot show the mean is near 0.5.
        "sigmas_from_chance": (float(abs(a.mean() - 0.5) / se) if se else
                               0.0 if a.mean() == 0.5 else float("inf")),
        "draws_over_threshold": int((a > 0.55).sum()),
        "draws": draws,
    }


def trial_models_refusal(models_dir, configured) -> str | None:
    """Why a trial run may not write to `models_dir`; None if it may.

    Refused: no directory given; the directory config resolves for this
    process (what the dashboard loads when run the same way); or any
    directory already holding the shipped bundle, recognised by the sha256
    reports/model_manifest.json records for it -- so a shipped directory this
    process is not configured with (MODELS_PATH overridden here, .env read
    elsewhere) is still caught. Where the models live is config's answer
    alone (test_roleindex), so no path is guessed here."""
    if not models_dir:
        return ("a trial run (--feature-set, --matrix, --reports, "
                "--min-coverage, --allow-code-drift or "
                "--models-dir) needs --models-dir: an explicit directory that "
                "is not the shipped models directory")
    target = Path(models_dir).resolve()
    if target == Path(configured).resolve():
        return (f"--models-dir {models_dir} is the shipped models directory; "
                f"a trial run writes elsewhere")
    bundle = target / "model.joblib"
    manifest = REPORTS / "model_manifest.json"
    if bundle.exists() and manifest.exists():
        import hashlib
        want = (json.loads(manifest.read_text(encoding="utf-8"))
                .get("artifacts", {}).get("model.joblib", {}).get("sha256"))
        if want and hashlib.sha256(bundle.read_bytes()).hexdigest() == want:
            return (f"{bundle} is the shipped model (its sha256 is the "
                    f"manifest's); a trial run writes elsewhere")
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="valwr.model.train")
    ap.add_argument("--min-coverage", type=int, default=5)
    ap.add_argument("--rebuild", action="store_true",
                    help="rebuild the feature matrix rather than reusing parquet")
    ap.add_argument("--matrix", default=None,
                    help="the feature matrix to read, or to write with --rebuild "
                         "(default: features.parquet beside the database)")
    ap.add_argument("--feature-set", default=fb.BASE_FEATURE_SET,
                    help="which feature set the matrix holds and the model uses "
                         f"(default {fb.BASE_FEATURE_SET}; see features.build)")
    ap.add_argument("--reports", default=None,
                    help="write results.json here instead of the repository's "
                         "reports/, and leave the README alone: for a trial run "
                         "whose numbers are not the shipped model's")
    ap.add_argument("--models-dir", default=None,
                    help="where a trial run writes its bundle; required by any "
                         "run with --feature-set, --matrix or --reports, and "
                         "never the shipped models directory")
    ap.add_argument("--allow-code-drift", action="store_true",
                    help="train on a matrix whose recorded code digest differs "
                         "from the current code (recorded in the bundle)")
    ap.add_argument("--replace-promoted", action="store_true",
                    help="let this ungated run overwrite a promoted model")
    args = ap.parse_args(argv)
    fb.feature_families(args.feature_set)          # an unknown set fails now

    s = config.load(require_key=False)

    # A trial run -- another feature set, another matrix, results elsewhere --
    # must not be able to replace the shipped model. --reports alone used to
    # redirect results.json while the bundle still went to the shipped
    # models directory, which the dashboard loads.
    trial = bool(args.feature_set != fb.BASE_FEATURE_SET or args.matrix
                 or args.reports or args.models_dir or args.allow_code_drift
                 or args.min_coverage != ap.get_default("min_coverage"))
    if trial:
        refused = trial_models_refusal(args.models_dir, s.models_path)
        if refused:
            print(f"\n  REFUSED -- {refused}")
            return 2
        models_out = Path(args.models_dir)
    else:
        models_out = s.models_path
        from valwr.model import manifest
        refused = None if args.replace_promoted else manifest.replacing_promoted(models_out)
        if refused:
            print(f"\n  REFUSED -- {refused}")
            return 2

    conn = open_development(s.database_path)

    # --- 0. every agent in the data has a role ----------------------
    # Otherwise the composition features quietly count that player as no
    # role, and the model trains on teams that look like they are missing one.
    from valwr.store import reference
    missing = reference.agents_without_role(conn)
    if missing:
        print(f"\nagents with no role in ref_agents: {', '.join(missing)}\n"
              "refresh the reference tables first: python -m valwr.check")
        return 1

    # --- 1. boundary first, matrix second ---------------------------
    b = split.compute(conn)
    print(f"split boundary: train ends {b.train_end}, val ends {b.val_end} "
          f"({b.n_matches:,} eligible development matches)")

    shipped_matrix = s.database_path.parent / "features.parquet"
    cache = Path(args.matrix) if args.matrix else shipped_matrix
    if trial and (args.rebuild or not cache.exists()) and (
            cache.resolve() == shipped_matrix.resolve()):
        # The shipped matrix is what the default run and the holdout scorer
        # read; a trial may read it but never (re)write it.
        print("\n  REFUSED -- a trial run would write the shipped feature "
              f"matrix {shipped_matrix}; pass --matrix elsewhere")
        return 2
    expect = fb.matrix_meta(norms_as_of=b.train_end, boundaries=b,
                            min_coverage=args.min_coverage,
                            feature_set=args.feature_set)
    if args.rebuild or not cache.exists():
        meta = {}
        rows = fb.build_all(conn, norms_as_of=b.train_end,
                            min_coverage=args.min_coverage)
        df = fb.drop_other_families(fb.to_frame(rows), args.feature_set)
        fb.write_matrix(df, cache, {**expect, "db_fingerprint": fb.db_fingerprint(conn)})
        matrix_code = fb.code_digest()
    else:
        try:
            df, meta = fb.read_matrix(cache, expect=expect)
        except fb.MatrixMismatch as e:
            print(f"\n{e}")
            return 1
        matrix_code = meta.get("code_digest")
        if matrix_code != fb.code_digest() and not args.allow_code_drift:
            print(f"\n{cache.name} was built by other code (digest "
                  f"{str(matrix_code)[:12]}, current {fb.code_digest()[:12]}); "
                  f"rebuild it, or pass --allow-code-drift to train on it "
                  f"anyway (recorded in the bundle)")
            return 1
        print(f"  reusing {cache.name} ({len(df):,} rows) -- --rebuild to refresh")

    # Rebuild the exact norms the matrix was built with, so inference can
    # reuse them rather than approximating them later.
    from valwr.rating.normalize import build_norms
    from valwr.store import temporal as _temporal
    if meta.get("db_fingerprint") not in (None, fb.db_fingerprint(conn)):
        print("  NOTE: the database has changed since this matrix was built, so the "
              "norms refitted now\n  can differ slightly from the ones its features "
              "used; --rebuild makes them match")
    norms_used = build_norms(conn, b.train_end)
    prior_used = _temporal.population_win_rate(conn, b.train_end)

    df = split.apply(df, b).sort_values("started_at").reset_index(drop=True)
    # Defence in depth: build_all never emits a holdout row, but a matrix is a
    # file and files outlive the code that wrote them.
    holdout.assert_development(df["started_at"], "feature-matrix row")
    # The crawler collects the same match via several players, so duplicates
    # across splits are a live risk rather than a theoretical one.
    before = len(df)
    df = df.drop_duplicates(subset="match_id", keep="first")
    if len(df) < before:
        print(f"  dropped {before - len(df):,} duplicate match_ids")
    print(split.describe(df))

    # Never a column of a family outside this feature set.
    df = fb.drop_other_families(df, args.feature_set)
    cols = feature_columns(df)
    tr, va, te = (df[df["slice"] == k] for k in ("train", "val", "test"))
    if min(len(tr), len(va), len(te)) < 50:
        print("\nnot enough data in one of the slices yet")
        return 1
    Xtr, ytr = tr[cols].to_numpy(float), tr["target"].to_numpy(int)
    Xva, yva = va[cols].to_numpy(float), va["target"].to_numpy(int)
    Xte, yte = te[cols].to_numpy(float), te["target"].to_numpy(int)
    print(f"\n  {len(cols)} features | train {len(tr):,} | val {len(va):,} "
          f"| test {len(te):,}")

    # Every model is scored twice: on validation, where the shipped model is
    # chosen, and on test, which is reported and never consulted to choose.
    # Selection used to read the test list -- the test slice was choosing the
    # model whose test score was then published.
    results, val_results = [], []
    probs: dict[str, np.ndarray] = {}         # test probabilities, by name
    val_probs: dict[str, np.ndarray] = {}

    def record(name: str, p_val, p_test) -> None:
        val_probs[name] = np.asarray(p_val, dtype=float)
        probs[name] = np.asarray(p_test, dtype=float)
        val_results.append(evaluate.score(name, yva, val_probs[name]))
        results.append(evaluate.score(name, yte, probs[name]))

    # --- 2. baselines -----------------------------------------------
    for name, fn in baselines.fitted(tr).items():
        record(name, fn(va), fn(te))

    # --- 3. logistic ------------------------------------------------
    lr = fit_logistic(Xtr, ytr)
    p_lr_va = lr.predict_proba(Xva)[:, 1]
    p_lr_te = lr.predict_proba(Xte)[:, 1]
    record("logistic regression", p_lr_va, p_lr_te)
    p_lr_cal, (lr_method, _) = calibrate(p_lr_va, yva, p_lr_te)
    if lr_method != "none":      # "none" would only repeat the row above
        record(f"logistic + {lr_method}",
               cross_fit(p_lr_va, yva, _calibrator(lr_method)), p_lr_cal)

    # --- 4. gradient boosting ---------------------------------------
    # Early-stopped on validation, so its validation score is mildly
    # optimistic. Not cross-fitted (that would mean refitting the booster
    # per fold); disclosed instead, and the one-standard-error rule's
    # preference for simpler models works against it.
    gbm = fit_gbm(Xtr, ytr, Xva, yva)
    p_gb_va = gbm.predict_proba(Xva)[:, 1]
    p_gb_te = gbm.predict_proba(Xte)[:, 1]
    record("gradient boosting", p_gb_va, p_gb_te)
    p_gb_cal, (gb_method, _) = calibrate(p_gb_va, yva, p_gb_te)
    if gb_method != "none":
        record(f"gbm + {gb_method}",
               cross_fit(p_gb_va, yva, _calibrator(gb_method)), p_gb_cal)

    # --- 4b. margin regression ---------------------------------------
    m_tr = tr["margin"].to_numpy(float)
    m_va = va["margin"].to_numpy(float)
    reg, link, p_mg_te = fit_margin_model(Xtr, m_tr, Xva, m_va, Xte, yva)
    # The link is fitted on validation, so its validation score is cross-fit.
    p_mg_va = cross_fit(reg.predict(Xva), yva, _margin_link_fit)
    record("margin regression", p_mg_va, p_mg_te)

    # Averaging two models that make different mistakes usually beats both.
    record("logistic + margin blend", 0.5 * p_lr_va + 0.5 * p_mg_va,
           0.5 * p_lr_te + 0.5 * p_mg_te)

    # --- 5. report ---------------------------------------------------
    print("\n" + "=" * 68)
    print("VALIDATION RESULTS  (where the shipped model is chosen)")
    print("=" * 68)
    print(evaluate.header())
    for r in sorted(val_results, key=lambda r: r.log_loss):
        print(r.row())
    print("\n" + "=" * 68)
    print("TEST SET RESULTS  (touched once; reported, never used to choose)")
    print("=" * 68)
    print(evaluate.header())
    for r in sorted(results, key=lambda r: r.log_loss):
        print(r.row())

    rank = next(r for r in results if r.name == "avg rank (fitted)")
    best = min(results, key=lambda r: r.log_loss)
    ci = evaluate.confidence_interval(best.accuracy, best.n)
    print(f"\n  lowest test log loss: {best.name}")
    print(f"  accuracy {best.accuracy*100:.1f}% +/- {ci*100:.1f}%  "
          f"(95% CI, n={best.n:,})")
    print(f"  rank baseline    {rank.accuracy*100:.1f}%")
    beat = best.log_loss < rank.log_loss
    print(f"  beats rank baseline on log loss: {'YES' if beat else 'NO'}")

    # --- 5b. coverage strata -----------------------------------------
    # How many of the ten players we actually knew about matters more than
    # the headline number suggests, and reporting one blended figure hides it.
    print("\n  by how many of the 10 players had prior history:")
    print(f"    {'coverage':>10} {'n':>7} {'logloss':>9} {'auc':>7} {'acc':>8}")
    strata = []
    for lo, hi, label in [(5, 6, "5-6"), (7, 8, "7-8"), (9, 10, "9-10")]:
        m = (te["coverage"] >= lo) & (te["coverage"] <= hi)
        if m.sum() < 150:
            continue
        sc = evaluate.score(label, yte[m.to_numpy()], p_lr_te[m.to_numpy()])
        strata.append(sc)
        print(f"    {label:>10} {sc.n:>7,} {sc.log_loss:>9.4f} "
              f"{sc.auc:>7.3f} {sc.accuracy*100:>7.1f}%")

    # --- 6. leakage checks: refuse, do not warn -----------------------
    # On validation, like everything else that decides anything. A failing
    # check used to print "LEAK -- INVESTIGATE" and then write the bundle
    # anyway; now nothing is written.
    shuf = shuffled_target_check(Xtr, ytr, Xva, yva)
    clean = shuffled_clean(shuf)
    print(f"\n  shuffled-target on validation ({shuf['draws']} draws): "
          f"mean AUC {shuf['mean']:.4f} +/- {shuf['std']:.4f}, "
          f"range {shuf['min']:.3f}-{shuf['max']:.3f}")
    print(f"    {shuf['sigmas_from_chance']:.1f} sigma from chance, "
          f"{shuf['draws_over_threshold']}/{shuf['draws']} over 0.55 -> "
          f"{'OK' if clean else 'LEAK'}")
    refused = leak_failures(shuf, {"validation": val_results, "test": results})
    if refused:
        print("\n  REFUSED -- nothing written. Assume leakage and investigate:")
        for reason in refused:
            print(f"    - {reason}")
        return 2

    # --- 7. choose what to ship, then persist -------------------------
    # Ship the SIMPLEST model within one standard error of the best, not
    # whichever happened to win. Consecutive runs crowned "logistic + margin
    # blend" and then "gradient boosting" on the same data -- the ranking
    # flips because the gaps are smaller than the noise, so selecting on the
    # raw minimum is selecting on noise. The one-standard-error rule is the
    # standard remedy and it also happens to ship the model that is easier to
    # explain and cheaper to run live.
    #
    # On validation only: the best model, its standard error and the tied set
    # are all validation quantities. Decided *before* results.json is written,
    # because the report needs to mark which model actually ships.
    assert all(r.n == len(va) for r in val_results), "selection must see validation"
    # Only what could ship and that the gate would accept: servable from the
    # bundle, and mirror-symmetric under the gate's own rule. The one-SE rule
    # used to pick a baseline (one feature, with an intercept) that the gate
    # then failed on symmetry.
    estimators = {"logistic": lr, "gbm": gbm, "margin_reg": reg,
                  "margin_link": link}
    fitted_baselines = baselines.fitted(tr)
    for bname in fitted_baselines:
        if bname != "coin flip":
            estimators[bname] = fitted_baselines[bname]
    shippable, mirror_of = [], {}
    for r in val_results:
        if not serving.servable(r.name, estimators):
            continue
        err = mirror_error({"estimators": estimators, "best": r.name,
                            "columns": cols}, va)
        mirror_of[r.name] = err
        if err < MIRROR_TOLERANCE or r.name in MIRROR_EXEMPT:
            shippable.append(r)
    print("\n  mirror error on validation: " + ", ".join(
        f"{k} {v:.1e}" for k, v in mirror_of.items()))
    if not shippable:
        print("\n  REFUSED -- no servable model is mirror-symmetric")
        return 2
    best_val = min(shippable, key=lambda r: r.log_loss)
    se, se_kind = selection_se(yva, val_probs[best_val.name],
                               va["started_at"].to_numpy())
    winner_name, eligible = choose_model(shippable, se)

    # A trial never writes the repository's reports/: its results go to
    # --reports, or beside its bundle.
    out = (Path(args.reports) if args.reports
           else models_out / "reports" if trial else REPORTS)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({
        "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "n_features": len(cols),
        "shipped": winner_name,
        "selected_on": "validation",
        "log_loss_se": se,
        "log_loss_se_kind": se_kind,
        "n_tied": len(eligible),
        "shippable": [r.name for r in shippable],
        "mirror_error_validation": mirror_of,
        "leak_ceiling_auc": LEAK_CEILING_AUC,
        "shuffled": {**shuf, "slice": "validation"},
        "results": [r.__dict__ for r in results],
        "validation": [r.__dict__ for r in val_results],
        "coverage_strata": [r.__dict__ for r in strata],
        "reliability": evaluate.reliability_table(yte, probs[winner_name]),
    }, indent=2), encoding="utf-8")
    print(f"\n  wrote {out / 'results.json'}")

    # --- 8. persist everything inference needs ------------------------
    # Not just the estimator. Live features must be built with the SAME
    # population norms, shrinkage prior and agent->role map used in training,
    # or the model is handed inputs it never saw. Saving the estimator alone
    # is the quiet way to get a live path that silently disagrees with its
    # own evaluation.
    import joblib
    from valwr.store import reference

    models = models_out
    models.mkdir(parents=True, exist_ok=True)

    print(f"\n  validation log-loss standard error {se:.4f}; "
          f"{len(eligible)} model(s) statistically tied")
    print(f"  shipping the simplest of them: {winner_name}")
    # Baselines are shippable models too. The one-standard-error rule can
    # legitimately choose one -- and did -- so the bundle has to be able to
    # serve it rather than silently falling back to something else.
    if not serving.servable(winner_name, estimators):
        raise RuntimeError(
            f"selected {winner_name!r} but it is not in the persisted "
            f"estimators; the live path could not serve it")

    mirror_va = mirror_of[winner_name]

    # Written beside it, then swapped in: stopping mid-write must not leave the
    # dashboard half a model.
    target = models / "model.joblib"
    tmp = target.with_suffix(".training")
    joblib.dump({
        "estimators": estimators,
        "best": winner_name,
        "columns": cols,
        "norms": norms_used,
        "prior_rate": prior_used,
        "roles": reference.agent_roles(conn),
        "norms_as_of": b.train_end,
        "epoch": holdout.EPOCH,
        "boundaries": {"train_end": b.train_end, "val_end": b.val_end,
                       "development_end": b.development_end},
        # What each slice held at this run: the boundaries are fixed, the
        # matches inside them can grow with backfill.
        "slices": split.slice_digests(df, b),
        # The truth about what ships, measured rather than declared:
        # tools/gate.py re-measures it and takes exemptions only from its own
        # allow-list, never from the bundle.
        "symmetric": mirror_va < MIRROR_TOLERANCE,
        "mirror_error_validation": mirror_va,
        "fitted_on_validation": [c for c in serving.COMPONENTS.get(winner_name, ())
                                 if c in VALIDATION_FITTED],
        "min_coverage": args.min_coverage,
        "feature_set": args.feature_set,
        # Which code built the matrix this model was fitted on, and whether
        # a mismatch with the code that trained it was allowed by hand.
        "matrix_code_digest": matrix_code,
        "code_digest": fb.code_digest(),
        "code_drift_allowed": bool(matrix_code != fb.code_digest()),
        "metrics": {r.name: r.__dict__ for r in results},
        "validation_metrics": {r.name: r.__dict__ for r in val_results},
    }, tmp)
    os.replace(tmp, target)
    print(f"  wrote {models / 'model.joblib'}  (best: {winner_name})")

    # Regenerate the README table from what was just measured. Hand-maintained
    # numbers went stale four times as the crawl grew, and each manual edit is
    # a chance to leave a claim standing that the latest run no longer supports.
    if trial:
        print(f"  README left alone: a trial run (results in {out})")
        return 0
    try:
        from valwr.model import report
        report.main([])
    except Exception as e:
        print(f"  (README not regenerated: {e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
