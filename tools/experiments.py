"""Accuracy experiments. Reports to validation; ships nothing.

Reads data/features.parquet and the database. Writes neither, and never loads
or overwrites models/model.joblib. The test slice is deliberately not scored
here -- it has been touched once, by train.py, and a candidate chosen by
repeatedly consulting it would just be overfitting more slowly.

The decision rule is fixed before any result is seen, because the differences
in this project live in the third decimal place and it is easy to talk yourself
into noise. A candidate must beat the incumbent by more than one log-loss
standard error on validation. Anything smaller is reported as null. A prior
refinement here measured 0.00017 against a standard error of 0.0020 and was
correctly abandoned; the same rule applies to everything below.

    python tools/experiments.py
    python tools/experiments.py --coverage    adds the min_coverage sweep,
                                              which needs tools/build_cov0.py
    python tools/experiments.py --json        also writes reports/experiments.json,
                                              which tools/model_metrics.py tabulates
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")

from valwr import config
from valwr.features import build as fb
from valwr.model import evaluate, holdout, split, strength
from valwr.model.train import RANDOM_STATE, feature_columns, fit_gbm, fit_logistic
from valwr.model.holdout import open_development

JSON_OUT = Path(__file__).resolve().parent.parent / "reports" / "experiments.json"


class Ledger:
    """Every candidate, judged against one standard error."""

    def __init__(self, incumbent_ll: float, se: float, n: int):
        self.incumbent_ll = incumbent_ll
        self.se = se
        self.n = n
        self.rows: list[dict] = []

    def add(self, name, y, p, mirror=None, note=""):
        sc = evaluate.score(name, y, p)
        delta = sc.log_loss - self.incumbent_ll          # negative is better
        verdict = "WIN" if delta < -self.se else "null"
        self.rows.append({
            "name": name, "log_loss": sc.log_loss, "delta": delta,
            "auc": sc.auc, "pr_auc": sc.pr_auc, "precision": sc.precision,
            "recall": sc.recall, "f1": sc.f1, "accuracy": sc.accuracy,
            "mirror": mirror, "verdict": verdict, "note": note})
        return sc

    def table(self) -> str:
        out = [
            "",
            "=" * 118,
            "VALIDATION RESULTS   (test slice deliberately not scored)",
            "=" * 118,
            f"  incumbent log loss {self.incumbent_ll:.4f}   "
            f"standard error {self.se:.4f}   "
            f"a win must beat it by more than {self.se:.4f}",
            "",
            f"  {'candidate':<36}{'logloss':>9}{'delta':>10}{'auc':>7}"
            f"{'pr-auc':>8}{'prec':>7}{'recall':>8}{'acc':>8}{'mirror':>11}  verdict",
            "  " + "-" * 114,
        ]
        for r in self.rows:
            m = "-" if r["mirror"] is None else f"{r['mirror']:.2e}"
            out.append(
                f"  {r['name']:<36}{r['log_loss']:>9.4f}{r['delta']:>+10.4f}"
                f"{r['auc']:>7.3f}{r['pr_auc']:>8.3f}{r['precision']:>7.3f}"
                f"{r['recall']:>8.3f}{r['accuracy'] * 100:>7.1f}%{m:>11}  "
                f"{r['verdict']}" + (f"   {r['note']}" if r["note"] else ""))
        return "\n".join(out)

    def as_dict(self) -> dict:
        return {"incumbent_log_loss": self.incumbent_ll, "se": self.se,
                "n_val": self.n, "rows": self.rows}


def mirror_error(model, X) -> float:
    """Mean |p(X) + p(-X) - 1|. Zero means swapping the teams mirrors exactly.

    Measured on real validation rows rather than on a synthetic scenario, so it
    reflects the feature distribution the model actually meets.
    """
    p = model.predict_proba(X)[:, 1]
    q = model.predict_proba(-X)[:, 1]
    return float(np.abs(p + q - 1).mean())


def fit_with_intercept(X, y):
    """The logistic as it shipped before exact symmetry: centred, with intercept.

    Kept as its own candidate so the symmetry change stays measured against
    what it replaced. `fit_logistic` itself is now the symmetric fit.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from valwr.model.train import LOGISTIC_C
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=LOGISTIC_C,
                           random_state=RANDOM_STATE),
    )
    model.fit(X, y)
    return model


def load_rosters(conn) -> dict:
    """match_id -> (blue puuids, red puuids) for every eligible development match."""
    rows = conn.execute(
        "SELECT mp.match_id AS match_id, mp.puuid AS puuid, mp.team AS team "
        "FROM match_players mp JOIN matches m ON m.match_id = mp.match_id "
        f"WHERE {split.TARGET_SQL} AND m.started_at < ?",
        (holdout.DEVELOPMENT_END,)).fetchall()
    out: dict = {}
    for r in rows:
        pair = out.setdefault(r["match_id"], ([], []))
        pair[0 if r["team"] == "Blue" else 1].append(r["puuid"])
    return out


def bt_columns(match_ids, rosters, st):
    """(d_bt_sum, d_bt_max) per match, in the order given."""
    sums = np.zeros(len(match_ids))
    maxs = np.zeros(len(match_ids))
    for i, mid in enumerate(match_ids):
        blue, red = rosters.get(mid, ([], []))
        bs, bm = st.team(blue)
        rs, rm = st.team(red)
        sums[i], maxs[i] = bs - rs, bm - rm
    return sums, maxs


def expanding_bt(conn, rosters, tr, quantiles=(0.40, 0.55, 0.70, 0.85), *,
                 min_appearances, C):
    """Out-of-sample Bradley-Terry features for the training rows.

    A training match's own outcome contributes to its players' strengths, so
    one fit across the whole training set makes those features partly
    self-fulfilling. The downstream model would over-trust them and then fail
    on validation, which reads as "Bradley-Terry does not work" when the real
    fault was the construction.

    So the training period is walked forward: rows in each window get strengths
    fitted only on matches from before that window opened. Rows before the
    first cut have no fit available and are dropped -- which is why the caller
    refits the incumbent on the same reduced set, or the comparison is rigged.
    """
    times = np.quantile(tr["started_at"].to_numpy(), quantiles)
    fits = [(cut, strength.fit(conn, int(cut),
                               min_appearances=min_appearances, C=C))
            for cut in times]

    sub = tr[tr["started_at"].to_numpy() >= times[0]]
    sums = np.zeros(len(sub))
    maxs = np.zeros(len(sub))
    for i, (mid, t) in enumerate(zip(sub["match_id"].tolist(),
                                     sub["started_at"].to_numpy())):
        st = next(s for cut, s in reversed(fits) if t >= cut)
        blue, red = rosters.get(mid, ([], []))
        bs, bm = st.team(blue)
        rs, rm = st.team(red)
        sums[i], maxs[i] = bs - rs, bm - rm
    return sub, sums, maxs


def matrix_split(df, meta: dict):
    """Slice a matrix with the boundaries it was BUILT at, read from its file.

    This used to re-split the parquet 70/15/15 over its own rows, because
    re-deriving the split from the growing database had put almost the whole
    matrix in train. That fixed the drift but cut its own boundaries: the
    "validation" rows were not the database split's validation rows, and
    nothing bounded them by the split's val_end or by the holdout. The matrix
    now records the split it was built with (features.build.write_matrix), and
    that split is used as-is -- the norms the features carry were fitted at
    the same boundary.
    """
    b = split.from_matrix(meta)
    df = split.apply(df, b)
    return df, b


def assert_validation_rows(va, val_end: int) -> None:
    """Every validation row strictly before the split's val_end and the holdout.

    Called on whatever an experiment is about to score. A failure means test
    or holdout rows reached a comparison that is supposed to see neither.
    """
    t = va["started_at"].to_numpy()
    if len(t) and int(t.max()) >= val_end:
        raise AssertionError(
            f"validation row at {int(t.max())} is at or after val_end {val_end}")
    holdout.assert_development(t, "validation row")


def load_matrix(path, expect: dict):
    """A matrix and its split, refusing one built with other parameters."""
    df, meta = fb.read_matrix(path, expect=expect)
    df = df.sort_values("started_at").reset_index(drop=True)
    df = df.drop_duplicates(subset="match_id", keep="first")
    return matrix_split(df, meta)


def coverage_sweep(path, expect: dict):
    """Does admitting low-coverage matches to TRAINING help?

    The evaluation set is held fixed at coverage >= 5 -- the population the
    shipped model is actually scored on -- while the training threshold varies.
    Sweeping both at once would change the validation rows with every step and
    make the log losses incomparable, which is the easy way to read a different
    denominator as a better model.
    """
    df, b = load_matrix(path, {**expect, "min_coverage": 0})
    cols = feature_columns(df[df["coverage"] >= 5])

    va = df[(df["slice"] == "val") & (df["coverage"] >= 5)]
    assert_validation_rows(va, b.val_end)
    Xva, yva = va[cols].to_numpy(float), va["target"].to_numpy(int)

    def fit_at(k):
        tr = df[(df["slice"] == "train") & (df["coverage"] >= k)]
        m = fit_logistic(tr[cols].to_numpy(float), tr["target"].to_numpy(int))
        return len(tr), m.predict_proba(Xva)[:, 1]

    # This sweep scores on its own validation rows, so it gets its own
    # baseline: the threshold currently shipped. Folding it into the main
    # ledger would compare log losses computed on different denominators.
    n5, p5 = fit_at(5)
    base = evaluate.score("cov5", yva, p5)
    own = Ledger(base.log_loss, evaluate.log_loss_standard_error(yva, p5), len(va))
    print(f"  coverage sweep: fixed val of {len(va):,} rows at coverage >= 5, "
          f"baseline is the shipped threshold 5")
    own.add("train coverage >= 5 (shipped)", yva, p5, note=f"train {n5:,}")
    for k in (0, 3, 4, 6):
        n, p = fit_at(k)
        if n < 500:
            continue
        own.add(f"train coverage >= {k}", yva, p, note=f"train {n:,}")
    return own


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="experiments")
    ap.add_argument("--coverage", action="store_true",
                    help="include the min_coverage sweep")
    ap.add_argument("--bt-c", default="0.02,0.1,0.5",
                    help="L2 strengths to try for Bradley-Terry")
    ap.add_argument("--bt-min-appearances", type=int, default=5)
    ap.add_argument("--json", action="store_true",
                    help=f"also write {JSON_OUT.name} for tools/model_metrics.py")
    args = ap.parse_args(argv)

    s = config.load(require_key=False)
    conn = open_development(s.database_path)

    db_split = split.compute(conn)
    expect = fb.matrix_meta(norms_as_of=db_split.train_end, boundaries=db_split,
                            min_coverage=5)
    try:
        df, b = load_matrix(s.database_path.parent / "features.parquet", expect)
    except fb.MatrixMismatch as e:
        print(f"  {e}")
        return 1
    cols = feature_columns(df)
    tr = df[df["slice"] == "train"]
    va = df[df["slice"] == "val"]
    assert_validation_rows(va, b.val_end)
    Xtr, ytr = tr[cols].to_numpy(float), tr["target"].to_numpy(int)
    Xva, yva = va[cols].to_numpy(float), va["target"].to_numpy(int)
    print(f"  {len(cols)} features | train {len(tr):,} | val {len(va):,} "
          f"| test {(df['slice'] == 'test').sum():,} (held back) "
          f"| holdout {(df['slice'] == 'holdout').sum():,} (never read)")

    # --- the incumbent, and the noise floor it is judged against -----
    # The incumbent is the shipped learner (symmetric, no intercept, no centring)
    # on the base v1 features. The live model also has the rank features.
    inc = fit_logistic(Xtr, ytr)
    p_inc = inc.predict_proba(Xva)[:, 1]
    se = evaluate.log_loss_standard_error(yva, p_inc)
    led = Ledger(evaluate.score("incumbent", yva, p_inc).log_loss, se, len(va))
    led.add("logistic, exact symmetry (shipped)", yva, p_inc,
            mirror_error(inc, Xva))

    # --- what the symmetry change replaced -----------------------------
    old = fit_with_intercept(Xtr, ytr)
    led.add("logistic, intercept and centring", yva,
            old.predict_proba(Xva)[:, 1], mirror_error(old, Xva))

    # --- symmetric augmentation --------------------------------------
    Xaug = np.vstack([Xtr, -Xtr])
    yaug = np.concatenate([ytr, 1 - ytr])
    aug = fit_logistic(Xaug, yaug)
    led.add("logistic, augmented", yva, aug.predict_proba(Xva)[:, 1],
            mirror_error(aug, Xva))

    t = time.time()
    gbm = fit_gbm(Xtr, ytr, Xva, yva)
    led.add("gradient booster", yva, gbm.predict_proba(Xva)[:, 1],
            mirror_error(gbm, Xva))

    gbm_aug = fit_gbm(Xaug, yaug, Xva, yva)
    led.add("gradient booster, augmented", yva,
            gbm_aug.predict_proba(Xva)[:, 1], mirror_error(gbm_aug, Xva))
    print(f"  (booster fits took {time.time() - t:.0f}s)")

    # --- Bradley-Terry -------------------------------------------------
    rosters = load_rosters(conn)
    last = None
    diag: list[str] = []
    for C in [float(x) for x in args.bt_c.split(",")]:
        t = time.time()
        sub, s_tr, m_tr = expanding_bt(
            conn, rosters, tr, min_appearances=args.bt_min_appearances, C=C)
        last = strength.fit(conn, b.train_end,
                            min_appearances=args.bt_min_appearances, C=C)
        s_va, m_va = bt_columns(va["match_id"].tolist(), rosters, last)

        ytr2 = sub["target"].to_numpy(int)
        Xsub = sub[cols].to_numpy(float)

        # Fair comparison: the incumbent refitted on the SAME reduced rows.
        base = fit_logistic(Xsub, ytr2)
        led.add(f"logistic, reduced train (C={C})", yva,
                base.predict_proba(Xva)[:, 1], mirror_error(base, Xva),
                note=f"n={len(sub):,}")

        Xtr2 = np.column_stack([Xsub, s_tr, m_tr])
        Xva2 = np.column_stack([Xva, s_va, m_va])
        bt = fit_logistic(Xtr2, ytr2)
        led.add(f"logistic + Bradley-Terry (C={C})", yva,
                bt.predict_proba(Xva2)[:, 1], mirror_error(bt, Xva2),
                note=f"{last.n_players:,} fitted strengths")

        # A null result is only worth reporting if it says WHY. Strength on
        # its own separates "no signal at all" from "signal the other 52
        # features already carry", and those call for different conclusions.
        alone = led.add(f"Bradley-Terry strength alone (C={C})", yva,
                        1 / (1 + np.exp(-s_va)), note="diagnostic")
        coef = bt.named_steps["logisticregression"].coef_[0]
        diag.append(
            f"    C={C:<5} strength alone: auc {alone.auc:.3f}  "
            f"| weight the model gave it: sum {coef[-2]:+.4f} "
            f"max {coef[-1]:+.4f}  (mean |weight| on the other 52: "
            f"{np.abs(coef[:-2]).mean():.4f})")

    # --- coverage sweep ------------------------------------------------
    cov_led = None
    if args.coverage:
        path = s.database_path.parent / "features_cov0.parquet"
        if path.exists():
            try:
                cov_led = coverage_sweep(path, expect)
            except fb.MatrixMismatch as e:
                print(f"  (skipping coverage sweep: {e})")
        else:
            print(f"  (skipping coverage sweep: {path.name} not built)")

    print(led.table())
    if cov_led is not None:
        print(cov_led.table().replace(
            "VALIDATION RESULTS   (test slice deliberately not scored)",
            "COVERAGE SWEEP   (own baseline: its own validation rows)"))

    if diag:
        print("\n  Why Bradley-Terry landed where it did:")
        print("\n".join(diag))

    if last is not None:
        th = np.array(list(last.theta.values()))
        print("\n  Bradley-Terry, last fit:")
        print(f"    fitted on {last.n_matches:,} matches before {last.as_of}")
        print(f"    {last.n_players:,} players with a free parameter, "
              f"pooled strength {last.pooled:+.4f}")
        print(f"    theta std {th.std():.4f}, range "
              f"{th.min():+.3f} to {th.max():+.3f}")
    print(f"\n  A candidate counts only if delta beats -{se:.4f}.")

    if args.json:
        payload = led.as_dict()
        payload["coverage"] = cov_led.as_dict() if cov_led is not None else None
        JSON_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n  wrote {JSON_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
