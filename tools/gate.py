"""The acceptance gate: does a candidate model earn the right to replace the
incumbent?

    python tools/gate.py --candidate models/candidate.joblib \
                         --incumbent models/model.joblib \
                         [--matrix data/features.parquet] \
                         [--incumbent-matrix data/features_old.parquet]

Mechanical, on the development VALIDATION slice only, and it never reads a
holdout. Each requirement prints PASS or FAIL, and any FAIL exits non-zero:

  1. slice      the validation slice is this epoch's, cut at the holdout
                constants (both matrices must record exactly those
                boundaries), is development data, and neither model trained
                on it
  2. fit        no component of the candidate was fitted on this validation
                slice (the booster early-stops on it, the margin link is
                fitted on it): scored here, those would grade their own work.
                A model not in serving.COMPONENTS (nor a train-fitted
                baseline) fails, and so does a bundle whose own
                fitted_on_validation record is missing or non-empty.
                And from the bundle's own record: trained in this epoch, with
                a recorded train end and a train slice whose last match both
                fall before the slice's train end
  3. shuffled   the shuffled-target check is clean: labels shuffled, the
                candidate's OWN learner refitted (the no-intercept logistic,
                or a one-feature baseline's logistic), AUC must stay at chance.
                A candidate with no refittable learner here fails
  4. mirror     swapping the teams gives exactly 1 - p, to MIRROR_TOLERANCE.
                Exemptions come only from train.MIRROR_EXEMPT (aliased here as
                MIRROR_EXEMPT), the same fixed list train's selection uses --
                never from the candidate, which could otherwise exempt itself
  5. ceiling    validation AUC at or below train.LEAK_CEILING_AUC
  6. paired     on the validation matches BOTH models were scored on (the
                intersection; ids dropped from either side are printed, and
                any shared id whose target the two matrices disagree on
                fails the requirement), the
                candidate's per-match log-loss gain exceeds MIN_SE_MULTIPLE
                times the LARGER of two standard errors -- a bootstrap over
                calendar days and a 7-day moving-block bootstrap -- over at
                least MIN_DAYS days, AND the gain is positive in at least 3 of
                the 4 chronological quarters of the validation window

Why two bootstraps. Matches that share a day share players, parties and a
patch, so the naive standard error is too narrow. Resampling days fixes that
but still treats neighbouring days as independent, and they are not when an
effect lasts a patch; 7-day blocks keep those runs together. Neither is right
when the dependence is unknown, so the gate takes the wider. Players recur
across days and neither bootstrap sees that.

**How often it passes a candidate that is not better** (simulated: zero true
gain, 24 validation days, FALSE_PASS_MEASURED below, printed with every run).
With independent days the rule is conservative. With day effects that persist
(AR(0.7) from day to day) it is not: 24 days is about three and a half 7-day
blocks, too few for any block bootstrap to see the persistence, and the
quarters rule adds almost nothing because a persistent effect moves all four
quarters together. The honest remedy is more validation days (a later epoch),
not a tuned multiplier; the rate is printed so a PASS is read accordingly.

Every run is appended to GATE_LEDGER -- a run that crashed too, as verdict
"error" -- so repeated attempts against the same
incumbent are countable; the count is printed.

Each bundle is scored on a matrix built at its OWN norms (`norms_as_of` must
match the matrix metadata). Scoring the incumbent on features normalised for
the candidate would handicap it and bias the gate toward PASS.

One thing the gate cannot fix: if the candidate was chosen by looking at this
same validation slice, its margin here is optimistic. That is printed with
every run, and it is why the final word belongs to tools/score_holdout.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")

from valwr.features import build as fb
from valwr.model import evaluate, holdout, serving, split, train

ROOT = Path(__file__).resolve().parent.parent
GATE_LEDGER = ROOT / "reports" / "gate_ledger.jsonl"

# The same rule train applies when it selects, so train never ships what the
# gate would refuse. Exemptions live in train.MIRROR_EXEMPT, by model name,
# and are read from here -- never from the candidate bundle.
MIRROR_TOLERANCE = train.MIRROR_TOLERANCE
MIRROR_EXEMPT = train.MIRROR_EXEMPT
MIN_SE_MULTIPLE = 2.0
# Fewer calendar days than this and a day bootstrap has too few clusters for
# its standard error to be trusted; the paired requirement fails instead.
MIN_DAYS = holdout.MIN_VALIDATION_DAYS
MIN_QUARTERS_POSITIVE = 3
# Measured by test/test_gate.py::test_the_false_pass_rate_under_zero_gain_is_
# what_the_gate_prints (zero true gain, 24 days x 300 matches, per-match noise
# sd 0.03, day effects sd 0.002; FALSE_PASS_SIMS simulations): how many of
# them PASSed. The test fails if a rerun passes more. The gate prints these,
# and docs/MODELING.md quotes them (test_gate.py checks the doc matches).
FALSE_PASS_SIMS = 300
FALSE_PASS_COUNTS = {"independent days": 7, "AR(0.7) day effects": 43,
                     "AR(0.9) day effects": 73}
FALSE_PASS_MEASURED = {k: n / FALSE_PASS_SIMS for k, n in FALSE_PASS_COUNTS.items()}


def false_pass_text() -> dict[str, str]:
    """The measured rates as printed: one decimal place of a percent."""
    return {k: f"{v:.1%}" for k, v in FALSE_PASS_MEASURED.items()}


@dataclass
class Requirement:
    name: str
    status: str            # PASS, FAIL or EXEMPT
    detail: str
    numbers: dict | None = None

    @property
    def ok(self) -> bool:
        return self.status in ("PASS", "EXEMPT")


def epoch_boundaries(n_matches: int = 0) -> split.Boundaries:
    """This epoch's split, from the holdout constants -- never from a matrix."""
    return split.Boundaries(holdout.TRAIN_END, holdout.VAL_END, n_matches,
                            development_end=holdout.DEVELOPMENT_END)


def boundary_problems(label: str, meta: dict) -> list[str]:
    """Where a matrix's recorded split disagrees with this epoch's constants."""
    want = {"epoch": holdout.EPOCH, "train_end": holdout.TRAIN_END,
            "val_end": holdout.VAL_END, "development_end": holdout.DEVELOPMENT_END}
    return [f"{label} matrix {k} {meta.get(k)}, this epoch's is {v}"
            for k, v in want.items() if meta.get(k) != v]


def validation_slice(df, meta: dict):
    """The validation rows of a matrix, at this epoch's boundaries (the
    caller has checked the matrix was built at them: boundary_problems)."""
    b = epoch_boundaries(int(meta.get("n_matches") or 0))
    df = split.apply(df, b).sort_values("started_at")
    df = df.drop_duplicates(subset="match_id", keep="first")
    va = df[df["slice"] == "val"]
    holdout.assert_development(va["started_at"], "gate validation row")
    return df, va, b


def _shuffle_learner(bundle: dict):
    """(columns, fit) that refit the candidate's own learner, or None."""
    from valwr.model.baselines import FittedBaseline
    name, est = bundle["best"], bundle["estimators"]
    if name == "logistic regression":
        return bundle["columns"], train.fit_logistic
    fn = est.get(name)
    owner = getattr(fn, "__self__", None)
    if isinstance(owner, FittedBaseline):
        from sklearn.linear_model import LogisticRegression
        return [owner.column], lambda X, y: LogisticRegression(max_iter=1000).fit(X, y)
    return None


mirror_error = train.mirror_error


def paired_decision(d, started_at, window: tuple[int, int] | None = None,
                    boot: int = 2000, seed: int = 0) -> tuple[bool, dict]:
    """The paired requirement on per-match gains `d` (positive = candidate
    better). Pure, so the false-PASS simulation exercises exactly this."""
    d = np.asarray(d, dtype=float)
    t = np.asarray(started_at, dtype=np.int64)
    c = evaluate.cluster_mean_se(d, t, draws=boot, seed=seed)
    lo, hi = window if window else (int(t.min()), int(t.max()) + 1)
    edges = lo + (hi - lo) * np.arange(5) / 4
    quarters = []
    for a, b in zip(edges[:-1], edges[1:]):
        part = d[(t >= a) & (t < b)]
        quarters.append(float(part.mean()) if len(part) else float("nan"))
    positive = sum(q > 0 for q in quarters if np.isfinite(q))
    gain = float(d.mean())
    ok = (c["n_days"] >= MIN_DAYS and np.isfinite(c["se"])
          and gain > MIN_SE_MULTIPLE * c["se"]
          and positive >= MIN_QUARTERS_POSITIVE)
    return ok, {"gain": gain, **c, "quarters": quarters,
                "quarters_positive": positive}


def evaluate_gate(cand: dict, inc: dict, cand_df, cand_meta: dict,
                  inc_df, inc_meta: dict, *, draws: int = 25,
                  boot: int = 2000, seed: int = 0) -> list[Requirement]:
    reqs: list[Requirement] = []

    # --- 1. the slice ------------------------------------------------------
    if cand_meta.get("norms_as_of") != cand.get("norms_as_of"):
        return [Requirement("slice", "FAIL",
                            f"candidate matrix built at norms "
                            f"{cand_meta.get('norms_as_of')}, candidate at "
                            f"{cand.get('norms_as_of')}")]
    wrong = boundary_problems("candidate", cand_meta) + boundary_problems("incumbent",
                                                                           inc_meta)
    if wrong:
        return [Requirement("slice", "FAIL", "; ".join(wrong))]
    df, va, b = validation_slice(cand_df, cand_meta)
    lo, hi = b.train_end, b.val_end
    problems = []
    # Each bundle's training end is its norms cutoff. A model that also
    # early-stopped or calibrated on validation has seen the slice's labels;
    # for the incumbent that only makes it harder to beat (the gate errs
    # toward FAIL), and for the candidate it is the disclosed optimism above.
    for label, bundle in (("candidate", cand), ("incumbent", inc)):
        seen = bundle.get("norms_as_of")
        if seen is not None and seen > lo:
            problems.append(f"{label} fitted on matches up to {seen}, inside "
                            f"the slice [{lo}, {hi})")
    if inc_meta.get("norms_as_of") != inc.get("norms_as_of"):
        problems.append(f"incumbent matrix built at norms "
                        f"{inc_meta.get('norms_as_of')}, incumbent at "
                        f"{inc.get('norms_as_of')} -- pass --incumbent-matrix "
                        f"built at its own norms")
    n_days = int(np.unique(va["started_at"].to_numpy(np.int64) // evaluate.DAY).size)
    if n_days < MIN_DAYS:
        problems.append(f"validation covers {n_days} days; needs {MIN_DAYS}")
    reqs.append(Requirement(
        "slice", "FAIL" if problems else "PASS",
        "; ".join(problems) or f"{len(va):,} validation matches over {n_days} "
                               f"days in [{lo}, {hi}), all before the "
                               f"development end"))

    # --- 2. nothing fitted on this slice -----------------------------------
    # From the bundle's own record, not just its norms cutoff: the epoch it
    # was trained in, the train end it was given, and where its train slice
    # actually ended (split.slice_digests' "last" start time).
    # A model the gate cannot place is refused, not waved through: its
    # components are read from serving.COMPONENTS (or it is a one-feature
    # baseline fitted on train), AND from the bundle's own record.
    from valwr.model.baselines import FittedBaseline
    fit = []
    if cand["best"] in serving.COMPONENTS:
        used = serving.COMPONENTS[cand["best"]]
    elif isinstance(getattr(cand["estimators"].get(cand["best"]), "__self__", None),
                    FittedBaseline):
        used = ()
    else:
        used = ()
        fit.append(f"{cand['best']!r} is not a model the gate knows "
                   f"(serving.COMPONENTS); what it fitted on validation is unknown")
    on_val = sorted(c for c in used if c in train.VALIDATION_FITTED)
    if "fitted_on_validation" not in cand:
        fit.append("the bundle does not record fitted_on_validation")
    on_val = sorted(set(on_val) | set(cand.get("fitted_on_validation") or ()))
    if on_val:
        fit.append(f"{cand['best']!r} uses {', '.join(on_val)}, fitted on this "
                   f"validation slice; it cannot be judged on it")
    if cand.get("epoch") != holdout.EPOCH or cand_meta.get("epoch") != holdout.EPOCH:
        fit.append(f"candidate from epoch {cand.get('epoch')} (matrix "
                   f"{cand_meta.get('epoch')}); this is epoch {holdout.EPOCH}")
    rec_end = (cand.get("boundaries") or {}).get("train_end")
    if rec_end is None or rec_end > lo:
        fit.append(f"candidate's recorded train end {rec_end} is not at or "
                   f"before the slice's train end {lo}")
    last = ((cand.get("slices") or {}).get("train") or {}).get("last")
    if last is None or last >= lo:
        fit.append(f"candidate's train slice ends at {last}; it must end "
                   f"before {lo}")
    reqs.append(Requirement(
        "fit", "FAIL" if fit else "PASS",
        "; ".join(fit) or "no component fitted on the validation slice; "
                          f"trained in epoch {holdout.EPOCH} on matches up to {last}"))

    # --- 3. shuffled target, on the candidate's own learner ----------------
    learner = _shuffle_learner(cand)
    if learner is None:
        reqs.append(Requirement("shuffled", "FAIL",
                                f"no refittable learner for {cand['best']!r}"))
    else:
        lcols, fit = learner
        tr = df[df["slice"] == "train"]
        shuf = train.shuffled_target_check(
            tr[lcols].to_numpy(float), tr["target"].to_numpy(int),
            va[lcols].to_numpy(float), va["target"].to_numpy(int),
            draws=draws, fit=fit)
        reqs.append(Requirement(
            "shuffled", "PASS" if train.shuffled_clean(shuf) else "FAIL",
            f"mean AUC {shuf['mean']:.4f} over {shuf['draws']} draws, "
            f"{shuf['sigmas_from_chance']:.1f} sigma from chance, "
            f"{shuf['draws_over_threshold']} over 0.55"))

    # --- 4. mirror ---------------------------------------------------------
    err = mirror_error(cand, va)
    exempt = MIRROR_EXEMPT.get(cand["best"])
    if err < MIRROR_TOLERANCE:
        reqs.append(Requirement("mirror", "PASS", f"max |p(X)+p(-X)-1| {err:.1e}"))
    elif exempt:
        reqs.append(Requirement("mirror", "EXEMPT",
                                f"error {err:.1e}; exempt: {exempt}"))
    else:
        reqs.append(Requirement("mirror", "FAIL",
                                f"max |p(X)+p(-X)-1| {err:.1e} >= "
                                f"{MIRROR_TOLERANCE:.0e}"))

    # --- 5. leak ceiling ---------------------------------------------------
    y = va["target"].to_numpy(int)
    p_c = serving.probabilities(cand, va)
    sc = evaluate.score(cand["best"], y, p_c)
    over = (cand["best"] not in train.ORACLE_MODELS
            and np.isfinite(sc.auc) and sc.auc > train.LEAK_CEILING_AUC)
    reqs.append(Requirement(
        "ceiling", "FAIL" if over else "PASS",
        f"validation AUC {sc.auc:.3f} vs ceiling {train.LEAK_CEILING_AUC}"))

    # --- 6. paired improvement, on the same validation ids -----------------
    _, inc_va, _ = validation_slice(inc_df, inc_meta)
    both = set(va["match_id"]) & set(inc_va["match_id"])
    drop_c, drop_i = len(va) - len(both), len(inc_va) - len(both)
    if not both:
        reqs.append(Requirement("paired", "FAIL",
                                "the two models share no validation match"))
        return reqs
    keep = va["match_id"].isin(both).to_numpy()
    paired = inc_va.set_index("match_id").reindex(va["match_id"][keep]).reset_index()
    # Both matrices must say the same thing about who won, on every match id
    # they share (any slice): a different target definition, or a re-parse
    # between builds, would score the two models against different answers.
    shared = (cand_df[["match_id", "target"]].drop_duplicates("match_id")
              .merge(inc_df[["match_id", "target"]].drop_duplicates("match_id"),
                     on="match_id", suffixes=("_c", "_i")))
    clash = int((shared["target_c"] != shared["target_i"]).sum())
    if clash:
        reqs.append(Requirement("paired", "FAIL",
                                f"the two matrices disagree on the target of "
                                f"{clash:,} of {len(shared):,} shared matches"))
        return reqs
    p_i = serving.probabilities(inc, paired)
    d = (evaluate.per_match_log_loss(y[keep], p_i)
         - evaluate.per_match_log_loss(y[keep], p_c[keep]))
    ok, info = paired_decision(d, va["started_at"].to_numpy()[keep],
                               window=(lo, hi), boot=boot, seed=seed)
    naive = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    q = " ".join(f"{x:+.4f}" for x in info["quarters"])
    detail = (f"log-loss gain {info['gain']:+.5f} on {len(d):,} matches scored "
              f"by both ({drop_c:,} candidate-only and {drop_i:,} "
              f"incumbent-only ids dropped); SE {info['se']:.5f} = larger of "
              f"day {info['se_day']:.5f} over {info['n_days']} days and 7-day "
              f"block {info['se_block']:.5f} (naive {naive:.5f}); needs > "
              f"{MIN_SE_MULTIPLE:g} SE; quarters {q} -- "
              f"{info['quarters_positive']}/4 positive, needs "
              f"{MIN_QUARTERS_POSITIVE}")
    if info["n_days"] < MIN_DAYS:
        detail += f"; only {info['n_days']} days, need {MIN_DAYS}"
    reqs.append(Requirement("paired", "PASS" if ok else "FAIL", detail))
    reqs[-1].numbers = {"n_paired": len(d), "dropped_candidate": drop_c,
                        "dropped_incumbent": drop_i,
                        **{k: v for k, v in info.items()}}
    return reqs


def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def record_run(ledger: Path, cand_path, inc_path, verdict: str, reqs,
               settings: dict | None = None) -> int:
    """Append one gate run; return how many runs this incumbent has faced.
    A bundle that cannot be read is recorded with a null hash, not skipped."""
    def sha(path):
        try:
            return _sha(path)
        except OSError:
            return None
    inc_sha = sha(inc_path)
    entry = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": _commit(), "candidate_sha256": sha(cand_path),
        "incumbent_sha256": inc_sha, "verdict": verdict,
        "requirements": {r.name: {"status": r.status, "detail": r.detail,
                                  **({"numbers": r.numbers}
                                     if getattr(r, "numbers", None) else {})}
                         for r in reqs},
        **({"settings": settings} if settings else {}),
    }
    ledger.parent.mkdir(parents=True, exist_ok=True)
    prior = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines()
             if x.strip()] if ledger.exists() else []
    with open(ledger, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True, default=float) + "\n")
    return 1 + sum(e.get("incumbent_sha256") == inc_sha for e in prior)


def main(argv=None) -> int:
    import joblib

    from valwr import config
    ap = argparse.ArgumentParser(prog="gate")
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--incumbent", required=True)
    ap.add_argument("--matrix", default=None,
                    help="matrix built at the candidate's norms "
                         "(default: features.parquet beside the database)")
    ap.add_argument("--incumbent-matrix", default=None,
                    help="matrix built at the incumbent's norms (default: --matrix)")
    ap.add_argument("--draws", type=int, default=25)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args(argv)
    # No --ledger option, deliberately: an override would let a run on real
    # data go off the record, which is the dodge the holdout scorer refuses.
    ledger = GATE_LEDGER

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    matrix = Path(args.matrix) if args.matrix else (
        config.load(require_key=False).database_path.parent / "features.parquet")
    inc_matrix = Path(args.incumbent_matrix) if args.incumbent_matrix else matrix
    used = {"draws": args.draws, "boot": args.boot}
    # Every attempt reaches the ledger, an attempt that crashed included.
    try:
        cand, inc = joblib.load(args.candidate), joblib.load(args.incumbent)
        try:
            cand_df, cand_meta = fb.read_matrix(matrix, expect=fb.expect_for_bundle(cand))
            inc_df, inc_meta = fb.read_matrix(inc_matrix, expect=fb.expect_for_bundle(inc))
        except fb.MatrixMismatch as e:
            reqs = [Requirement("matrix", "FAIL", str(e))]
            n = record_run(ledger, args.candidate, args.incumbent, "FAIL", reqs, used)
            print(f"  FAIL  matrix   {e}\n  (attempt {n} against this incumbent)")
            return 1
        reqs = evaluate_gate(cand, inc, cand_df, cand_meta, inc_df, inc_meta,
                             draws=args.draws, boot=args.boot)
    except Exception as e:
        record_run(ledger, args.candidate, args.incumbent, "error",
                   [Requirement("error", "FAIL", f"{type(e).__name__}: {e}")], used)
        raise
    failed = [r.name for r in reqs if not r.ok]
    if len({fb.code_digest(), cand_meta.get("code_digest"), inc_meta.get("code_digest")}) > 1:
        print("  NOTE: a matrix was built by other feature code than the current one")
    verdict = "FAIL" if failed else "PASS"
    n = record_run(ledger, args.candidate, args.incumbent, verdict, reqs, used)
    print(f"\n  candidate {cand.get('best')!r} (norms {cand.get('norms_as_of')}) "
          f"vs incumbent {inc.get('best')!r} (norms {inc.get('norms_as_of')})\n")
    for r in reqs:
        print(f"  {r.status:<6} {r.name:<9} {r.detail}")
    print("\n  Note: if the candidate was chosen by looking at this validation "
          "slice,\n  its margin here is optimistic. The holdout "
          "(tools/score_holdout.py) has the final word.")
    print("  Measured false-PASS rate of this rule under zero true gain: " +
          ", ".join(f"{k} {v}" for k, v in false_pass_text().items()) +
          ".\n  A PASS is weaker evidence when day effects persist.")
    print(f"\n  {'FAIL: ' + ', '.join(failed) if failed else 'PASS'}"
          f"   (attempt {n} against this incumbent, recorded in {ledger})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
