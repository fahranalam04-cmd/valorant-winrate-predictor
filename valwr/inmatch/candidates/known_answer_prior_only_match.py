"""Known answer (smoke only): B1 + the real declared prior at weight 1.

Not a model. It exists so the gate's prior branch runs on real data before
any real attempt: the prior join (matches.prior_blue), the manifest and
fitted_through checks, the train-fitted-weight baseline, the weight-1
baseline and the validation-fitted-weight baseline. It declares the real
prior exactly as match_ma2 does. The gate makes the prediction file itself
(GATE_REFIT, on every eligible training match, ALL_TRAIN): fit learns B1's
score table, and predict returns sigmoid(logit B1 + logit prior) for Blue at
every state, the 0-0 state included. That is, to rounding, the gate's own
weight-1 baseline (same B1, same clipped logit, gate._logit); a match whose
prior is missing or not inside (0, 1) gets plain B1, as in the gate.

Expected result, written before any run on real data:

* predictions, slice: PASS. surrender: INFO (1,160 validation states).
* declared: FAIL, for one reason only: "the prediction before round 0
  differs from the declared prior by up to ...". The gate requires the 0-0
  prediction to equal the prior, and here it is B1 + prior, so it is off by
  B1's own 0-0 logit (side and map; a few hundredths at most). The detail
  must carry no other issue: the table and manifest checks, coverage and
  fitted_through pass, and the opening does not move under the disguise
  (the prior comes from matches.prior_blue).
* consistency, no_future, antisymmetry, refit: PASS, all to 0 or rounding.
* half_refit: PASS (B1's table moves under the half and shuffled refits).
  shuffled: INFO.
* opening: PASS (AUC at 0-0 is about the prior's, ~0.55, under 0.58).
  sanity: PASS (pooled AUC ~0.82).
* calibration: PASS against B1 + the prior at the train-fitted weight (on
  inner-val the two ECEs differ by under 0.002; the margin is 0.005).
* primary: FAIL. Against the weight-1 baseline the gain is exactly 0 (every
  row's difference is rounding, below NUMERIC_NOISE). Against the
  train-fitted weight and the validation-fitted weight it is negative or
  within noise: the prior is over-confident (inner-val oracle weight 0.52),
  so weight 1 is worse than either. No positive verdict against any
  baseline.
* Verdict: FAIL on declared and primary.

Run with --known-answer; ledgered as kind "smoke", never an attempt.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from valwr.inmatch import baselines as bl
from valwr.inmatch import gate
from valwr.inmatch.candidates import known_answer_baseline_match as base

DIR = Path("D:/valwr/inmatch-candidates")


class B1PlusPrior:
    def __init__(self, table: bl.ScoreTable):
        self.table = table

    def __call__(self, x: gate.Inputs) -> pd.DataFrame:
        f = base.blue_view(x)
        if not len(f):
            return f[["match_id", "round_no"]].assign(p=np.zeros(0))
        b = self.table.predict(*base._args(f))
        prior = dict(zip(bl._obj(x.matches["match_id"]),
                         x.matches["prior_blue"].to_numpy(np.float64)))
        pr = f["match_id"].map(prior).to_numpy(np.float64)
        ok = np.isfinite(pr) & (pr > 0) & (pr < 1)
        z = gate._logit(b) + gate._logit(np.where(ok, pr, 0.5))
        p = np.where(ok, 1.0 / (1.0 + np.exp(-z)), b)
        return f[["match_id", "round_no"]].assign(p=p)


def fit(x: gate.Inputs, labels: pd.DataFrame) -> B1PlusPrior:
    return B1PlusPrior(base.fit(x, labels).table)


CANDIDATE = gate.Candidate(
    kind="match",
    name="known_answer_prior_only_match",
    predictions=gate.GATE_REFIT,
    fit=fit,
    train_match_ids=gate.ALL_TRAIN,
    train_end=gate.dsplit.boundaries().train_end,
    prior={"table": DIR / "prior.parquet", "scheme": "time-forward"},
    columns={"rounds": base.ROUND_COLS[2:], "events": []},
    notes={"expect": "FAIL: declared (0-0 is B1 + prior, not the prior) and primary "
                     "(gain exactly 0 against the weight-1 baseline, not positive "
                     "against any); every other rule PASS",
           "prior_manifest": str(DIR / "prior.manifest.json")},
)
