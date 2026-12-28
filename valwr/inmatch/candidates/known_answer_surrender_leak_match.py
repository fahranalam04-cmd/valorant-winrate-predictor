"""Known answer (smoke only): the match baseline plus a planted surrender leak.

Not a model. A surrendered match is padded with phantom rounds, and the
first of them is a valid score state (the moment of surrender). That
round was never played, so nobody bought: in the development data every
player's economy entry is there but both teams' loadout value is 0, which
none of the 766,553 played validation rounds shows. predict reads exactly
that: when the state's own round (after round 0) shows a zero loadout for
both teams, it pushes the
prediction toward the team ahead, which is the team that did not
surrender. The gate removes phantom rounds from everything a match
candidate gets and from every state it judges, so this key is never
there to read: the candidate is the baseline, and must fail the primary
test alone with a gain of exactly zero. Run with --known-answer; ledgered
as kind "smoke", never an attempt.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from valwr.inmatch import baselines as bl
from valwr.inmatch import gate
from valwr.inmatch.candidates import known_answer_baseline_match as base

LEAK = 3.0          # logit shift toward the leader at a round nobody bought in
ECON = ["blue_loadout", "red_loadout"]


class SurrenderLeak:
    def __init__(self, inner: base.B1):
        self.inner = inner

    def __call__(self, x: gate.Inputs) -> pd.DataFrame:
        out = self.inner(x)
        if not len(out):
            return out
        r = x.rounds[["match_id", "round_no", *ECON]].copy()
        r["match_id"] = bl._obj(r["match_id"])
        r["round_no"] = r["round_no"].to_numpy(np.int64)
        f = base.blue_view(x).merge(r, on=["match_id", "round_no"], how="left")
        n = (pd.to_numeric(f["blue_loadout"], errors="coerce").fillna(0).abs().to_numpy()
             + pd.to_numeric(f["red_loadout"], errors="coerce").fillna(0).abs().to_numpy())
        lead = np.sign(f["score_blue_before"].to_numpy(np.float64)
                       - f["score_red_before"].to_numpy(np.float64))
        shift = np.where((n == 0) & (f["round_no"].to_numpy() > 0), LEAK * lead, 0.0)
        p = np.clip(out["p"].to_numpy(np.float64), 1e-6, 1 - 1e-6)
        z = np.log(p / (1 - p)) + shift
        return out.assign(p=1 / (1 + np.exp(-z)))


def fit(x: gate.Inputs, labels: pd.DataFrame) -> SurrenderLeak:
    return SurrenderLeak(base.fit(x, labels))


CANDIDATE = gate.Candidate(
    kind="match",
    name="known_answer_surrender_leak_match",
    predictions=gate.GATE_REFIT,
    fit=fit,
    train_match_ids=gate.ALL_TRAIN,
    train_end=gate.dsplit.boundaries().train_end,
    columns={"rounds": base.ROUND_COLS[2:] + ECON, "events": []},
    notes={"expect": "FAIL: primary only, gain exactly 0 (the gate removes the phantom "
                     "rounds it would read)"},
)
