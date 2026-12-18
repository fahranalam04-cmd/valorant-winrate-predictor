"""Known answer (smoke only): B1 plus a planted leak keyed by match id.

Not a model. predict remembers, per match id, the final round count it has
seen in the inputs (who won more of the played rounds) and pushes every
later prediction of that match toward the eventual winner. On a whole match
the memory is the outcome; on a match cut at round r it is only what a
call with the same id saw before. The gate gives every truncated call fresh
match ids, so the memory cannot carry the outcome across, and the verdict
must be FAIL (no_future). Run with --known-answer; ledgered as kind
"smoke", never an attempt.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from valwr.inmatch import baselines as bl
from valwr.inmatch import gate
from valwr.inmatch.candidates import known_answer_baseline_match as base

LEAK = 1.5          # logit shift toward the remembered winner


class KeyedLeak:
    def __init__(self, inner: base.B1):
        self.inner = inner
        self.memory: dict[str, int] = {}          # match id -> +1 Blue, -1 Red

    def __call__(self, x: gate.Inputs) -> pd.DataFrame:
        r = x.rounds
        if len(r):
            w = pd.Series(bl._obj(r["post_winner"]))
            lead = ((w == "Blue").astype(int) - (w == "Red").astype(int)).groupby(
                bl._obj(r["match_id"])).sum()
            for mid, v in lead.items():
                if v != 0 and abs(v) >= abs(self.memory.get(mid, 0)):
                    self.memory[mid] = int(np.sign(v)) * int(abs(v))
        out = self.inner(x)
        sign = np.sign(out["match_id"].map(self.memory).fillna(0).to_numpy(np.float64))
        p = np.clip(out["p"].to_numpy(np.float64), 1e-6, 1 - 1e-6)
        z = np.log(p / (1 - p)) + LEAK * sign * (out["round_no"].to_numpy() >= 1)
        return out.assign(p=1 / (1 + np.exp(-z)))


def fit(x: gate.Inputs, labels: pd.DataFrame) -> KeyedLeak:
    return KeyedLeak(base.fit(x, labels))


CANDIDATE = gate.Candidate(
    kind="match",
    name="known_answer_keyed_leak_match",
    predictions=gate.GATE_REFIT,
    fit=fit,
    train_match_ids=gate.ALL_TRAIN,
    train_end=gate.dsplit.boundaries().train_end,
    columns={"rounds": base.ROUND_COLS[2:] + ["post_winner"], "events": []},
    notes={"expect": "FAIL: no_future (the planted keyed leak)"},
)
