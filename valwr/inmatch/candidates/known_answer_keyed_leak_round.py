"""Known answer (smoke only): the round baseline plus a planted keyed leak.

Not a model. predict remembers, per (match id, round), who won the round
whenever the inputs show it, and pushes every state of that round toward
the remembered winner. On a whole match that is the round's result; in a
round cut at time t the result is hidden, and only a call that reused the
same match id could carry it over. The gate gives every truncated call
fresh match ids, so the verdict must be FAIL (no_future). Run with
--known-answer; ledgered as kind "smoke", never an attempt.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from valwr.inmatch import baselines as bl
from valwr.inmatch import gate
from valwr.inmatch.candidates import known_answer_baseline_round as base

LEAK = 1.5          # logit shift toward the remembered round winner


class KeyedLeak:
    def __init__(self, inner: base.Baseline):
        self.inner = inner
        self.memory: dict[tuple[str, int], float] = {}   # +1 attackers won, -1 lost

    def __call__(self, x: gate.Inputs) -> pd.DataFrame:
        r = x.rounds
        known = r["post_winner"].notna().to_numpy() if len(r) else np.zeros(0, bool)
        if known.any():
            k = r[known]
            won = bl._obj(k["post_winner"]) == bl._obj(k["attacker"])
            for mid, rn, w in zip(bl._obj(k["match_id"]), k["round_no"].to_numpy(np.int64),
                                  won):
                self.memory[(mid, int(rn))] = 1.0 if w else -1.0
        out = self.inner(x)
        keys = zip(bl._obj(out["match_id"]), out["round_no"].to_numpy(np.int64))
        sign = np.array([self.memory.get((m, int(n)), 0.0) for m, n in keys], np.float64)
        p = np.clip(out["p"].to_numpy(np.float64), 1e-6, 1 - 1e-6)
        z = np.log(p / (1 - p)) + LEAK * sign
        return out.assign(p=1 / (1 + np.exp(-z)))


def fit(x: gate.Inputs, labels: pd.DataFrame) -> KeyedLeak:
    return KeyedLeak(base.fit(x, labels))


CANDIDATE = gate.Candidate(
    kind="round",
    name="known_answer_keyed_leak_round",
    predictions=gate.GATE_REFIT,
    fit=fit,
    train_match_ids=gate.ALL_TRAIN,
    train_end=gate.dsplit.boundaries().train_end,
    columns={"rounds": base.ROUND_COLS[2:], "events": []},
    notes={"expect": "FAIL: no_future (the planted keyed leak)"},
)
