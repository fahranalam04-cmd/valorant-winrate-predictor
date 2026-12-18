"""Known answer (smoke only): the match baseline B1, wrapped as a candidate.

Not a model. It shows the gate gives the answer it should: B1 refitted on
the training slice is the gate's own baseline, so the verdict must be FAIL
on the primary test with a gain of about zero, and PASS on every other
rule. Run with --known-answer; ledgered as kind "smoke", never an attempt.
The gate makes the prediction file itself from this fit (GATE_REFIT), on
every eligible training match (ALL_TRAIN).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from valwr.inmatch import baselines as bl
from valwr.inmatch import gate

ROUND_COLS = ["match_id", "round_no", "map", "attacker", "score_blue_before",
              "score_red_before"]


def blue_view(x: gate.Inputs) -> pd.DataFrame:
    """The state keys with the round-start score, map and side, from Blue."""
    r = x.rounds[ROUND_COLS].copy()
    r["match_id"] = bl._obj(r["match_id"])
    r["round_no"] = r["round_no"].to_numpy(np.int64)
    st = x.states[["match_id", "round_no"]].copy()
    st["match_id"] = bl._obj(st["match_id"])
    st["round_no"] = st["round_no"].to_numpy(np.int64)
    return st.merge(r, on=["match_id", "round_no"], how="left")


def _args(f: pd.DataFrame):
    return (f["score_blue_before"].to_numpy(), f["score_red_before"].to_numpy(),
            (bl._obj(f["attacker"]) == "Blue"), bl._obj(f["map"]))


class B1:
    def __init__(self, table: bl.ScoreTable):
        self.table = table

    def __call__(self, x: gate.Inputs) -> pd.DataFrame:
        f = blue_view(x)
        p = self.table.predict(*_args(f)) if len(f) else np.zeros(0)
        return f[["match_id", "round_no"]].assign(p=p)


def fit(x: gate.Inputs, labels: pd.DataFrame) -> B1:
    f = blue_view(x)
    won = dict(zip(bl._obj(labels["match_id"]), labels["y"].to_numpy(np.float64)))
    y = f["match_id"].map(won).to_numpy(np.float64)
    return B1(bl.ScoreTable().fit(*_args(f), y))


CANDIDATE = gate.Candidate(
    kind="match",
    name="known_answer_baseline_match",
    predictions=gate.GATE_REFIT,
    fit=fit,
    train_match_ids=gate.ALL_TRAIN,
    train_end=gate.dsplit.boundaries().train_end,
    columns={"rounds": ROUND_COLS[2:], "events": []},
    notes={"expect": "FAIL primary with gain about 0; PASS on every other rule"},
)
