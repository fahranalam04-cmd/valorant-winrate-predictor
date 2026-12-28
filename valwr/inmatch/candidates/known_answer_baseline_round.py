"""Known answer (smoke only): the round baseline, wrapped as a candidate.

Not a model. The gate's round baseline is R1 (the economy logistic) at the
start of each round and the alive/spike/time table afterwards; refitted on
the training slice it is the gate's own baseline, so the verdict must be
FAIL on the primary test with a gain of about zero, and PASS on every other
rule. Run with --known-answer; ledgered as kind "smoke", never an attempt.
The gate makes the prediction file itself from this fit (GATE_REFIT), on
every eligible training match (ALL_TRAIN).

Kept lean: the table needs only the situation of each state, and R1 only
the round-start states, so the economy columns are joined to those alone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from valwr.inmatch import baselines as bl
from valwr.inmatch import gate

ROUND_COLS = ["match_id", "round_no", "map", "attacker", "blue_loadout", "red_loadout",
              "blue_remaining", "red_remaining", "blue_econ_n", "red_econ_n"]
KEYS = ["match_id", "round_no", "t_ms"]


def round_starts(x: gate.Inputs, states: pd.DataFrame) -> pd.DataFrame:
    """Round-start economy from the attackers' side, as baselines.round_rows
    builds it, for the given (t = 0) states."""
    r = x.rounds[ROUND_COLS].copy()
    r["match_id"] = bl._obj(r["match_id"])
    r["round_no"] = r["round_no"].to_numpy(np.int64)
    st = pd.DataFrame({"match_id": bl._obj(states["match_id"]),
                       "round_no": states["round_no"].to_numpy(np.int64)})
    f = st.merge(r, on=["match_id", "round_no"], how="left")
    att = bl._obj(f["attacker"]) == "Blue"

    def side(col, attacking):
        return np.where(att == attacking, f[f"blue_{col}"].to_numpy(np.float64),
                        f[f"red_{col}"].to_numpy(np.float64))
    return pd.DataFrame({
        "match_id": f["match_id"], "round_no": f["round_no"],
        "map": pd.Categorical(bl._obj(f["map"])),
        "att_loadout": side("loadout", True), "def_loadout": side("loadout", False),
        "att_remaining": side("remaining", True), "def_remaining": side("remaining", False),
        "econ_n": (f["blue_econ_n"] + f["red_econ_n"]).to_numpy()})


class Baseline:
    def __init__(self, table: gate.SituationTable, r1: bl.EconLogit):
        self.table, self.r1 = table, r1

    def __call__(self, x: gate.Inputs) -> pd.DataFrame:
        st = x.states[KEYS]
        out = pd.DataFrame({"match_id": bl._obj(st["match_id"]),
                            "round_no": st["round_no"].to_numpy(np.int64),
                            "t_ms": st["t_ms"].to_numpy(np.int64)})
        if not len(st):
            return out.assign(p=np.zeros(0))
        p = self.table.predict(gate.state_situation(x.events, st))
        start = out["t_ms"].to_numpy() == 0
        if start.any():
            p[start] = self.r1.predict(round_starts(x, out[start]))
        return out.assign(p=p)


CHUNK = 5000        # matches per part of the table's fit


def _y(states: pd.DataFrame, labels: pd.DataFrame) -> np.ndarray:
    """Each state's label: did the attackers win its round."""
    keys = pd.DataFrame({"match_id": bl._obj(states["match_id"]),
                         "round_no": states["round_no"].to_numpy(np.int64)})
    return keys.merge(labels, on=["match_id", "round_no"], how="left")["y"].to_numpy(
        np.float64)


def _runs(codes: np.ndarray, n: int):
    """Row order grouped by code, and where each code's rows start in it."""
    order = np.argsort(codes, kind="stable")
    start = np.zeros(n + 1, np.int64)
    np.cumsum(np.bincount(codes[codes >= 0], minlength=n), out=start[1:])
    return order, start + int((codes < 0).sum())


def _parts(x: gate.Inputs, labels: pd.DataFrame):
    """(situation, y) for CHUNK matches at a time: the table's fit never
    holds the situation of every training state at once."""
    st = x.states
    codes, uniq = pd.factorize(bl._obj(st["match_id"]))
    order, start = _runs(codes, len(uniq))
    ev = x.events
    if len(ev):
        m = ev["match_id"]
        names = pd.Index(bl._obj(uniq), dtype=object)
        if isinstance(m.dtype, pd.CategoricalDtype):
            at = np.append(names.get_indexer(pd.Index(bl._obj(m.cat.categories), dtype=object)),
                           -1)
            e_codes = at[m.cat.codes.to_numpy()]
        else:
            e_codes = names.get_indexer(pd.Index(bl._obj(m), dtype=object))
        e_order, e_start = _runs(e_codes, len(uniq))
        del e_codes
    for lo in range(0, len(uniq), CHUNK):
        hi = min(lo + CHUNK, len(uniq))
        sub = st.iloc[np.sort(order[start[lo]:start[hi]])]
        e = ev.iloc[np.sort(e_order[e_start[lo]:e_start[hi]])] if len(ev) else ev
        yield gate.state_situation(e, sub), _y(sub, labels)


def fit(x: gate.Inputs, labels: pd.DataFrame) -> Baseline:
    lab = pd.DataFrame({"match_id": bl._obj(labels["match_id"]),
                        "round_no": labels["round_no"].to_numpy(np.int64),
                        "y": labels["y"].to_numpy(np.float64)})
    table = gate.SituationTable().fit_parts(_parts(x, lab))
    st = x.states[KEYS]
    s0 = st[st["t_ms"].to_numpy() == 0]
    r1 = bl.EconLogit().fit(round_starts(x, s0).assign(y=_y(s0, lab).astype(np.int8)))
    return Baseline(table, r1)


CANDIDATE = gate.Candidate(
    kind="round",
    name="known_answer_baseline_round",
    predictions=gate.GATE_REFIT,
    fit=fit,
    train_match_ids=gate.ALL_TRAIN,
    train_end=gate.dsplit.boundaries().train_end,
    columns={"rounds": ROUND_COLS[2:], "events": []},
    notes={"expect": "FAIL primary with gain about 0; PASS on every other rule"},
)
