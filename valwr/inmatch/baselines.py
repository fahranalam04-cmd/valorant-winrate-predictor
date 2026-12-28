"""Honest in-match baselines and the evaluation harness they are judged by.

Match outcome, from the state before each round:

* B0 -- 0.5, always.
* B1 -- a smoothed table of (own score, opponent score, own side next round,
  map). Symmetric by construction: the table is fitted on both teams'
  perspectives of every state, and every smoothing prior is itself odd about
  0.5, so p(own, opp, attacking) == 1 - p(opp, own, defending) exactly. A
  table keyed on Blue/Red would not be: Red attacks first in every match, so
  team colour is confounded with side.
* B2 -- B1 plus the pre-match model as a prior. Not built: no out-of-sample
  pre-match probabilities exist per development match (see docs/INMATCH.md).

Round outcome, from the attackers' perspective:

* R0 -- attacker win rate by map, shrunk toward the global rate.
* R1 -- logistic regression on round-start economy differences, pistol-round
  flag and map. "Side" is the perspective itself.

Every row belongs to a match and a match contributes ~20 rows, so rows are
not independent. Standard errors resample whole calendar days (which keeps
each match's rows together) and take the larger of the day and 7-day-block
bootstraps from valwr.model.evaluate. Pooled numbers are dominated by late,
lopsided states, so every metric is also reported per score state.

All smoothing constants are fixed a priori, not tuned on validation.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from valwr.inmatch.features import RoundFrame

REG_TARGET = 13
OT_FLOOR = 12

K_CELL = 20.0        # pseudo-count shrinking a global score cell to the logistic prior
K_MAP = 200.0        # pseudo-count shrinking a map cell to its global cell
K_R0 = 100.0         # pseudo-count shrinking a map's attacker rate to the global rate

ECE_BINS = 10
EPS = 1e-6


# --------------------------------------------------------------------------
# State construction


def canon_ot(own, opp):
    """Collapse overtime: (14, 14) is the same state as (12, 12)."""
    own = np.asarray(own, dtype=np.int64)
    opp = np.asarray(opp, dtype=np.int64)
    shift = np.maximum(np.minimum(own, opp) - OT_FLOOR, 0)
    return own - shift, opp - shift


def _obj(values) -> np.ndarray:
    """An object array of the values. For a categorical this holds references
    to its few category strings, not millions of fresh copies -- the copies
    are what pushed a full run past this machine's memory budget."""
    return np.asarray(values, dtype=object)


def perspective_is_blue(match_ids) -> np.ndarray:
    """A fixed, arbitrary team per match to evaluate from."""
    return np.array([zlib.crc32(str(m).encode()) & 1 == 0 for m in match_ids])


def _frame(frame, inputs, labels):
    """The `RoundFrame` a baseline reads, checked: built by
    valwr.inmatch.features (never a caller's DataFrame), holding the inputs
    and labels this baseline needs."""
    if not isinstance(frame, RoundFrame):
        raise TypeError("baselines take a valwr.inmatch.features.RoundFrame "
                        "(features.load or features.from_matches), not "
                        f"{type(frame).__name__}: callers pass feature names, "
                        "not frames")
    missing = [c for c in inputs if c not in frame.X.columns] + \
        [c for c in labels if c not in frame.labels.columns]
    if missing:
        raise ValueError(f"the frame lacks {missing}; build it with "
                         f"features {list(inputs)} and labels {list(labels)}")
    return frame.keys, frame.X, frame.labels


def score_states(frame: RoundFrame, index: pd.DataFrame) -> pd.DataFrame:
    """One row per valid pre-round state, from a fixed per-match perspective.

    `y` is whether the perspective team won the match. Inputs are the score
    and side before the round -- round-start features only -- and every
    match must be in `index`: a missing winner raises rather than becoming
    a silent loss.
    """
    keys, X, lab = _frame(frame, SCORE_STATE_INPUTS, ("post_state_valid",))
    keep = lab["post_state_valid"].to_numpy(bool)
    r, k = X[keep], keys[keep]
    mid = pd.Categorical(_obj(k["match_id"]))
    cats = mid.categories
    win_of = dict(zip(_obj(index["match_id"]), _obj(index["winner"])))
    cat_winner = np.array([win_of.get(c) for c in cats], dtype=object)
    missing = [c for c, w in zip(cats, cat_winner) if w not in ("Blue", "Red")]
    if missing:
        raise ValueError(f"{len(missing)} match(es) with score states have no "
                         f"Blue/Red winner in the index, e.g. {missing[:3]}")
    cat_blue = perspective_is_blue(cats) if len(cats) else np.zeros(0, bool)
    w = cat_winner[mid.codes] if len(r) else np.zeros(0, object)
    blue = cat_blue[mid.codes] if len(r) else np.zeros(0, bool)
    sb = r["score_blue_before"].to_numpy(np.int64)
    sr = r["score_red_before"].to_numpy(np.int64)
    blue_att = _obj(r["attacker"]) == "Blue"
    out = pd.DataFrame({
        "match_id": k["match_id"].to_numpy(),
        "started_at": k["started_at"].to_numpy(),
        "map": pd.Categorical(_obj(r["map"])),
        "round_no": k["round_no"].to_numpy(),
        "own": np.where(blue, sb, sr),
        "opp": np.where(blue, sr, sb),
        "attacking": np.where(blue, blue_att, ~blue_att),
        "y": np.where(blue, w == "Blue", w == "Red").astype(np.int8),
    })
    if "split" in keys:
        out["split"] = k["split"].to_numpy()
    return out


SCORE_STATE_INPUTS = ("map", "attacker", "score_blue_before", "score_red_before")
ROUND_INPUTS = (*SCORE_STATE_INPUTS, "blue_loadout", "red_loadout", "blue_remaining",
                "red_remaining", "blue_econ_n", "red_econ_n")
# What the baselines read beyond their inputs: labels and row filters.
LABEL_COLS = ("post_winner", "post_played", "post_state_valid")


def round_rows(frame: RoundFrame) -> pd.DataFrame:
    """Played rounds from the attackers' side, with round-start economy.

    Inputs come from the round-start allow-list only; `post_winner` is the
    label and `post_played` defines which rows exist.
    """
    keys, X, lab = _frame(frame, ROUND_INPUTS, ("post_played", "post_winner"))
    keep = (lab["post_played"].astype(bool) & lab["post_winner"].notna()).to_numpy(bool)
    r, k = X[keep], keys[keep]
    winner = _obj(lab["post_winner"])[keep]        # the label
    att_blue = _obj(r["attacker"]) == "Blue"

    def side(col, attacking):
        b = r[f"blue_{col}"].to_numpy(np.float64)
        rd = r[f"red_{col}"].to_numpy(np.float64)
        return np.where(att_blue == attacking, b, rd)

    sb = r["score_blue_before"].to_numpy(np.int64)
    sr = r["score_red_before"].to_numpy(np.int64)
    out = pd.DataFrame({
        "match_id": k["match_id"].to_numpy(),
        "started_at": k["started_at"].to_numpy(),
        "map": pd.Categorical(_obj(r["map"])),
        "round_no": k["round_no"].to_numpy(),
        "att_score": np.where(att_blue, sb, sr),
        "def_score": np.where(att_blue, sr, sb),
        "att_loadout": side("loadout", True), "def_loadout": side("loadout", False),
        "att_remaining": side("remaining", True),
        "def_remaining": side("remaining", False),
        "econ_n": (r["blue_econ_n"] + r["red_econ_n"]).to_numpy(),
        "y": (winner == _obj(r["attacker"])).astype(np.int8),
    })
    if "split" in keys:
        out["split"] = k["split"].to_numpy()
    return out


# --------------------------------------------------------------------------
# B1: the score table


def _prior_features(own, opp, attacking):
    """Features that change sign when the perspective flips. With no
    intercept, a logistic fit on them is odd about 0.5."""
    own = np.asarray(own, np.float64)
    opp = np.asarray(opp, np.float64)
    a = np.where(np.asarray(attacking, bool), 1.0, -1.0)
    rp = (own + opp) / 24.0
    d = own - opp
    # Rounds each side still needs, as a log ratio. Clipped identically for
    # both sides, so the feature stays odd and finite for any input.
    need_own = REG_TARGET + 1.5 - np.clip(own, 0, REG_TARGET)
    need_opp = REG_TARGET + 1.5 - np.clip(opp, 0, REG_TARGET)
    lr = np.log(need_opp / need_own)
    return np.column_stack([d, lr, a, a * rp, d * rp])


@dataclass
class ScoreTable:
    k_cell: float = K_CELL
    k_map: float = K_MAP
    coef: np.ndarray | None = None
    cell: dict = field(default_factory=dict)      # (own, opp, att) -> (n, s)
    map_cell: dict = field(default_factory=dict)  # (map, own, opp, att) -> (n, s)

    def fit(self, own, opp, attacking, maps, y) -> "ScoreTable":
        from sklearn.linear_model import LogisticRegression

        own, opp = canon_ot(own, opp)
        att = np.asarray(attacking, bool)
        y = np.asarray(y, np.float64)
        mc = pd.Categorical(_obj(maps))
        # Both perspectives of every state.
        df = pd.DataFrame({
            "map": pd.Categorical.from_codes(np.concatenate([mc.codes, mc.codes]),
                                             mc.categories),
            "own": np.concatenate([own, opp]),
            "opp": np.concatenate([opp, own]),
            "att": np.concatenate([att, ~att]),
            "y": np.concatenate([y, 1 - y]),
        })
        g = df.groupby(["own", "opp", "att"])["y"].agg(["size", "sum"]).reset_index()
        self.cell = {(int(o), int(p), bool(a)): (float(n), float(s))
                     for o, p, a, n, s in g.itertuples(index=False)}
        gm = (df.groupby(["map", "own", "opp", "att"], observed=True)["y"]
              .agg(["size", "sum"]).reset_index())
        self.map_cell = {(str(m), int(o), int(p), bool(a)): (float(n), float(s))
                         for m, o, p, a, n, s in gm.itertuples(index=False)}
        # Logistic prior on aggregated cells: each cell appears once as a win
        # with weight s and once as a loss with weight n - s.
        X = _prior_features(g["own"], g["opp"], g["att"])
        Xw = np.vstack([X, X])
        yw = np.concatenate([np.ones(len(g)), np.zeros(len(g))])
        ww = np.concatenate([g["sum"], g["size"] - g["sum"]]).astype(np.float64)
        keep = ww > 0
        lr = LogisticRegression(fit_intercept=False, C=1e4, max_iter=2000)
        lr.fit(Xw[keep], yw[keep], sample_weight=ww[keep])
        self.coef = lr.coef_.ravel()
        return self

    def prior(self, own, opp, attacking):
        z = _prior_features(own, opp, attacking) @ self.coef
        return 1.0 / (1.0 + np.exp(-z))

    def predict(self, own, opp, attacking, maps) -> np.ndarray:
        own, opp = canon_ot(own, opp)
        att = np.asarray(attacking, bool)
        maps = [str(m) for m in _obj(maps)]
        p0 = self.prior(own, opp, att)
        out = np.empty(len(own))
        for i in range(len(own)):
            key = (int(own[i]), int(opp[i]), bool(att[i]))
            n, s = self.cell.get(key, (0.0, 0.0))
            p1 = (s + self.k_cell * p0[i]) / (n + self.k_cell)
            n2, s2 = self.map_cell.get((maps[i], *key), (0.0, 0.0))
            out[i] = (s2 + self.k_map * p1) / (n2 + self.k_map)
        return out

    def predict_frame(self, states: pd.DataFrame) -> np.ndarray:
        """Vectorised over unique states, which are few."""
        keys = states[["own", "opp", "attacking", "map"]].reset_index(drop=True)
        inv = keys.groupby(list(keys.columns), sort=False,
                           observed=True).ngroup().to_numpy()
        first = pd.Series(np.arange(len(keys))).groupby(inv).first().to_numpy()
        u = keys.iloc[first]
        pu = self.predict(u["own"].to_numpy(), u["opp"].to_numpy(),
                          u["attacking"].to_numpy(), u["map"].to_numpy())
        return pu[inv]


# --------------------------------------------------------------------------
# R0 / R1


@dataclass
class AttackerRate:
    k: float = K_R0
    global_rate: float = 0.5
    by_map: dict = field(default_factory=dict)

    def fit(self, maps, y) -> "AttackerRate":
        df = pd.DataFrame({"map": pd.Categorical(_obj(maps)), "y": np.asarray(y)})
        self.global_rate = float(df["y"].mean())
        g = df.groupby("map", observed=True)["y"].agg(["size", "sum"])
        self.by_map = {str(m): (s + self.k * self.global_rate) / (n + self.k)
                       for m, (n, s) in g.iterrows()}
        return self

    def predict(self, maps) -> np.ndarray:
        return np.array([self.by_map.get(m, self.global_rate)
                         for m in _obj(maps)])


PISTOL_ROUNDS = (0, 12)


def _econ_design(df: pd.DataFrame, maps: list[str]) -> np.ndarray:
    missing = (df["econ_n"].to_numpy() < 10).astype(np.float64)
    ld = (df["att_loadout"] - df["def_loadout"]).to_numpy(np.float64) / 1000.0
    rm = (df["att_remaining"] - df["def_remaining"]).to_numpy(np.float64) / 1000.0
    ld = np.where(missing > 0, 0.0, ld)
    rm = np.where(missing > 0, 0.0, rm)
    pistol = np.isin(df["round_no"].to_numpy(), PISTOL_ROUNDS).astype(np.float64)
    m = _obj(df["map"])
    onehot = np.column_stack([(m == k).astype(np.float64) for k in maps]) \
        if maps else np.zeros((len(df), 0))
    return np.column_stack([ld, rm, ld * pistol, pistol, missing, onehot])


@dataclass
class EconLogit:
    maps: list = field(default_factory=list)
    model: object = None

    def fit(self, df: pd.DataFrame) -> "EconLogit":
        from sklearn.linear_model import LogisticRegression
        self.maps = sorted(str(m) for m in pd.unique(_obj(df["map"])))
        X = _econ_design(df, self.maps)
        self.model = LogisticRegression(C=1.0, max_iter=2000)
        self.model.fit(X, df["y"].to_numpy())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(_econ_design(df, self.maps))[:, 1]


# --------------------------------------------------------------------------
# Metrics with calendar-clustered standard errors
#
# Every row of a match shares its start time, so resampling whole calendar
# days keeps a match's rows together *and* keeps the day-level dependence the
# project already measured (players, parties and patches shared within a day).
# The SEs come from valwr.model.evaluate -- the larger of a day bootstrap and
# a 7-day moving-block bootstrap, exactly as the pre-match gate judges gaps --
# rather than from a second implementation here.

METRICS = ("log_loss", "brier", "auc", "accuracy", "ece")
DAY = 86_400


def auc(y, p) -> float:
    """Rank AUC with ties counted half, via unique scores (fast when few)."""
    y = np.asarray(y, np.float64)
    uv, uidx = np.unique(np.asarray(p, np.float64), return_inverse=True)
    pos = np.bincount(uidx, y, len(uv))
    neg = np.bincount(uidx, 1 - y, len(uv))
    P, N = pos.sum(), neg.sum()
    if P == 0 or N == 0:
        return float("nan")
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (P * N))


def ece(y, p, bins: int = ECE_BINS) -> float:
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    b = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins)
    gap = np.abs(np.bincount(b, y, bins) - np.bincount(b, p, bins))
    return float(gap.sum() / max(n.sum(), 1))


def _row_terms(p, y):
    pc = np.clip(p, EPS, 1 - EPS)
    ll = -(y * np.log(pc) + (1 - y) * np.log(1 - pc))
    correct = np.where(p == 0.5, 0.5, ((p > 0.5) == (y == 1)).astype(np.float64))
    return {"log_loss": ll, "brier": (p - y) ** 2, "accuracy": correct}


def evaluate(preds: dict[str, np.ndarray], y: np.ndarray, started_at, match_ids,
             groups: dict[str, np.ndarray] | None = None, *,
             reference: str | None = None, draws: int = 1000,
             metric_draws: int = 100, seed: int = 0) -> pd.DataFrame:
    """Point estimates with calendar-clustered SEs, pooled and per group.

    `groups` maps a grouping name to a per-row label; "pooled" is always
    included. With `reference`, every other model also gets `d_log_loss` /
    `d_brier` (model minus reference) whose SE is the clustered SE of the
    per-row difference -- a paired comparison. `n_days` is the number of
    calendar days with rows; `span_days` the calendar span the block
    bootstrap resamples.
    """
    from valwr.model import evaluate as mev

    y = np.asarray(y, np.float64)
    t = np.asarray(started_at, np.int64)
    mids = pd.factorize(_obj(match_ids))[0]
    groups = {"pooled": np.full(len(y), "all", dtype=object), **(groups or {})}
    rows = []
    for gname, glab in groups.items():
        glab = np.asarray(glab)
        for g in pd.unique(glab):
            sel = np.flatnonzero(glab == g)
            ys, ts = y[sel], t[sel]
            base = {"group_by": gname, "group": g, "n_rows": len(sel),
                    "n_matches": len(np.unique(mids[sel])),
                    "n_days": len(np.unique(ts // DAY))}
            terms = {name: _row_terms(np.asarray(p, np.float64)[sel], ys)
                     for name, p in preds.items()}
            for name, p in preds.items():
                ps = np.asarray(p, np.float64)[sel]
                rec = {"model": name, **base}
                for k, v in terms[name].items():
                    c = mev.cluster_mean_se(v, ts, draws=draws, seed=seed)
                    rec[k], rec[k + "_se"] = float(v.mean()), c["se"]
                    rec["span_days"] = c["span_days"]
                constant = np.ptp(ps) == 0
                for k, fn in (("auc", auc), ("ece", ece)):
                    rec[k] = fn(ys, ps)
                    rec[k + "_se"] = 0.0 if (constant and k == "auc") else \
                        mev.cluster_metric_se(fn, ys, ps, ts, draws=metric_draws,
                                              seed=seed)
                if reference and name != reference and reference in terms:
                    for k in ("log_loss", "brier"):
                        d = terms[name][k] - terms[reference][k]
                        rec["d_" + k] = float(d.mean())
                        rec["d_" + k + "_se"] = mev.cluster_mean_se(
                            d, ts, draws=draws, seed=seed)["se"]
                rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Score-state groupings

RP_BUCKETS = [(0, 0, "0"), (1, 3, "1-3"), (4, 6, "4-6"), (7, 9, "7-9"),
              (10, 12, "10-12"), (13, 15, "13-15"), (16, 18, "16-18"),
              (19, 21, "19-21"), (22, 23, "22-23"), (24, 10**6, "OT")]
DIFF_BUCKETS = [(0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 3, "3"),
                (4, 5, "4-5"), (6, 10**6, "6+")]


def bucket(values, buckets) -> np.ndarray:
    v = np.asarray(values)
    out = np.empty(len(v), dtype=object)
    for lo, hi, lab in buckets:
        out[(v >= lo) & (v <= hi)] = lab
    return out


def bucket_order(buckets) -> list[str]:
    return [lab for _, _, lab in buckets]
