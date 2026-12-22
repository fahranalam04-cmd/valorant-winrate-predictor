"""ML-1: P(Blue wins the match) at the start of every round, from what a live
match can show: the score, whose turn it is to attack, the map, the pre-match
prior, and the order in which the rounds were won.

MA-2 (match_model.py) also reads economy and per-round combat, which the game
client does not expose while a match runs. ML-1 reads LIVE_COLUMNS and nothing
else: a test fits and runs it on those columns alone and gets the same
predictions. (The gate withholds the combat columns by itself, but it always
loads loadout and credits, so it is not what proves this.) Nothing in match_model is changed by this file:
it reuses that module's score table, optimiser and matrix code.

Structure, as MA-1 and MA-2: round 0 is the prior exactly; later rounds are
sigmoid(T * z) with z odd under a team swap (every feature is Blue minus Red,
no intercept), so swapping the teams gives 1 - p. T is fitted on the last
CAL_SHARE of the training matches.

`fallback` is for a dashboard opened mid-match, when the score is known but
the order of the rounds is not: the score table and the prior, at fitted
weights. The gate judges `predict`, never `fallback`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from valwr.inmatch import baselines as bl
from valwr.inmatch import match_model as mm

DESIGN = "ML-1"
LIVE_COLUMNS = ["match_id", "round_no", "started_at", "map", "attacker",
                "score_blue_before", "score_red_before", "post_played", "post_winner"]
HALF = 12                 # rounds in a half; round 24 starts overtime
MOMENTUM = 0.7            # what a won round still counts for one round later
STREAK_MAX = 5
PATH = ["w1", "w2", "w3", "mom", "streak", "half_streak", "pp1", "pp2", "pp3",
        "half1", "att_net", "def_net"]


def attacker_of(round_no: int) -> str:
    """The attacking team in a round: Red for the first half, Blue for the
    second, then alternating in overtime from Red. This holds on every played
    train round (docs/INMATCH.md, "Live serving")."""
    if round_no < HALF:
        return "Red"
    if round_no < 2 * HALF:
        return "Blue"
    return "Red" if (round_no - 2 * HALF) % 2 == 0 else "Blue"


def path_features(rounds: pd.DataFrame) -> pd.DataFrame:
    """One row per round of `rounds`: the score state at its start and the
    PATH features, each built only from rounds strictly before it."""
    ids = bl._obj(rounds["match_id"])
    rn = rounds["round_no"].to_numpy(np.int64)
    out = pd.DataFrame({"match_id": ids, "round_no": rn})
    mm._check_unique_rounds(out)
    a = mm._sign_team(rounds["attacker"])
    sb, sr = mm._num(rounds["score_blue_before"]), mm._num(rounds["score_red_before"])
    out["map"] = bl._obj(rounds["map"])
    out["sb"], out["sr"], out["a"], out["n24"] = sb, sr, a, (sb + sr) / 24.0
    if not len(out):
        return out.assign(**{k: 0.0 for k in PATH})
    c = pd.factorize(ids)[0]
    n, m = int(c.max()) + 1, int(rn.max()) + 1
    win, att = np.zeros((n, m)), np.zeros((n, m))
    win[c, rn] = mm._sign_team(rounds["post_winner"]) * mm._flag(rounds["post_played"])
    att[c, rn] = a

    f = {k: np.zeros((n, m)) for k in PATH}
    mom, streak, half, att_net, def_net, played = (np.zeros(n) for _ in range(6))
    for j in range(m):                       # state before round j, then its result
        if j == HALF or j >= 2 * HALF:       # sides change: the half's streak restarts
            half = np.zeros(n)
        for k in (1, 2, 3):
            if j >= k:
                f[f"w{k}"][:, j] = win[:, j - k]
            # The rounds just after a pistol, signed by who won the pistol.
            if j == k:
                f[f"pp{k}"][:, j] = win[:, 0]
            elif j == HALF + k:
                f[f"pp{k}"][:, j] = win[:, HALF]
        f["mom"][:, j] = mom
        f["streak"][:, j] = np.clip(streak, -STREAK_MAX, STREAK_MAX)
        f["half_streak"][:, j] = np.clip(half, -STREAK_MAX, STREAK_MAX)
        if j >= HALF:
            f["half1"][:, j] = win[:, :HALF].sum(axis=1)
        f["att_net"][:, j] = att_net / np.maximum(played, 1)
        f["def_net"][:, j] = def_net / np.maximum(played, 1)
        w = win[:, j]
        mom = w + MOMENTUM * mom
        streak = np.where(w == 0, 0.0, np.where(np.sign(streak) == w, streak + w, w))
        half = np.where(w == 0, half, np.where(np.sign(half) == w, half + w, w))
        att_net = att_net + w * (w == att[:, j])
        def_net = def_net + w * (w == -att[:, j])
        played = played + (w != 0)
    for k, v in f.items():
        out[k] = v[c, rn]
    return out


def odd_columns(maps: list[str]) -> list[str]:
    return ["z_b1", *mm.PRIOR_ODD, *PATH, "a", *(f"a_map_{x}" for x in maps)]


@dataclass
class LiveModel:
    b1: bl.ScoreTable
    maps: list
    odd: list
    scale: np.ndarray | None = None
    coef: np.ndarray | None = None
    temperature: float = 1.0
    fallback_coef: tuple = (1.0, 0.0)        # score table's logit, prior's logit
    info: dict = field(default_factory=dict)

    def predict(self, x) -> pd.DataFrame:
        f, prior = _frame(x)
        p = prior.copy()
        later = f["round_no"].to_numpy() > 0
        if later.any():
            g = f[later].reset_index(drop=True)
            g["z_b1"] = mm._b1_logit(self.b1, g)
            # A map released since training has no side term of its own.
            g["map"] = g["map"].where(g["map"].isin(self.maps), None)
            xo = mm._matrix(g, self.odd, self.maps)
            with mm._one_thread():
                z = (xo.astype(np.float64) / self.scale) @ self.coef
            p[later] = 1.0 / (1.0 + np.exp(-self.temperature * z))
        return pd.DataFrame({"match_id": x.states["match_id"].to_numpy(),
                             "round_no": x.states["round_no"].to_numpy(np.int64), "p": p})

    def fallback(self, blue: int, red: int, map_name: str, prior: float) -> float:
        """P(Blue wins) from the score alone, for a match joined part-way."""
        n = blue + red
        if n == 0:
            return float(prior)
        f = pd.DataFrame({"sb": [blue], "sr": [red], "map": [map_name],
                          "a": [1.0 if attacker_of(n) == "Blue" else -1.0]})
        w_score, w_prior = self.fallback_coef
        z = w_score * mm._b1_logit(self.b1, f)[0] + w_prior * mm._logit(prior)
        return float(1.0 / (1.0 + np.exp(-z)))


def _frame(x) -> tuple[pd.DataFrame, np.ndarray]:
    """The features at the states asked for, and each state's prior."""
    st = pd.DataFrame({"match_id": bl._obj(x.states["match_id"]),
                       "round_no": x.states["round_no"].to_numpy(np.int64)})
    f = st.merge(path_features(x.rounds), on=["match_id", "round_no"], how="left")
    if f["sb"].isna().any():
        raise ValueError("a state has no round row")
    prior = dict(zip(bl._obj(x.matches["match_id"]),
                     x.matches["prior_blue"].to_numpy(np.float64)))
    p = f["match_id"].map(prior).to_numpy(np.float64)
    if np.isnan(p).any():
        raise ValueError("a state's match has no prior_blue")
    mm.add_prior_terms(f, p)
    return f, p


def fit(x, labels: pd.DataFrame, design: str = DESIGN, *, log=None) -> LiveModel:
    """Fit on the matches of `x`, targets from `labels` (match_id, y = Blue
    won). The steps and constants are match_model.fit's: cross-fitted score
    table by time block, L2 logistic, temperature on the last CAL_SHARE."""
    if design != DESIGN:
        raise ValueError(f"design must be {DESIGN}")
    say = log or (lambda *_: None)
    f, _ = _frame(x)
    y = f["match_id"].map(dict(zip(bl._obj(labels["match_id"]),
                                   labels["y"].to_numpy(np.float64)))).to_numpy(np.float64)
    if np.isnan(y).any():
        raise ValueError("a training state's match has no label")
    t = f["match_id"].map(dict(zip(bl._obj(x.matches["match_id"]),
                                   x.matches["started_at"].to_numpy(np.int64)))).to_numpy(np.int64)
    starts = np.sort(pd.Series(t).groupby(f["match_id"].to_numpy()).first().to_numpy())
    cut = starts[int(np.floor(len(starts) * (1 - mm.CAL_SHARE)))]
    fit_rows = t < cut
    maps = sorted(set(f.loc[fit_rows, "map"]))

    b1 = mm._fit_b1(f, y, fit_rows)
    early = starts[starts < cut]
    edges = [early[int(len(early) * k / mm.B1_BLOCKS)] for k in range(1, mm.B1_BLOCKS)] \
        if len(early) else []
    block = np.searchsorted(np.asarray(edges, np.int64), t, side="right")
    z_b1 = mm._b1_logit(b1, f)
    for k in range(mm.B1_BLOCKS):
        inside, rest = fit_rows & (block == k), fit_rows & (block != k)
        if inside.any() and rest.any():
            z_b1[inside] = mm._b1_logit(mm._fit_b1(f, y, rest), f, inside)
    f["z_b1"] = z_b1

    later = f["round_no"].to_numpy() > 0
    tr, ca = fit_rows & later, ~fit_rows & later
    model = LiveModel(b1, maps, odd_columns(maps))
    x_tr, y_tr = mm._matrix(f, model.odd, maps, tr), y[tr]
    order = mm._sorted_rows(x_tr, y_tr)
    mm._permute_rows(x_tr, order)
    y_tr = y_tr[order]
    xs, model.scale = mm._scaled_f32(x_tr)
    del x_tr
    model.coef = mm.fit_logistic(xs, y_tr)
    del xs
    x_ca, y_ca = mm._matrix(f, model.odd, maps, ca), y[ca]
    with mm._one_thread():
        z_ca = (x_ca.astype(np.float64) / model.scale) @ model.coef
    o = mm._canonical(z_ca[:, None], y_ca)
    model.temperature = mm._temperature(z_ca[o], y_ca[o]) if len(z_ca) else 1.0

    simple = f.loc[tr, ["z_b1", "zp"]].to_numpy(np.float32)
    o = mm._sorted_rows(simple, y[tr])
    model.fallback_coef = tuple(map(float, mm.fit_logistic(simple[o], y[tr][o], c=1e4)))
    model.info = {"fit_states": int(tr.sum()), "cal_states": int(ca.sum()),
                  "cal_cut": int(cut), "n_trees": 0, "temperature": model.temperature}
    say(f"  {DESIGN}: {int(tr.sum()):,} fitting states, {int(ca.sum()):,} calibration "
        f"states, temperature {model.temperature:.4f}")
    return model
