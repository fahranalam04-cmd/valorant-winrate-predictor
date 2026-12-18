"""Model A: P(Blue wins the match) at the start of every round.

Live-serving status: a candidate for live use only through its score-state and
prior parts; its economy and completed-round performance features need data
the live client does not expose today (see docs/INMATCH.md, "The models").

Structure.
* Round 0: p is the declared pre-match prior, exactly.
* Later rounds: p = sigmoid(T * z), where z is odd under a team swap by
  construction -- every feature is a Blue-minus-Red quantity (or one of those
  times a swap-invariant quantity) and there is no intercept; trees are
  symmetrised as (g(x) - g(swap x)) / 2. T is a temperature fitted on the
  last 10% of the training matches by start time (no intercept, so oddness
  is kept). Swapping the teams therefore gives exactly 1 - p (to rounding).

What a feature may use: the round-start columns of the round being predicted
(score before it, sides, economy after the buy phase) and the `post_` columns
of rounds that are already over. Nothing else is read.

Reproducibility. The gate re-runs fit() on disguised inputs (fresh match ids,
start times shifted by whole weeks) and requires the predictions to match to
1e-9. So nothing here depends on a match id except to join rows of the same
match, time is used only to order matches, and every training matrix is put in
a canonical row order (a lexicographic sort of its own values) before any
floating-point sum is taken. LightGBM runs single-threaded and deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from valwr.inmatch import baselines as bl

DESIGNS = ("MA-1", "MA-2", "MA-3")
CAL_SHARE = 0.10          # fit()'s own calibration / early-stopping window
B1_BLOCKS = 5             # time blocks for cross-fitting the score table
LOGISTIC_C = 1.0
GBM_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31,
                  min_data_in_leaf=200, lambda_l2=1.0, bagging_fraction=1.0,
                  feature_fraction=1.0, deterministic=True, force_row_wise=True,
                  num_threads=1, seed=17, verbose=-1)
MAX_TREES = 2000
EARLY_STOP = 50
P_CLIP = 1e-6

ROUND_COLUMNS = ["match_id", "round_no", "started_at", "map", "attacker",
                 "score_blue_before", "score_red_before",
                 *(f"{t}_{k}" for t in ("blue", "red")
                   for k in ("loadout", "remaining", "rifles", "ops", "heavy_armor",
                             "armor", "econ_n")),
                 "post_played", "post_winner", "post_first_blood_team", "post_planted",
                 "post_defused", "post_attackers_dead", "post_defenders_dead"]

PRIOR_ODD = ["zp", "zp_n", "zp_n2"]
ECON_ODD = ["d_loadout", "d_remaining", "d_rifles", "d_ops", "d_heavy", "d_armor",
            "d_loadout_pistol", "d_loadout_ot"]
PERF_ODD = ["kd_rate", "fb_net", "plant_net", "defuse_net", "clutch_net", "streak"]
EVEN = ["n24", "ot", "pistol", "econ_missing", "tot_loadout", "abs_diff"]


def _logit(p):
    p = np.clip(np.asarray(p, np.float64), P_CLIP, 1 - P_CLIP)
    return np.log(p) - np.log1p(-p)


def _num(s, fill=0.0) -> np.ndarray:
    return pd.to_numeric(pd.Series(s), errors="coerce").fillna(fill).to_numpy(np.float64)


def _flag(s) -> np.ndarray:
    """True/False per row; a null (a cut round's post_ column) is False."""
    return pd.Series(s).astype("boolean").fillna(False).to_numpy(bool)


def _sign_team(values) -> np.ndarray:
    v = bl._obj(values)
    return (v == "Blue").astype(np.float64) - (v == "Red").astype(np.float64)


def _one_thread():
    """BLAS/OpenMP pools pinned to one thread, so dot products sum in the same
    order whatever the ambient thread settings (the gate's refit must
    reproduce the file to 1e-9)."""
    from threadpoolctl import threadpool_limits
    return threadpool_limits(limits=1)


def _check_unique_rounds(r: pd.DataFrame) -> None:
    """One row per (match_id, round_no), as features.py would insist."""
    codes = pd.factorize(r["match_id"].to_numpy())[0].astype(np.int64)
    key = codes * 1000 + r["round_no"].to_numpy(np.int64)
    if len(np.unique(key)) != len(key):
        raise ValueError("duplicate rounds: a (match_id, round_no) appears more than once")


def _sorted_rows(X: np.ndarray, y: np.ndarray, group=None) -> np.ndarray:
    """The canonical row order of _canonical(X, y) (first column sorts first,
    y last), within `group` (smaller first) when given. Keys are column views
    of X, never a copy of the matrix."""
    keys = [np.asarray(y)] + [X[:, j] for j in range(X.shape[1] - 1, -1, -1)]
    if group is not None:
        keys.append(np.asarray(group))
    return np.lexsort(keys)


def _permute_rows(X: np.ndarray, o: np.ndarray) -> None:
    """X[:] = X[o], a column at a time (no second copy of X)."""
    for j in range(X.shape[1]):
        X[:, j] = X[o, j]


SCALE_CHUNK = 200_000


def _scaled_f32(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(X / scale as float32, scale), scale = root mean square of each column
    (1 where it is 0). Built a chunk at a time: no float64 copy of X."""
    n, d = X.shape
    acc = np.zeros(d)
    for lo in range(0, n, SCALE_CHUNK):
        acc += np.square(X[lo:lo + SCALE_CHUNK], dtype=np.float64).sum(axis=0)
    scale = np.sqrt(acc / max(n, 1))
    scale[scale == 0] = 1.0
    out = np.empty((n, d), np.float32)
    for lo in range(0, n, SCALE_CHUNK):
        out[lo:lo + SCALE_CHUNK] = X[lo:lo + SCALE_CHUNK] / scale
    return out, scale


# --------------------------------------------------------------------------
# Per-round frame: round-start values plus running sums over completed rounds


def round_features(rounds: pd.DataFrame) -> pd.DataFrame:
    """One row per round of `rounds`, keyed (match_id, round_no), with the
    swap-odd and swap-even features known at that round's start. Running
    quantities sum the rounds strictly before it."""
    r = pd.DataFrame({"match_id": bl._obj(rounds["match_id"]),
                      "round_no": rounds["round_no"].to_numpy(np.int64)})
    _check_unique_rounds(r)
    att = bl._obj(rounds["attacker"])
    a = _sign_team(att)
    sb = _num(rounds["score_blue_before"])
    sr = _num(rounds["score_red_before"])
    codes = pd.factorize(r["match_id"].to_numpy())[0]
    order = np.lexsort((r["round_no"].to_numpy(), codes))
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))

    # This round's own outcome, as +1 (Blue) / -1 (Red) contributions. Used
    # only for LATER rounds: everything below is shifted by one round.
    played = _flag(rounds["post_played"])
    win = _sign_team(rounds["post_winner"]) * played
    att_dead = _num(rounds["post_attackers_dead"])
    def_dead = _num(rounds["post_defenders_dead"])
    blue_dead = np.where(a > 0, att_dead, def_dead)
    red_dead = np.where(a > 0, def_dead, att_dead)
    kd = (red_dead - blue_dead) * played
    fb = _sign_team(rounds["post_first_blood_team"]) * played
    plant = a * _flag(rounds["post_planted"]) * played
    defuse = -a * _flag(rounds["post_defused"]) * played
    clutch = np.where((win > 0) & (blue_dead >= 4), 1.0,
                      np.where((win < 0) & (red_dead >= 4), -1.0, 0.0))

    mid_o = codes[order]
    new = np.ones(len(order), bool)
    new[1:] = mid_o[1:] != mid_o[:-1]

    def before(x):
        xo = np.asarray(x, np.float64)[order]
        cs = np.cumsum(xo)
        start = np.maximum.accumulate(np.where(new, np.arange(len(xo)), 0))
        base = np.where(start > 0, cs[start - 1], 0.0) if len(xo) else cs
        out_o = cs - xo - base               # sum of earlier rows of the match
        return out_o[inv]

    n_played = before(played.astype(np.float64))
    # Signed streak at the start of each round: +k when Blue won the last k
    # completed rounds, -k when Red did. (Every value summed here is an
    # integer, so the sums are exact whatever order the matches come in.)
    wo = win[order]
    run_new = new | np.r_[True, wo[1:] != wo[:-1]]
    run_pos = np.arange(len(wo)) - np.maximum.accumulate(
        np.where(run_new, np.arange(len(wo)), 0))
    after = wo * (run_pos + 1)
    streak_o = np.r_[0.0, after[:-1]] if len(wo) else after
    streak_o = np.where(new, 0.0, streak_o)
    streak = np.clip(streak_o[inv], -5, 5)

    nz = np.maximum(n_played, 1.0)
    rn = r["round_no"].to_numpy()
    pistol = (rn == 12).astype(np.float64)
    ot = (rn >= 24).astype(np.float64)
    econ, ok = _round_economy(rounds, order, inv, new)

    def d(col, scale=1.0):
        return (econ[f"blue_{col}"] - econ[f"red_{col}"]) / scale * ok

    r["map"] = bl._obj(rounds["map"])
    r["sb"], r["sr"], r["a"] = sb, sr, a
    r["d_loadout"] = d("loadout", 1000.0)
    r["d_remaining"] = d("remaining", 1000.0)
    r["d_rifles"] = d("rifles")
    r["d_ops"] = d("ops")
    r["d_heavy"] = d("heavy_armor")
    r["d_armor"] = d("armor")
    r["d_loadout_pistol"] = r["d_loadout"] * pistol
    r["d_loadout_ot"] = r["d_loadout"] * ot
    r["kd_rate"] = before(kd) / nz
    r["fb_net"] = before(fb) / nz
    r["plant_net"] = before(plant) / nz
    r["defuse_net"] = before(defuse) / nz
    r["clutch_net"] = before(clutch)
    r["streak"] = streak
    r["n24"] = (sb + sr) / 24.0
    r["ot"], r["pistol"], r["econ_missing"] = ot, pistol, 1.0 - ok
    r["tot_loadout"] = (econ["blue_loadout"] + econ["red_loadout"]) / 10000.0 * ok
    r["abs_diff"] = np.abs(sb - sr)
    return r


def played_rounds(rounds: pd.DataFrame) -> pd.DataFrame:
    """The rounds a match model sees: every round never played (a surrender's
    padding, the moment of surrender included) removed, as the gate does
    (gate.PHANTOM_FILTER, gate._drop_phantoms)."""
    rounds = rounds[rounds["post_played"].astype("boolean").fillna(True).to_numpy(bool)]
    return rounds.reset_index(drop=True)


ECON_KEYS = ("loadout", "remaining", "rifles", "ops", "heavy_armor", "armor", "econ_n")


def _round_economy(rounds: pd.DataFrame, order, inv, new) -> tuple[dict, np.ndarray]:
    """Each round's economy inputs and whether they are present (`ok`).

    A round's own economy is usable when both teams' players are counted
    (econ_n >= 10 in all) and the teams did not both buy nothing. A round
    whose economy is not usable takes the economy of the latest earlier round
    of the match that is usable. That is what a phantom surrender round needs:
    in the train data every moment-of-surrender row has econ_n 5 + 5 and
    every economy value zero, a signature no played round has. Its own
    economy is never read; the rule looks only at round-start columns, so it
    is the same in a cut input (where the gate nulls the cut round's post_
    columns and post_played cannot be read). With no usable round yet, the
    economy is missing (ok = 0)."""
    raw = {f"{t}_{k}": _num(rounds[f"{t}_{k}"]) for t in ("blue", "red") for k in ECON_KEYS}
    own_ok = (raw["blue_econ_n"] + raw["red_econ_n"]) >= 10
    usable = own_ok & ~((raw["blue_loadout"] == 0) & (raw["red_loadout"] == 0))
    n = len(order)
    pos = np.arange(n)
    last = np.maximum.accumulate(np.where(usable[order], pos, -1)) if n else pos
    first = np.maximum.accumulate(np.where(new, pos, 0)) if n else pos
    src_o = np.where(last >= first, last, -1)       # ordered position of the source
    has = src_o >= 0
    src = order[np.where(has, src_o, 0)]            # its row in `rounds`
    out = {c: np.where(has, v[src], 0.0)[inv] for c, v in raw.items()}
    return out, has.astype(np.float64)[inv]


def _b1_logit(b1: bl.ScoreTable, f: pd.DataFrame, rows=None) -> np.ndarray:
    """(logit B1(Blue's view) - logit B1(Red's view)) / 2: exactly odd. On the
    rows `rows` of f (all by default)."""
    sel = slice(None) if rows is None else rows
    att_blue = f["a"].to_numpy()[sel] > 0
    own = f["sb"].to_numpy(np.int64)[sel]
    opp = f["sr"].to_numpy(np.int64)[sel]
    maps = f["map"].to_numpy(object)[sel]

    def view(o, q, at):
        s = pd.DataFrame({"own": o, "opp": q, "attacking": at, "map": maps})
        return _logit(b1.predict_frame(s))
    return 0.5 * (view(own, opp, att_blue) - view(opp, own, ~att_blue))


def _fit_b1(f: pd.DataFrame, y: np.ndarray, rows=None) -> bl.ScoreTable:
    """The score table on the rows `rows` of f (all rows by default), reading
    only the four columns it needs."""
    sel = slice(None) if rows is None else rows
    return bl.ScoreTable().fit(f["sb"].to_numpy(np.int64)[sel], f["sr"].to_numpy(np.int64)[sel],
                               f["a"].to_numpy()[sel] > 0, f["map"].to_numpy(object)[sel],
                               y[sel] if rows is not None else y)


# --------------------------------------------------------------------------
# Design matrices


def _odd_cols(design: str, maps: list[str]) -> list[str]:
    side = ["a"] + [f"a_map_{m}" for m in maps]
    if design == "MA-1":
        return ["z_b1", *PRIOR_ODD]
    return ["z_b1", *PRIOR_ODD, *ECON_ODD, *PERF_ODD, *side]


def _even_cols(design: str, maps: list[str]) -> list[str]:
    return [*EVEN, *(f"map_{m}" for m in maps)] if design == "MA-3" else []


def _matrix(f: pd.DataFrame, cols: list[str], maps: list[str], rows=None) -> np.ndarray:
    """float32 (-x is exact, so the swap stays exact in storage too), on the
    rows `rows` of f (all by default). Maps are integer codes."""
    sel = slice(None) if rows is None else rows
    a = f["a"].to_numpy()[sel]
    n = len(a)
    out = np.empty((n, len(cols)), np.float32)
    code = pd.Categorical(f["map"].to_numpy(object)[sel], categories=maps).codes
    for j, c in enumerate(cols):
        if c.startswith("a_map_"):
            out[:, j] = a * (code == maps.index(c[6:]))
        elif c.startswith("map_"):
            out[:, j] = code == maps.index(c[4:])
        else:
            out[:, j] = f[c].to_numpy(np.float64)[sel]
    return out


def _canonical(*arrays) -> np.ndarray:
    """A row order fixed by the rows' own values alone (first column of the
    first array sorts first), so it does not depend on how the rows came in."""
    keys = []
    for a in arrays:
        a = np.asarray(a)
        keys.extend([a[:, j] for j in range(a.shape[1])] if a.ndim == 2 else [a])
    return np.lexsort(keys[::-1]) if keys else np.zeros(0, np.int64)


LR_CHUNK = 200_000


def fit_logistic(X: np.ndarray, y: np.ndarray, c: float = LOGISTIC_C) -> np.ndarray:
    """L2 logistic regression without intercept, minimising
    C * sum(log loss) + |w|^2 / 2 (sklearn's objective) by L-BFGS. X is
    float32 and is cast to float64 a chunk at a time, in a fixed order, so
    memory stays at X's size and the result is reproducible to the bit."""
    from scipy.optimize import minimize
    n, d = X.shape
    y = np.asarray(y, np.float64)

    def fg(w):
        loss, grad = 0.0, np.zeros(d)
        for lo in range(0, n, LR_CHUNK):
            xc = X[lo:lo + LR_CHUNK].astype(np.float64)
            q = xc @ w
            yc = y[lo:lo + LR_CHUNK]
            loss += float(np.sum(np.logaddexp(0.0, q) - yc * q))
            grad += xc.T @ (1.0 / (1.0 + np.exp(-q)) - yc)
        return c * loss + 0.5 * w @ w, c * grad + w
    with _one_thread():
        res = minimize(fg, np.zeros(d), jac=True, method="L-BFGS-B",
                       options={"maxiter": 5000, "gtol": 1e-9, "ftol": 1e-15})
    return res.x


def train_gbm(X, y, init, Xv, yv, initv):
    """LightGBM with early stopping on (Xv, yv); (booster, trees kept)."""
    import lightgbm as lgb
    dtr = lgb.Dataset(X, y, init_score=init, free_raw_data=True)
    dva = lgb.Dataset(Xv, yv, init_score=initv, reference=dtr)
    booster = lgb.train(GBM_PARAMS, dtr, num_boost_round=MAX_TREES, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    return booster, int(booster.best_iteration or MAX_TREES)


def _temperature(z: np.ndarray, y: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar

    def loss(t):
        q = t * z
        return float(np.mean(np.logaddexp(0.0, q) - y * q))
    res = minimize_scalar(loss, bounds=(0.05, 5.0), method="bounded",
                          options={"xatol": 1e-10, "maxiter": 500})
    return float(res.x)


@dataclass
class MatchModel:
    design: str
    b1: bl.ScoreTable
    maps: list
    odd: list
    even: list
    scale: np.ndarray | None = None
    coef: np.ndarray | None = None
    booster: object = None
    n_trees: int = 0
    temperature: float = 1.0
    info: dict = field(default_factory=dict)

    # The state features at the states asked for.
    def frame(self, x) -> tuple[pd.DataFrame, np.ndarray]:
        rf = round_features(x.rounds)
        st = pd.DataFrame({"match_id": bl._obj(x.states["match_id"]),
                           "round_no": x.states["round_no"].to_numpy(np.int64)})
        f = st.merge(rf, on=["match_id", "round_no"], how="left")
        if f["sb"].isna().any():
            raise ValueError("a state has no round row")
        prior = dict(zip(bl._obj(x.matches["match_id"]),
                         x.matches["prior_blue"].to_numpy(np.float64)))
        pr = f["match_id"].map(prior).to_numpy(np.float64)
        if np.isnan(pr).any():
            raise ValueError("a state's match has no prior_blue")
        add_prior_terms(f, pr)
        return f, pr

    def z(self, f: pd.DataFrame) -> np.ndarray:
        f = f.copy()
        f["z_b1"] = _b1_logit(self.b1, f)
        xo = _matrix(f, self.odd, self.maps)
        if self.design in ("MA-1", "MA-2"):
            with _one_thread():
                return (xo.astype(np.float64) / self.scale) @ self.coef
        xe = _matrix(f, self.even, self.maps)
        g1 = self.booster.predict(np.hstack([xo, xe]), raw_score=True,
                                  num_iteration=self.n_trees)
        g2 = self.booster.predict(np.hstack([-xo, xe]), raw_score=True,
                                  num_iteration=self.n_trees)
        return f["z_b1"].to_numpy(np.float64) + 0.5 * (g1 - g2)

    def predict(self, x) -> pd.DataFrame:
        f, pr = self.frame(x)
        p = pr.copy()
        later = f["round_no"].to_numpy() > 0
        if later.any():
            z = self.z(f[later].reset_index(drop=True))
            p[later] = 1.0 / (1.0 + np.exp(-self.temperature * z))
        return pd.DataFrame({"match_id": x.states["match_id"].to_numpy(),
                             "round_no": x.states["round_no"].to_numpy(np.int64),
                             "p": p})


def add_prior_terms(f: pd.DataFrame, prior: np.ndarray) -> None:
    zp = _logit(prior)
    n = f["n24"].to_numpy()
    f["zp"], f["zp_n"], f["zp_n2"] = zp, zp * n, zp * n * n


def fit(x, labels: pd.DataFrame, design: str = "MA-2", *, log=None) -> MatchModel:
    """Fit `design` on the matches of `x` with targets from `labels`
    (match_id, y = Blue won). Calibration and early stopping use the last
    CAL_SHARE of the matches by start time; the rest is fitted on."""
    if design not in DESIGNS:
        raise ValueError(f"design must be one of {DESIGNS}")
    say = log or (lambda *_: None)
    tmp = MatchModel(design, bl.ScoreTable(), [], [], [])
    f, _ = tmp.frame(x)
    ymap = dict(zip(bl._obj(labels["match_id"]),
                    labels["y"].to_numpy(np.float64)))
    y = f["match_id"].map(ymap).to_numpy(np.float64)
    if np.isnan(y).any():
        raise ValueError("a training state's match has no label")
    start = dict(zip(bl._obj(x.matches["match_id"]),
                     x.matches["started_at"].to_numpy(np.int64)))
    t = f["match_id"].map(start).to_numpy(np.int64)
    m_starts = np.sort(pd.Series(t).groupby(f["match_id"].to_numpy()).first().to_numpy())
    cut = m_starts[int(np.floor(len(m_starts) * (1 - CAL_SHARE)))]
    fit_rows = t < cut
    cal_rows = ~fit_rows
    maps = sorted(set(f.loc[fit_rows, "map"]))

    # Score table on the fitting part; cross-fitted by time block for the
    # rows it is fitted on, so the learner does not see in-sample cells.
    b1 = _fit_b1(f, y, fit_rows)
    fm = m_starts[m_starts < cut]
    edges = [fm[int(len(fm) * k / B1_BLOCKS)] for k in range(1, B1_BLOCKS)] if len(fm) else []
    block = np.searchsorted(np.asarray(edges, np.int64), t, side="right")
    z_b1 = _b1_logit(b1, f)
    for k in range(B1_BLOCKS):
        inb = fit_rows & (block == k)
        rest = fit_rows & (block != k)
        if inb.any() and rest.any():
            z_b1[inb] = _b1_logit(_fit_b1(f, y, rest), f, inb)
    f["z_b1"] = z_b1

    model = MatchModel(design, b1, maps, _odd_cols(design, maps), _even_cols(design, maps))
    later = f["round_no"].to_numpy() > 0
    tr, ca = fit_rows & later, cal_rows & later
    xo_tr = _matrix(f, model.odd, maps, tr)
    y_tr = y[tr]
    xo_ca = _matrix(f, model.odd, maps, ca)
    y_ca = y[ca]
    say(f"  {design}: {int(tr.sum()):,} fitting states, {int(ca.sum()):,} calibration "
        f"states, {len(model.odd)} odd + {len(model.even)} even features")
    if design in ("MA-1", "MA-2"):
        o = _sorted_rows(xo_tr, y_tr)
        _permute_rows(xo_tr, o)
        y_tr = y_tr[o]
        xs, scale = _scaled_f32(xo_tr)
        del xo_tr
        model.scale, model.coef = scale, fit_logistic(xs, y_tr)
        del xs
        with _one_thread():
            z_ca = (xo_ca.astype(np.float64) / scale) @ model.coef
    else:
        xe_tr = _matrix(f, model.even, maps, tr)
        xe_ca = _matrix(f, model.even, maps, ca)
        zb_tr = f.loc[tr, "z_b1"].to_numpy()
        zb_ca = f.loc[ca, "z_b1"].to_numpy()
        # Both teams' view of every state: odd columns negated, label flipped.
        X = np.vstack([np.hstack([xo_tr, xe_tr]), np.hstack([-xo_tr, xe_tr])])
        del xo_tr, xe_tr
        Y = np.r_[y_tr, 1 - y_tr]
        init = np.r_[zb_tr, -zb_tr]
        o = _canonical(X, Y)
        X, Y, init = X[o], Y[o], init[o]
        Xc = np.vstack([np.hstack([xo_ca, xe_ca]), np.hstack([-xo_ca, xe_ca])])
        Yc = np.r_[y_ca, 1 - y_ca]
        initc = np.r_[zb_ca, -zb_ca]
        oc = _canonical(Xc, Yc)
        model.booster, model.n_trees = train_gbm(X, Y, init, Xc[oc], Yc[oc], initc[oc])
        del X, Xc
        g1 = model.booster.predict(np.hstack([xo_ca, xe_ca]), raw_score=True,
                                   num_iteration=model.n_trees)
        g2 = model.booster.predict(np.hstack([-xo_ca, xe_ca]), raw_score=True,
                                   num_iteration=model.n_trees)
        z_ca = zb_ca + 0.5 * (g1 - g2)
    oc = _canonical(z_ca[:, None], y_ca)
    model.temperature = _temperature(z_ca[oc], y_ca[oc]) if len(z_ca) else 1.0
    model.info = {"fit_states": int(tr.sum()), "cal_states": int(ca.sum()),
                  "cal_cut": int(cut), "n_trees": model.n_trees,
                  "temperature": model.temperature}
    say(f"  {design}: temperature {model.temperature:.4f}"
        + (f", {model.n_trees} trees" if model.n_trees else ""))
    return model
