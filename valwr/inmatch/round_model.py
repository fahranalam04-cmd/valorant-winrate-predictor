"""Model B: P(the attackers win the round) at the gate's in-round states.

OFFLINE ONLY. Its inputs -- who is alive, whether and where the spike is
planted, who drew first blood -- come from the kill and plant events of a
finished match. The live client this project reads exposes none of them, so
this model is for replay analysis, never a live feature (docs/INMATCH.md).

States are the gate's: `gate.round_state_grid` (every 10 s of round time while
the round is not visibly over). A feature at (round, t) uses the round-start
columns of that round and its events at or before t; alive counts and the
planted flag come from `gate.state_situation`, the gate's own computation.

Reproducibility follows match_model: nothing depends on a match id except to
join, time only orders matches, training rows are put in a canonical order
before fitting, and LightGBM runs single-threaded and deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from valwr.inmatch import baselines as bl
from valwr.inmatch import gate
from valwr.inmatch.match_model import (CAL_SHARE, _check_unique_rounds, _num,
                                       _one_thread, _permute_rows, _scaled_f32,
                                       _sorted_rows, fit_logistic, played_rounds,
                                       train_gbm)

OFFLINE_ONLY = True
DESIGNS = ("MB-1", "MB-2")
SAMPLE_EVERY = 3          # training keeps states with (t_ms/10 s + round_no) % 3 == 0
SITES = ("A", "B", "C")

ROUND_COLUMNS = ["match_id", "round_no", "started_at", "map", "attacker",
                 "score_blue_before", "score_red_before",
                 *(f"{t}_{k}" for t in ("blue", "red")
                   for k in ("loadout", "remaining", "rifles", "heavy_armor", "armor",
                             "econ_n")),
                 "post_played", "post_winner"]
EVENT_COLUMNS = ["match_id", "round_no", "t_ms", "kind", "victim_team", "victim_slot",
                 "attacker", "site"]

ECON = ("loadout", "remaining", "rifles", "heavy_armor", "armor")


def sample_mask(states: pd.DataFrame) -> np.ndarray:
    """The training sample: deterministic and free of match ids."""
    k = states["t_ms"].to_numpy(np.int64) // gate.STATE_STEP_MS \
        + states["round_no"].to_numpy(np.int64)
    return k % SAMPLE_EVERY == 0


def state_features(x, states: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per state (row-aligned with `states`, default x.states)."""
    st = x.states if states is None else states
    st = pd.DataFrame({"match_id": bl._obj(st["match_id"]),
                       "round_no": st["round_no"].to_numpy(np.int64),
                       "t_ms": st["t_ms"].to_numpy(np.int64)})
    ev = x.events
    if len(ev):
        ev = pd.DataFrame({"match_id": bl._obj(ev["match_id"]),
                           "round_no": ev["round_no"].to_numpy(np.int64),
                           "t_ms": pd.to_numeric(ev["t_ms"], errors="coerce").to_numpy(),
                           "kind": bl._obj(ev["kind"]),
                           "victim_team": bl._obj(ev["victim_team"]),
                           "victim_slot": pd.to_numeric(ev["victim_slot"], errors="coerce")
                           .to_numpy(),
                           "attacker": bl._obj(ev["attacker"]),
                           "site": bl._obj(ev["site"])})
    else:
        ev = pd.DataFrame({c: pd.Series([], dtype=object) for c in EVENT_COLUMNS})
    sit = gate.state_situation(ev, st)
    f = pd.DataFrame({"alive_att": sit["alive_att"].to_numpy(np.int64),
                      "alive_def": sit["alive_def"].to_numpy(np.int64),
                      "planted": sit["planted"].to_numpy(bool)})
    t = st["t_ms"].to_numpy(np.int64)
    keys = ["match_id", "round_no"]

    # First plant (time, site) and first kill (time, victim side) per round.
    pl = ev[ev["kind"] == "plant"].sort_values("t_ms", kind="stable")
    pl = pl.drop_duplicates(keys)[[*keys, "t_ms", "site"]].rename(
        columns={"t_ms": "plant_t", "site": "plant_site"})
    ki = ev[ev["kind"] == "kill"].copy()
    ki["victim_att"] = ki["victim_team"].to_numpy(object) == ki["attacker"].to_numpy(object)
    ki = ki.sort_values(["t_ms", "victim_att"], kind="stable").drop_duplicates(keys)
    ki = ki[[*keys, "t_ms", "victim_att"]].rename(columns={"t_ms": "fk_t"})
    j = st[keys].merge(pl, on=keys, how="left").merge(ki, on=keys, how="left")
    plant_t = j["plant_t"].to_numpy(np.float64)
    planted = f["planted"].to_numpy()
    f["since_plant"] = np.where(planted, (t - np.nan_to_num(plant_t)) / 1000.0, 0.0)
    site = j["plant_site"].to_numpy(object)
    for s in SITES:
        f[f"site_{s}"] = (planted & (site == s)).astype(np.float64)
    fk = j["fk_t"].to_numpy(np.float64) <= t
    va = j["victim_att"].to_numpy(object)
    f["first_blood"] = np.where(fk, np.where(va == True, -1.0, 1.0), 0.0)  # noqa: E712
    f["t_s"] = t / 1000.0

    # Round-start columns of the round, from the attackers' side.
    r = x.rounds
    rr = pd.DataFrame({"match_id": bl._obj(r["match_id"]),
                       "round_no": r["round_no"].to_numpy(np.int64)})
    _check_unique_rounds(rr)
    att_blue = bl._obj(r["attacker"]) == "Blue"
    for k in ECON:
        b, d = _num(r[f"blue_{k}"]), _num(r[f"red_{k}"])
        rr[f"att_{k}"] = np.where(att_blue, b, d)
        rr[f"def_{k}"] = np.where(att_blue, d, b)
    rr["econ_ok"] = ((_num(r["blue_econ_n"]) + _num(r["red_econ_n"])) >= 10).astype(float)
    sb, sr = _num(r["score_blue_before"]), _num(r["score_red_before"])
    rr["att_score"] = np.where(att_blue, sb, sr)
    rr["def_score"] = np.where(att_blue, sr, sb)
    rr["map"] = bl._obj(r["map"])
    j = st[keys].merge(rr, on=keys, how="left")
    if j["att_score"].isna().any():
        raise ValueError("a state has no round row")
    for c in rr.columns[2:]:
        f[c] = j[c].to_numpy()
    for k in ("loadout", "remaining"):
        f[f"att_{k}"] /= 1000.0
        f[f"def_{k}"] /= 1000.0
    rn = st["round_no"].to_numpy()
    f["pistol"] = np.isin(rn, (0, 12)).astype(np.float64)
    f["ot"] = (rn >= 24).astype(np.float64)
    return f


RAW = ["alive_att", "alive_def", "planted", "since_plant", *(f"site_{s}" for s in SITES),
       "first_blood", "t_s", *(f"{s}_{k}" for k in ECON for s in ("att", "def")),
       "econ_ok", "att_score", "def_score", "pistol", "ot"]


def _cells():
    return [(a, d, p) for a in range(1, 6) for d in range(1, 6) for p in (0, 1)]


def n_columns(design: str, maps: list[str]) -> int:
    return len(RAW) + len(maps) if design == "MB-2" else len(_cells()) + 12


def design_matrix(f: pd.DataFrame, design: str, maps: list[str],
                  out: np.ndarray | None = None) -> np.ndarray:
    """float32 design matrix of the feature frame `f`, written into `out`
    (preallocated, row-aligned with f) when given."""
    n = len(f)
    X = np.empty((n, n_columns(design, maps)), np.float32) if out is None else out
    if design == "MB-2":
        for j, c in enumerate(RAW):
            X[:, j] = f[c].to_numpy(np.float32)
        code = pd.Categorical(f["map"].to_numpy(object), categories=maps).codes
        for k in range(len(maps)):
            X[:, len(RAW) + k] = code == k
        return X
    aa = f["alive_att"].to_numpy()
    ad = f["alive_def"].to_numpy()
    pl = f["planted"].to_numpy().astype(int)
    for j, (a, d, p) in enumerate(_cells()):
        X[:, j] = (aa == a) & (ad == d) & (pl == p)
    ts = f["t_s"].to_numpy(np.float32) / 100.0
    sp = f["since_plant"].to_numpy(np.float32) / 45.0
    ok = f["econ_ok"].to_numpy(np.float32)
    dl = (f["att_loadout"] - f["def_loadout"]).to_numpy(np.float32) * ok
    dr = (f["att_remaining"] - f["def_remaining"]).to_numpy(np.float32) * ok
    drf = (f["att_rifles"] - f["def_rifles"]).to_numpy(np.float32) * ok
    dh = (f["att_heavy_armor"] - f["def_heavy_armor"]).to_numpy(np.float32) * ok
    start = (f["t_s"].to_numpy() == 0).astype(np.float32)
    pis = f["pistol"].to_numpy(np.float32)
    rest = [ts, ts * ts, ts * pl, sp, sp * sp, dl, dr, drf, dh, dl * start, dl * pis,
            f["first_blood"].to_numpy(np.float32) * (1 - pl)]
    for j, v in enumerate(rest):
        X[:, len(_cells()) + j] = v
    return X


@dataclass
class RoundModel:
    design: str
    maps: list
    scale: np.ndarray | None = None
    coef: np.ndarray | None = None
    booster: object = None
    n_trees: int = 0
    platt: tuple = (1.0, 0.0)
    info: dict = field(default_factory=dict)

    def z(self, f: pd.DataFrame) -> np.ndarray:
        X = design_matrix(f, self.design, self.maps)
        if self.design == "MB-1":
            with _one_thread():
                return (X.astype(np.float64) / self.scale) @ self.coef
        return self.booster.predict(X, raw_score=True, num_iteration=self.n_trees)

    def predict(self, x) -> pd.DataFrame:
        f = state_features(x)
        a, b = self.platt
        p = 1.0 / (1.0 + np.exp(-(a * self.z(f) + b)))
        return pd.DataFrame({"match_id": x.states["match_id"].to_numpy(),
                             "round_no": x.states["round_no"].to_numpy(np.int64),
                             "t_ms": x.states["t_ms"].to_numpy(np.int64), "p": p})


FIT_CHUNK_MATCHES = 4000


def drop_unplayed(rounds: pd.DataFrame, events: pd.DataFrame
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rounds never played (a surrender's padding) and any events on them
    removed, as the gate does for every candidate: the rounds through the
    gate's filter (match_model.played_rounds, gate.PHANTOM_FILTER)."""
    played = rounds["post_played"].astype("boolean").fillna(True).to_numpy(bool)
    if played.all():
        return rounds.reset_index(drop=True), events
    gone = rounds.loc[~played, ["match_id", "round_no"]]
    if len(events):
        gk = pd.MultiIndex.from_arrays([bl._obj(gone["match_id"]),
                                        gone["round_no"].to_numpy(np.int64)])
        idx = np.flatnonzero(gate._isin(events["match_id"], set(bl._obj(gone["match_id"]))))
        ek = pd.MultiIndex.from_arrays([bl._obj(events["match_id"].iloc[idx]),
                                        events["round_no"].iloc[idx].to_numpy(np.int64)])
        drop = idx[ek.isin(gk)]
        if len(drop):
            keep = np.ones(len(events), bool)
            keep[drop] = False
            events = events[keep].reset_index(drop=True)
    return played_rounds(rounds), events


def subset(x, mids, states: pd.DataFrame | None = None):
    """The inputs of the matches `mids` only."""
    from valwr.inmatch.gate import Inputs, _isin
    st = x.states if states is None else states

    def cut(df):
        return df[_isin(df["match_id"], mids)].reset_index(drop=True) if len(df) else df
    return Inputs(cut(x.rounds), cut(x.events), cut(x.matches), cut(st))


def _features_chunked(x, states: pd.DataFrame) -> pd.DataFrame:
    """state_features for `states`, a block of matches at a time (bounded
    memory), row-aligned with `states`."""
    mids = pd.unique(bl._obj(states["match_id"]))
    if len(mids) <= FIT_CHUNK_MATCHES:
        return state_features(x, states)
    codes = pd.Series(bl._obj(states["match_id"])).map(
        {m: i // FIT_CHUNK_MATCHES for i, m in enumerate(mids)}).to_numpy()
    parts, where = [], []
    for k in range(int(codes.max()) + 1):
        rows = np.flatnonzero(codes == k)
        sub = subset(x, mids[k * FIT_CHUNK_MATCHES:(k + 1) * FIT_CHUNK_MATCHES],
                     states.iloc[rows])
        parts.append(state_features(sub))
        where.append(rows)
    f = pd.concat(parts, ignore_index=True)
    order = np.empty(len(f), np.int64)
    order[np.concatenate(where)] = np.arange(len(f))
    return f.iloc[order].reset_index(drop=True)


def _design_chunked(x, states: pd.DataFrame, design: str, maps: list[str]) -> np.ndarray:
    """design_matrix(state_features(x, states)), built a block of matches at a
    time into one preallocated float32 array row-aligned with `states`: no
    feature frame for all the states ever exists. Rows of the rounds, events
    and matches are assigned to blocks once (a stable sort, so each block
    keeps their original order), not rescanned per block."""
    from valwr.inmatch.gate import Inputs
    X = np.empty((len(states), n_columns(design, maps)), np.float32)
    codes, mids = pd.factorize(bl._obj(states["match_id"]))
    n_blocks = (len(mids) + FIT_CHUNK_MATCHES - 1) // FIT_CHUNK_MATCHES
    index = pd.Index(mids)

    def block_of(ids) -> np.ndarray:
        c = index.get_indexer(bl._obj(ids))
        return np.where(c >= 0, c // FIT_CHUNK_MATCHES, n_blocks).astype(np.int32)

    def by_block(df):
        if not len(df):
            return None, None
        m = df["match_id"]
        if isinstance(m.dtype, pd.CategoricalDtype):
            # Look up the few categories, not millions of rows.
            per_cat = np.append(block_of(m.cat.categories), np.int32(n_blocks))
            b = per_cat[m.cat.codes.to_numpy()]                 # code -1 -> last
        else:
            b = block_of(m)                                      # no state: never used
        order = np.argsort(b, kind="stable")
        return order, np.searchsorted(b[order], np.arange(n_blocks + 1))
    parts = {k: by_block(getattr(x, k)) for k in ("rounds", "events", "matches")}
    s_block = codes // FIT_CHUNK_MATCHES
    s_order = np.argsort(s_block, kind="stable")
    s_bounds = np.searchsorted(s_block[s_order], np.arange(n_blocks + 1))

    def cut(name, k):
        df = getattr(x, name)
        order, bounds = parts[name]
        if order is None:
            return df
        return df.iloc[order[bounds[k]:bounds[k + 1]]].reset_index(drop=True)
    for k in range(n_blocks):
        rows = s_order[s_bounds[k]:s_bounds[k + 1]]
        sub = Inputs(cut("rounds", k), cut("events", k), cut("matches", k),
                     states.iloc[rows].reset_index(drop=True))
        X[rows] = design_matrix(state_features(sub), design, maps)
        del sub
    return X


def _platt(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    from scipy.optimize import minimize

    def fg(w):
        q = w[0] * z + w[1]
        s = 1.0 / (1.0 + np.exp(-q)) - y
        return float(np.sum(np.logaddexp(0.0, q) - y * q)), np.array([s @ z, s.sum()])
    res = minimize(fg, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B",
                   options={"gtol": 1e-10, "ftol": 1e-15, "maxiter": 1000})
    return float(res.x[0]), float(res.x[1])


def fit(x, labels: pd.DataFrame, design: str = "MB-2", *, log=None) -> RoundModel:
    """Fit on a deterministic third of the states of `x`, targets from
    `labels` (match_id, round_no, y = attackers won). The last CAL_SHARE of
    the matches by start time is held out for early stopping and Platt."""
    if design not in DESIGNS:
        raise ValueError(f"design must be one of {DESIGNS}")
    say = log or (lambda *_: None)
    keep = sample_mask(x.states)
    st = x.states.loc[keep, ["match_id", "round_no", "t_ms"]].reset_index(drop=True)
    lab = pd.DataFrame({"match_id": bl._obj(labels["match_id"]),
                        "round_no": labels["round_no"].to_numpy(np.int64),
                        "y": labels["y"].to_numpy(np.float64)})
    key = pd.DataFrame({"match_id": bl._obj(st["match_id"]),
                        "round_no": st["round_no"].to_numpy(np.int64)})
    y = key.merge(lab, on=["match_id", "round_no"], how="left")["y"].to_numpy(np.float64)
    del lab
    if np.isnan(y).any():
        raise ValueError("a training state's round has no label")
    start = dict(zip(bl._obj(x.matches["match_id"]),
                     x.matches["started_at"].to_numpy(np.int64)))
    t = key["match_id"].map(start).to_numpy(np.int64)
    m_starts = np.sort(np.array(list({m: start[m] for m in key["match_id"].unique()}
                                     .values()), np.int64))
    cut = m_starts[int(np.floor(len(m_starts) * (1 - CAL_SHARE)))]
    tr = t < cut
    # The maps of the fitting states, from the rounds' own map column.
    map_of = dict(zip(bl._obj(x.rounds["match_id"]), bl._obj(x.rounds["map"])))
    maps = sorted(set(key.loc[tr, "match_id"].map(map_of)))
    del key, t
    model = RoundModel(design, maps)
    X = _design_chunked(x, st, design, maps)
    del st
    # Fitting rows first, each part in a canonical order of its own values.
    o = _sorted_rows(X, y, (~tr).astype(np.int8))
    n_tr = int(tr.sum())
    _permute_rows(X, o)
    y = y[o]
    del o
    Xtr, Xca, ytr, yca = X[:n_tr], X[n_tr:], y[:n_tr], y[n_tr:]
    say(f"  {design}: {len(ytr):,} fitting states, {len(yca):,} calibration states, "
        f"{Xtr.shape[1]} features")
    if design == "MB-1":
        Xtr = np.hstack([Xtr, np.ones((len(Xtr), 1), np.float32)])
        del X
        xs, scale = _scaled_f32(Xtr)
        del Xtr
        coef = fit_logistic(xs, ytr)
        del xs
        model.scale, model.coef = scale[:-1], coef[:-1]
        bias = coef[-1] / scale[-1]
        with _one_thread():
            z_ca = (Xca.astype(np.float64) / model.scale) @ model.coef + bias
        a, b = _platt(z_ca, yca)
        model.platt = (a, a * bias + b)
    else:
        base = float(np.log(ytr.mean() / (1 - ytr.mean())))
        model.booster, model.n_trees = train_gbm(
            Xtr, ytr, np.full(len(ytr), base), Xca, yca, np.full(len(yca), base))
        z_ca = model.booster.predict(Xca, raw_score=True, num_iteration=model.n_trees)
        # The booster's raw score excludes the init score; Platt absorbs it.
        model.platt = _platt(z_ca + base, yca)
        a, b = model.platt
        model.platt = (a, a * base + b)
    model.info = {"fit_states": int(len(ytr)), "cal_states": int(len(yca)),
                  "cal_cut": int(cut), "n_trees": model.n_trees, "platt": model.platt}
    say(f"  {design}: platt {model.platt[0]:.4f}, {model.platt[1]:+.4f}"
        + (f", {model.n_trees} trees" if model.n_trees else ""))
    return model

