"""Develop and produce the in-match models (stage 2). Train slice only.

    tools/inmatch_models.py select --kind match    # designs on inner-train, scored on inner-val
    tools/inmatch_models.py select --kind round
    tools/inmatch_models.py final --kind match --design MA-2   # or ML-1: fit on all train,
                                                              # write the candidate's files

`select` never reads a row at or after TRAIN_END. `final` fits on train and
writes predictions for the validation and dev-test states without scoring
them: no metric on those slices is computed here. Run both through
D:/tools/bin/with-bench-lock.sh, one at a time.

Pre-registration: D:/valwr/data/inmatch-models/PREREGISTRATION.txt.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from valwr.inmatch import baselines as bl  # noqa: E402
from valwr.inmatch import gate, live_model, match_model, round_model, split  # noqa: E402
from valwr.inmatch.gate import Inputs  # noqa: E402
from valwr.model import evaluate as mev  # noqa: E402
from valwr.model.holdout import TRAIN_END  # noqa: E402

WORK = Path("D:/valwr/data/inmatch-models")
CANDIDATES = Path("D:/valwr/inmatch-candidates")
PRIOR = CANDIDATES / "prior.parquet"
INNER_VAL_START = 1788739200          # 2026-09-07 00:00 UTC (pre-registered)
PREDICT_CHUNK = 4000                  # matches per predict call, as the gate does
DRAWS = 1000


def _log(msg: str) -> None:
    print(msg, flush=True)


class Peak:
    """Largest working set sampled while the block runs (and process peak)."""

    def __init__(self, label: str):
        import psutil
        self.label, self.proc, self.max = label, psutil.Process(), 0
        self._stop = threading.Event()

    def _run(self):
        while not self._stop.is_set():
            self.max = max(self.max, self.proc.memory_info().rss)
            self._stop.wait(0.5)

    def __enter__(self):
        self.t0 = time.time()
        self.max = self.proc.memory_info().rss
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._th.join()
        self.seconds = time.time() - self.t0
        self.gb = self.max / 2**30
        _log(f"  [{self.label}] {self.seconds / 60:.1f} min, peak working set "
             f"{self.gb:.2f} GB")


# --------------------------------------------------------------------------
# Loading (development rows, through split.load only)


def _matches(splits) -> pd.DataFrame:
    mi = split.load("match_index", splits, columns=["started_at", "map", "winner"])
    pr = pd.read_parquet(PRIOR, columns=["match_id", "p"])
    prior = dict(zip(pr["match_id"].astype(str), pr["p"].to_numpy(np.float64)))
    m = pd.DataFrame({"match_id": bl._obj(mi["match_id"]),
                      "started_at": mi["started_at"].to_numpy(np.int64),
                      "map": bl._obj(mi["map"]),
                      "winner": bl._obj(mi["winner"])})
    m["prior_blue"] = pd.Series(m["match_id"]).map(prior).to_numpy(np.float64)
    return m


def load_match_inputs(splits) -> tuple[Inputs, pd.DataFrame]:
    m = _matches(splits)
    r = split.load("rounds", splits, columns=[*match_model.ROUND_COLUMNS, "post_state_valid"])
    return assemble_match_inputs(m, r.drop(columns=["split"]))


def assemble_match_inputs(m: pd.DataFrame, r: pd.DataFrame) -> tuple[Inputs, pd.DataFrame]:
    """Model A's inputs from a match frame (match_id, started_at, map, winner,
    prior_blue) and the rounds: unplayed rounds removed, as the gate does; a
    state at every remaining round with a valid score state."""
    if m["prior_blue"].isna().any():
        raise RuntimeError(f"{int(m['prior_blue'].isna().sum())} matches lack a prior")
    r = match_model.played_rounds(r)                              # as the gate does
    st = r.loc[r["post_state_valid"].to_numpy(bool), ["match_id", "round_no"]]
    st = pd.DataFrame({"match_id": bl._obj(st["match_id"]),
                       "round_no": st["round_no"].to_numpy(np.int64)})
    lab = pd.DataFrame({"match_id": m["match_id"],
                        "y": (m["winner"] == "Blue").astype(np.int8)})
    x = Inputs(r, pd.DataFrame(), m.drop(columns=["winner"]), st)
    return x, lab


def load_round_inputs(splits, *, sample: bool,
                      whole_from: int | None = None) -> tuple[Inputs, pd.DataFrame]:
    """Rounds, events and the gate's state grid. With `sample`, only the
    states round_model.fit would train on (fit applies the same mask), except
    for matches starting at or after `whole_from`, which keep every state."""
    m = _matches(splits).drop(columns=["winner", "prior_blue"])
    r = split.load("rounds", splits, columns=round_model.ROUND_COLUMNS).drop(columns=["split"])
    e = split.load("events", splits, columns=round_model.EVENT_COLUMNS).drop(columns=["split"])
    return assemble_round_inputs(m, r, e, sample=sample, whole_from=whole_from)


def assemble_round_inputs(m: pd.DataFrame, r: pd.DataFrame, e: pd.DataFrame, *,
                          sample: bool, whole_from: int | None = None
                          ) -> tuple[Inputs, pd.DataFrame]:
    """Model B's inputs from a match frame and the rounds and events: unplayed
    rounds and their events removed, as the gate does; states on the gate's
    10 s grid."""
    r, e = round_model.drop_unplayed(r, e)                         # as the gate does
    grids = []
    mids = pd.unique(bl._obj(m["match_id"]))
    for lo in range(0, len(mids), 20000):
        part = set(mids[lo:lo + 20000])
        rr = r[gate._isin(r["match_id"], part)]
        ee = e[gate._isin(e["match_id"], part)]
        g = gate.round_state_grid(rr, ee)[["match_id", "round_no", "t_ms", "y"]]
        if sample:
            keep = round_model.sample_mask(g)
            if whole_from is not None:
                st_of = dict(zip(bl._obj(m["match_id"]), m["started_at"].to_numpy()))
                late = pd.Series(bl._obj(g["match_id"])).map(st_of).to_numpy() >= whole_from
                keep = keep | late
            g = g[keep]
        grids.append(g.reset_index(drop=True))
        del rr, ee
        gc.collect()
    g = pd.concat(grids, ignore_index=True)
    lab = g.drop_duplicates(["match_id", "round_no"])[["match_id", "round_no", "y"]]
    st = g[["match_id", "round_no", "t_ms"]]
    return Inputs(r, e, m, st), lab.reset_index(drop=True)


def time_split(x: Inputs, cut: int) -> tuple[set, set]:
    t = x.matches["started_at"].to_numpy(np.int64)
    ids = bl._obj(x.matches["match_id"])
    return set(ids[t < cut]), set(ids[t >= cut])


def predict_chunked(model, x: Inputs, keys) -> pd.DataFrame:
    by = x.states.groupby(bl._obj(x.states["match_id"]), sort=False).indices
    mids = list(by)
    out = []
    for lo in range(0, len(mids), PREDICT_CHUNK):
        part = mids[lo:lo + PREDICT_CHUNK]
        rows = np.concatenate([by[m] for m in part])
        sub = round_model.subset(x, set(part), x.states.iloc[rows])
        out.append(model.predict(sub)[keys + ["p"]])
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------
# Scoring on inner-val


def paired(d: np.ndarray, t: np.ndarray) -> dict:
    c = mev.cluster_mean_se(d, t, draws=DRAWS, seed=0)
    return {"gain": float(np.mean(d)), "se": c["se"], "se_day": c["se_day"],
            "se_block": c["se_block"], "n_days": c["n_days"], "n": int(len(d))}


def _ll(p, y):
    return gate.log_loss_rows(p, y)


def summary_rows(preds: dict, y, t, mids, groups: dict) -> list[dict]:
    """Per group label: log loss (clustered SE), AUC and the gate's ECE."""
    out = []
    for gname, glab in groups.items():
        glab = np.asarray(glab, dtype=object)
        for g in sorted(pd.unique(glab), key=str):
            sel = glab == g
            for name, p in preds.items():
                ps, ys = p[sel], y[sel]
                ll = _ll(ps, ys)
                c = mev.cluster_mean_se(ll, t[sel], draws=DRAWS, seed=0)
                out.append({"group_by": gname, "group": str(g), "model": name,
                            "n": int(sel.sum()),
                            "n_matches": int(len(np.unique(mids[sel]))),
                            "n_days": c["n_days"], "log_loss": float(ll.mean()),
                            "log_loss_se": c["se"], "auc": gate._auc(ys, ps),
                            "ece": gate.ece_equal_count(ys, ps)})
    return out


def _b1_prior_terms(b1, f: pd.DataFrame, x: Inputs) -> np.ndarray:
    """[odd B1 logit, prior logit] per state, float32 (Blue's view)."""
    prior = dict(zip(bl._obj(x.matches["match_id"]),
                     x.matches["prior_blue"].to_numpy(np.float64)))
    zp = match_model._logit(f["match_id"].map(prior).to_numpy(np.float64))
    return np.column_stack([match_model._b1_logit(b1, f), zp]).astype(np.float32)


def select_match(args) -> dict:
    x, lab = load_match_inputs(["train"])
    tr_ids, va_ids = time_split(x, INNER_VAL_START)
    xtr = round_model.subset(x, tr_ids)
    xva = round_model.subset(x, va_ids)
    del x
    gc.collect()
    _log(f"inner-train {len(tr_ids):,} matches / {len(xtr.states):,} states; "
         f"inner-val {len(va_ids):,} / {len(xva.states):,}")
    res = {"kind": "match", "inner_train_matches": len(tr_ids),
           "inner_val_matches": len(va_ids), "designs": {}}
    preds = {}
    # Reference: B1 refitted on inner-train (Blue's view; it mirrors itself).
    f_tr = match_model.round_features(xtr.rounds)
    f_tr = xtr.states.merge(f_tr, on=["match_id", "round_no"], how="left")
    ytr = f_tr["match_id"].map(dict(zip(lab["match_id"], lab["y"]))).to_numpy(np.float64)
    b1 = match_model._fit_b1(f_tr, ytr)
    # Reference 2 (the gate's "B1 + prior" baseline, added after the
    # pre-registration when the gate contract changed): logistic on B1's
    # logit and the prior's logit, fitted on all inner-train states.
    bp = _b1_prior_terms(b1, f_tr, xtr)
    bp_coef = match_model.fit_logistic(bp, ytr, c=1e4)
    res["b1_prior_coef"] = {"z_b1": float(bp_coef[0]), "z_prior": float(bp_coef[1])}
    del f_tr, bp
    f_va = match_model.round_features(xva.rounds)
    f_va = xva.states.merge(f_va, on=["match_id", "round_no"], how="left")
    preds["B1"] = b1.predict_frame(pd.DataFrame({
        "own": f_va["sb"].to_numpy(np.int64), "opp": f_va["sr"].to_numpy(np.int64),
        "attacking": f_va["a"].to_numpy() > 0, "map": f_va["map"].to_numpy(object)}))
    preds["B1+prior"] = 1.0 / (1.0 + np.exp(-(_b1_prior_terms(b1, f_va, xva)
                                               .astype(np.float64) @ bp_coef)))
    # The gate's second baseline: B1 and the prior, both for the perspective
    # team, added at weight 1 (nothing learned on train-era priors).
    mids_va = bl._obj(f_va["match_id"])
    blue_va = bl.perspective_is_blue(mids_va)
    sb, sr = f_va["sb"].to_numpy(np.int64), f_va["sr"].to_numpy(np.int64)
    att_blue = f_va["a"].to_numpy() > 0
    b1_persp = b1.predict_frame(pd.DataFrame({
        "own": np.where(blue_va, sb, sr), "opp": np.where(blue_va, sr, sb),
        "attacking": np.where(blue_va, att_blue, ~att_blue),
        "map": f_va["map"].to_numpy(object)}))
    pr_blue = pd.Series(mids_va).map(dict(zip(bl._obj(xva.matches["match_id"]),
                                              xva.matches["prior_blue"].to_numpy(np.float64))))
    pr_persp = np.where(blue_va, pr_blue.to_numpy(np.float64), 1 - pr_blue.to_numpy(np.float64))
    p_one = 1.0 / (1.0 + np.exp(-(match_model._logit(b1_persp) + match_model._logit(pr_persp))))
    preds["B1+prior@1"] = np.where(blue_va, p_one, 1 - p_one)          # back to Blue's view
    # The gate's third baseline: B1 logit + w x prior logit, w fitted on the
    # judged rows themselves (here: the inner-val close states), an oracle
    # weight in the baseline's favour. Newton's method on the one weight.
    zb, zp = match_model._logit(b1_persp), match_model._logit(pr_persp)
    yb_va = f_va["match_id"].map(dict(zip(lab["match_id"], lab["y"]))).to_numpy(np.float64)
    y_persp = np.where(blue_va, yb_va, 1 - yb_va)
    cl = np.abs(sb - sr) <= gate.CLOSE_MAX_DIFF
    w = 0.0
    for _ in range(100):
        q = 1.0 / (1.0 + np.exp(-(zb[cl] + w * zp[cl])))
        step = float(np.sum(zp[cl] * (y_persp[cl] - q)) / np.sum(zp[cl] ** 2 * q * (1 - q)))
        w += step
        if abs(step) < 1e-12:
            break
    res["oracle_prior_weight"] = w
    p_or = 1.0 / (1.0 + np.exp(-(zb + w * zp)))
    preds["B1+prior@oracle"] = np.where(blue_va, p_or, 1 - p_or)      # back to Blue's view
    designs = args.designs.split(",") if args.designs else match_model.DESIGNS
    for d in designs:
        with Peak(f"fit {d}") as pk:
            fitter = live_model.fit if d == live_model.DESIGN else match_model.fit
            model = fitter(xtr, lab, d, log=_log)
        with Peak(f"predict {d}") as pq_:
            p = predict_chunked(model, xva, ["match_id", "round_no"])
        p = xva.states.merge(p, on=["match_id", "round_no"], how="left")["p"].to_numpy()
        preds[d] = p
        res["designs"][d] = {"fit_min": pk.seconds / 60, "fit_peak_gb": pk.gb,
                             "predict_min": pq_.seconds / 60, "predict_peak_gb": pq_.gb,
                             **model.info,
                             "coef": None if model.coef is None else
                             dict(zip(model.odd, map(float, model.coef)))}
        del model
        gc.collect()
    # Score in the gate's perspective: one fixed team per match.
    mids = bl._obj(xva.states["match_id"])
    blue = bl.perspective_is_blue(mids)
    yb = f_va["match_id"].map(dict(zip(lab["match_id"], lab["y"]))).to_numpy(np.float64)
    y = np.where(blue, yb, 1 - yb)
    c = {k: np.where(blue, v, 1 - v) for k, v in preds.items()}
    t = xva.matches.set_index("match_id")["started_at"].reindex(mids).to_numpy(np.int64)
    diff = np.abs(f_va["sb"].to_numpy() - f_va["sr"].to_numpy())
    close = diff <= gate.CLOSE_MAX_DIFF
    rn = f_va["sb"].to_numpy() + f_va["sr"].to_numpy()
    rp = np.where(f_va["round_no"].to_numpy() >= 24, "OT", bl.bucket(rn, bl.RP_BUCKETS))
    groups = {"pooled": np.full(len(y), "all", dtype=object),
              "close": np.where(close, "close", "not close"),
              "rounds_played": rp,
              "abs_score_diff": bl.bucket(diff, bl.DIFF_BUCKETS)}
    # Unplayed rounds (a surrender's padding) never reach this point:
    # load_match_inputs removes them, as the gate does.
    if not xva.rounds["post_played"].astype(bool).all():
        raise AssertionError("an unplayed round reached the inner-val scoring")
    res["table"] = summary_rows(c, y, t, mids, groups)
    later = f_va["round_no"].to_numpy() > 0
    comps = {}
    for a_, b_ in (("B1", "B1+prior"), ("B1", "B1+prior@1"), ("B1", "MA-1"),
                   ("B1+prior", "MA-1"), ("B1+prior", "MA-2"), ("B1+prior", "MA-3"),
                   ("B1+prior@1", "MA-1"), ("B1+prior@1", "MA-2"), ("B1+prior@1", "MA-3"),
                   ("B1+prior@oracle", "MA-1"), ("B1+prior@oracle", "MA-2"),
                   ("B1+prior@oracle", "MA-3"),
                   ("MA-1", "MA-2"), ("MA-2", "MA-3")):
        if a_ not in c or b_ not in c:
            continue
        d_all = _ll(c[a_], y) - _ll(c[b_], y)
        comps[f"{b_} vs {a_}"] = {
            "close": paired(d_all[close], t[close]),
            "all": paired(d_all, t),
            "close_after_round0": paired(d_all[close & later], t[close & later])}
    res["paired"] = comps
    out = pd.DataFrame({"match_id": mids, "round_no": f_va["round_no"].to_numpy(np.int64),
                        "started_at": t, "y_blue": yb,
                        **{f"p_{k}": v.astype(np.float64) for k, v in preds.items()}})
    out.to_parquet(WORK / f"select_match{args.tag}.inner_val.parquet", index=False)
    return res


def select_round(args) -> dict:
    x, lab = load_round_inputs(["train"], sample=True, whole_from=INNER_VAL_START)
    tr_ids, va_ids = time_split(x, INNER_VAL_START)
    xtr = round_model.subset(x, tr_ids, x.states[round_model.sample_mask(x.states)])
    xva = round_model.subset(x, va_ids)
    del x
    gc.collect()
    _log(f"inner-train {len(tr_ids):,} matches / {len(xtr.states):,} sampled states; "
         f"inner-val {len(va_ids):,} / {len(xva.states):,} states")
    res = {"kind": "round", "inner_train_matches": len(tr_ids),
           "inner_val_matches": len(va_ids), "designs": {}}
    # Reference: the gate's situation table (+ R1 at t = 0), refitted on inner-train.
    key = ["match_id", "round_no"]
    ytr_s = xtr.states[key].merge(lab, on=key, how="left")["y"].to_numpy()
    sit_tr = gate.state_situation(xtr.events, xtr.states)
    table = gate.SituationTable().fit(sit_tr, ytr_s)
    del sit_tr
    sit_va = gate.state_situation(xva.events, xva.states)
    p_tab = table.predict(sit_va)
    r1 = bl.EconLogit().fit(_round_rows(xtr))
    rva = _round_rows(xva)
    r1p = xva.states[key].merge(
        pd.DataFrame({"match_id": bl._obj(rva["match_id"]),
                      "round_no": rva["round_no"].to_numpy(np.int64),
                      "r1": r1.predict(rva)}), on=key, how="left")["r1"].to_numpy()
    start = xva.states["t_ms"].to_numpy() == 0
    preds = {"table+R1": np.where(start, r1p, p_tab)}
    for d in round_model.DESIGNS:
        with Peak(f"fit {d}") as pk:
            model = round_model.fit(xtr, lab, d, log=_log)
        with Peak(f"predict {d}") as pq_:
            p = predict_chunked(model, xva, ["match_id", "round_no", "t_ms"])
        preds[d] = xva.states.merge(p, on=["match_id", "round_no", "t_ms"],
                                    how="left")["p"].to_numpy()
        res["designs"][d] = {"fit_min": pk.seconds / 60, "fit_peak_gb": pk.gb,
                             "predict_min": pq_.seconds / 60, "predict_peak_gb": pq_.gb,
                             **{k: v for k, v in model.info.items()}}
        del model
        gc.collect()
    y = xva.states[key].merge(lab, on=key, how="left")["y"].to_numpy(np.float64)
    mids = bl._obj(xva.states["match_id"])
    t = xva.matches.set_index("match_id")["started_at"].reindex(mids).to_numpy(np.int64)
    tb = gate.time_bucket(xva.states["t_ms"])
    groups = {"pooled": np.full(len(y), "all", dtype=object), "t_bucket": tb}
    res["table"] = summary_rows(preds, y, t, mids, groups)
    comps = {}
    for a_, b_ in (("table+R1", "MB-1"), ("table+R1", "MB-2"), ("MB-1", "MB-2")):
        d_all = _ll(preds[a_], y) - _ll(preds[b_], y)
        comps[f"{b_} vs {a_}"] = {"all": paired(d_all, t), **{
            f"bucket {lab_}": paired(d_all[tb == lab_], t[tb == lab_])
            for lab_ in bl.bucket_order(gate.TIME_BUCKETS) if (tb == lab_).any()}}
    res["paired"] = comps
    return res


def _round_rows(x: Inputs) -> pd.DataFrame:
    """bl.round_rows' frame for EconLogit, built from x.rounds."""
    r = x.rounds
    keep = (pd.Series(r["post_played"]).astype("boolean").fillna(False).to_numpy(bool)
            & pd.Series(bl._obj(r["post_winner"])).notna().to_numpy())
    r = r[keep]
    att_blue = bl._obj(r["attacker"]) == "Blue"

    def side(col, attacking):
        b = r[f"blue_{col}"].to_numpy(np.float64)
        d = r[f"red_{col}"].to_numpy(np.float64)
        return np.where(att_blue == attacking, b, d)
    sb = r["score_blue_before"].to_numpy(np.int64)
    sr = r["score_red_before"].to_numpy(np.int64)
    return pd.DataFrame({
        "match_id": bl._obj(r["match_id"]), "started_at": r["started_at"].to_numpy(),
        "map": pd.Categorical(bl._obj(r["map"])), "round_no": r["round_no"].to_numpy(),
        "att_score": np.where(att_blue, sb, sr), "def_score": np.where(att_blue, sr, sb),
        "att_loadout": side("loadout", True), "def_loadout": side("loadout", False),
        "att_remaining": side("remaining", True), "def_remaining": side("remaining", False),
        "econ_n": (r["blue_econ_n"].to_numpy() + r["red_econ_n"].to_numpy()),
        "y": (bl._obj(r["post_winner"]) == bl._obj(r["attacker"])).astype(np.int8)})


# --------------------------------------------------------------------------
# The candidate's files


def final(args) -> dict:
    kind = args.kind
    if kind == "match":
        xtr, lab = load_match_inputs(["train"])
    else:
        xtr, lab = load_round_inputs(["train"], sample=True)

    def split_inputs(sp):
        return load_match_inputs([sp])[0] if kind == "match" else \
            load_round_inputs([sp], sample=False)[0]
    return write_candidate(kind, args.design, xtr, lab, split_inputs, CANDIDATES)


def write_candidate(kind: str, design: str, xtr: Inputs, lab: pd.DataFrame,
                    split_inputs, out_dir: Path) -> dict:
    """Fit `design` on the training inputs, predict the validation and
    dev-test inputs (split_inputs("val"), split_inputs("test")), and write the
    candidate's three files into out_dir: <kind>_<design>.predictions.parquet,
    .train_ids.txt and .model.pkl. The real candidate files come from here
    (final), and so do the synthetic ones the tests judge."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = gate.KEYS[kind]
    fitter = (live_model.fit if design == live_model.DESIGN else
              match_model.fit if kind == "match" else round_model.fit)
    ids = sorted(set(bl._obj(xtr.matches["match_id"])))
    if int(xtr.matches["started_at"].max()) >= TRAIN_END:
        raise AssertionError("a training match at or after TRAIN_END")
    with Peak("fit, all train") as pk:
        model = fitter(xtr, lab, design, log=_log)
    del xtr, lab
    gc.collect()
    out = {"kind": kind, "design": design, "n_train": len(ids), "fit_min": pk.seconds / 60,
           "fit_peak_gb": pk.gb, **model.info}
    preds = []
    for sp in ("val", "test"):
        x = split_inputs(sp)
        with Peak(f"predict {sp}") as pq_:
            preds.append(predict_chunked(model, x, keys))
        out[f"predict_{sp}_min"], out[f"predict_{sp}_peak_gb"] = pq_.seconds / 60, pq_.gb
        out[f"n_{sp}_states"] = len(x.states)
        del x
        gc.collect()
    p = pd.concat(preds, ignore_index=True)
    stem = f"{kind}_{design}"
    p.to_parquet(out_dir / f"{stem}.predictions.parquet", index=False)
    (out_dir / f"{stem}.train_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    import pickle
    with open(out_dir / f"{stem}.model.pkl", "wb") as fh:
        pickle.dump(model, fh)
    _log(f"wrote {stem}: {len(p):,} predictions, {len(ids):,} training ids")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="inmatch_models")
    ap.add_argument("step", choices=["select", "final"])
    ap.add_argument("--kind", choices=["match", "round"], required=True)
    ap.add_argument("--design", default=None)
    ap.add_argument("--designs", default=None,
                    help="select: comma-separated subset of the designs")
    ap.add_argument("--prior", type=Path, default=None,
                    help="prior table to use instead of the candidate's")
    ap.add_argument("--tag", default="", help="suffix for the result files")
    args = ap.parse_args(argv)
    if args.prior is not None:
        global PRIOR
        PRIOR = args.prior
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.step == "select":
        res = select_match(args) if args.kind == "match" else select_round(args)
        path = WORK / f"select_{args.kind}{args.tag}.json"
    else:
        res = final(args)
        path = WORK / f"final_{args.kind}_{args.design}{args.tag}.json"
    res["minutes"] = (time.time() - t0) / 60
    import psutil
    mem = psutil.Process().memory_info()            # peak_wset is Windows only
    res["process_peak_gb"] = getattr(mem, "peak_wset", mem.rss) / 2**30
    path.write_text(json.dumps(res, indent=1, default=float))
    _log(f"wrote {path} ({res['minutes']:.1f} min, process peak "
         f"{res['process_peak_gb']:.2f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
