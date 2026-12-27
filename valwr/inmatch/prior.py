"""A time-forward pre-match prior for the in-match match model.

Every match gets P(Blue wins) from the committed pre-match pipeline
(valwr.features.build, feature set v1; valwr.model.train.fit_logistic), fitted
only on matches that started before it. Nothing outside this package is
changed; the pipeline is called as a library.

Train-era matches. The pre-match features need population norms and a
shrinkage prior; the committed matrix fits those through TRAIN_END, which is
after most train matches. So the train-era features are rebuilt with
`norms_as_of = C1` (the first fold cutoff): every population statistic then
predates every match that receives a fitted prior. Expanding folds: the
fold-k logistic is fitted on rows starting before cutoff k - GAP (a match that
starts just before the cutoff may end after it) and predicts rows in
[cutoff k, cutoff k+1); its `fitted_through` is cutoff k - GAP - 1. A fold
with fewer than `min_fit` rows to fit on emits 0.5 ("thin"). The scheme the
candidate's table uses is SCHEME (PREREGISTRATION addendum 1 compared the
weekly CUTOFFS with DAILY_CUTOFFS + MIN_FIT).

Validation and dev-test matches. The logistic fitted on every train row of the
committed epoch-1 matrix (norms through TRAIN_END) that started before
TRAIN_END - GAP, `fitted_through` = TRAIN_END - GAP - 1: the pre-match model as
it stood at the end of train.

No prior possible (a match before the first cutoff, or fewer than 5 of 10
players with history, the matrix's own coverage rule): p = 0.5,
`fitted_through` = 0.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from valwr.model.holdout import DEVELOPMENT_END, TRAIN_END

FEATURE_SET = "v1"
MIN_COVERAGE = 5
DAY = 86400
# 2026-08-17, 08-24, 08-31, 09-07, 10-01 (00:00 UTC). The train slice is
# dense from 08-17 to 09-06; the folds follow the data, not the calendar.
CUTOFFS = (1786924800, 1787529600, 1788134400, 1788739200, 1790812800)
C1 = CUTOFFS[0]
# Arm B of PREREGISTRATION addendum 1: daily cutoffs 08-18 .. 09-07, then
# 10-01; a fold fitted on fewer than MIN_FIT rows emits NO_PRIOR.
DAILY_CUTOFFS = (*range(C1 + DAY, 1788739200 + 1, DAY), 1790812800)
MIN_FIT = 5000
# A match that starts just before a cutoff can end after it: every fold is
# fitted on matches that started at least GAP seconds before its cutoff.
GAP = 3600
NO_PRIOR = 0.5
# The scheme the candidate's table is built with (see docs/INMATCH.md).
SCHEME = {"cutoffs": CUTOFFS, "min_fit": 0, "gap": GAP}
COMMITTED_MATRIX = Path("D:/valwr/data/epoch1/all/features-v1.parquet")
WORK_DIR = Path("D:/valwr/data/inmatch-models/prior")
CHUNK = 4000


def _conn():
    from valwr import config
    from valwr.model.holdout import open_development
    return open_development(config.load(require_key=False).database_path)


def build_train_features(parts: Path = WORK_DIR / "c1-parts", *, log=print) -> Path:
    """v1 pre-match features of every train-slice match, norms as of C1.

    Chunked and resumable: one parquet part per CHUNK target matches under
    `parts`. Returns that directory."""
    from valwr.features import build as fb

    parts = Path(parts)
    parts.mkdir(parents=True, exist_ok=True)
    conn = _conn()
    prepared = fb.prepare(conn, norms_as_of=C1, verbose=True)
    matches, norms, prior_rate, roles = prepared
    matches = [m for m in matches if m["started_at"] < TRAIN_END]
    log(f"{len(matches):,} train-slice target matches; norms as of {C1}")
    _same_targets(parts, [m["match_id"] for m in matches])
    t0 = time.time()
    for i, lo in enumerate(range(0, len(matches), CHUNK)):
        path = parts / f"part-{i:03d}.parquet"
        if path.exists():
            continue
        rows = fb.build_rows(conn, matches[lo:lo + CHUNK], norms, prior_rate, roles,
                             min_coverage=MIN_COVERAGE, verbose=False, cache={})
        df = fb.select_feature_set(fb.to_frame(rows), FEATURE_SET) if rows else None
        tmp = path.with_suffix(".tmp")
        if df is None or not len(df):
            pd.DataFrame({"match_id": pd.Series([], dtype=object)}).to_parquet(tmp)
        else:
            df.to_parquet(tmp)
        tmp.replace(path)
        log(f"  part {i}: {0 if df is None else len(df):,} rows "
            f"({(time.time() - t0) / 60:.1f} min)")
    (parts / "_DONE.json").write_text(json.dumps(
        {"norms_as_of": C1, "feature_set": FEATURE_SET, "min_coverage": MIN_COVERAGE,
         "n_targets": len(matches), "norms_rows": norms.rows_used,
         "population_win_rate": prior_rate}))
    conn.close()
    return parts


def _same_targets(parts: Path, ids: list[str]) -> None:
    """Refuse to resume parts cut from another match list. A part is a position
    range in that list, so matches added since would fall inside finished parts
    and be skipped, silently getting the no-information prior."""
    import hashlib
    path = parts / "_TARGETS.json"
    now = {"n": len(ids), "sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}
    if path.exists():
        was = json.loads(path.read_text())
    elif any(parts.glob("part-*.parquet")):
        was = None                                  # older parts: list not recorded
    else:
        path.write_text(json.dumps(now))
        return
    if was != now:
        raise RuntimeError(f"{parts} was built from another match list ({was}, now "
                           f"{now}); build into a new folder with --parts")


def _fit_predict(train: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    from valwr.model.train import fit_logistic
    cols = [c for c in train.columns if c.startswith("d_") and train[c].nunique() > 1]
    model = fit_logistic(train[cols].to_numpy(np.float64),
                         train["target"].to_numpy(int))
    return model.predict_proba(rows[cols].to_numpy(np.float64))[:, 1]


def _read_parts(parts: Path) -> pd.DataFrame:
    files = sorted(parts.glob("part-*.parquet"))
    done = parts / "_DONE.json"
    if not done.exists():
        raise RuntimeError(f"{parts} is unfinished; run the build step again")
    want = -(-json.loads(done.read_text())["n_targets"] // CHUNK)
    if len(files) != want:
        raise RuntimeError(f"{parts} holds {len(files)} parts, expected {want}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.dropna(subset=["target"]).sort_values("started_at", kind="stable")
    return df.drop_duplicates("match_id", keep="first").reset_index(drop=True)


def _committed_matrix() -> pd.DataFrame:
    from valwr.features import build as fb
    meta = fb.read_matrix_meta(COMMITTED_MATRIX) or {}
    if meta.get("norms_as_of") != TRAIN_END or meta.get("feature_set") != FEATURE_SET \
            or meta.get("min_coverage") != MIN_COVERAGE:
        raise RuntimeError(f"{COMMITTED_MATRIX} is not the epoch-1 v1 matrix: {meta}")
    df = pd.read_parquet(COMMITTED_MATRIX)
    if len(df) and int(df["started_at"].max()) >= DEVELOPMENT_END:
        raise RuntimeError("the committed matrix holds a row past DEVELOPMENT_END")
    df = df.sort_values("started_at", kind="stable")
    return df.drop_duplicates("match_id", keep="first").reset_index(drop=True)


def prior_table(match_index: pd.DataFrame, parts: Path = WORK_DIR / "c1-parts",
                *, cutoffs=None, min_fit=None, gap=None, log=print) -> pd.DataFrame:
    """match_id, p, fitted_through, source for every match in `match_index`
    (match_id, started_at; development matches). Defaults: SCHEME."""
    cutoffs = SCHEME["cutoffs"] if cutoffs is None else tuple(cutoffs)
    min_fit = SCHEME["min_fit"] if min_fit is None else int(min_fit)
    gap = SCHEME["gap"] if gap is None else int(gap)
    tr = _read_parts(parts)
    out = []
    bounds = (*cutoffs, TRAIN_END)
    for k in range(len(cutoffs)):
        lo, hi = bounds[k], bounds[k + 1]
        fit_rows = tr[tr["started_at"] < lo - gap]
        pred_rows = tr[(tr["started_at"] >= lo) & (tr["started_at"] < hi)]
        if not len(pred_rows):
            continue
        if len(fit_rows) < min_fit:
            out.append(pd.DataFrame({"match_id": pred_rows["match_id"].to_numpy(object),
                                     "p": NO_PRIOR, "fitted_through": 0,
                                     "source": "thin"}))
            log(f"  fold {k + 1}: {len(fit_rows):,} rows before {lo - gap} < {min_fit:,}; "
                f"{len(pred_rows):,} matches get {NO_PRIOR}")
            continue
        p = _fit_predict(fit_rows, pred_rows)
        out.append(pd.DataFrame({"match_id": pred_rows["match_id"].to_numpy(object),
                                 "p": p, "fitted_through": lo - gap - 1,
                                 "source": f"fold{k + 1}"}))
        log(f"  fold {k + 1}: fitted on {len(fit_rows):,} rows before {lo - gap}, "
            f"predicted {len(pred_rows):,}")
    full = _committed_matrix()
    fit_rows = full[full["started_at"] < TRAIN_END - gap]
    pred_rows = full[(full["started_at"] >= TRAIN_END)
                     & (full["started_at"] < DEVELOPMENT_END)]
    p = _fit_predict(fit_rows, pred_rows)
    out.append(pd.DataFrame({"match_id": pred_rows["match_id"].to_numpy(object),
                             "p": p, "fitted_through": TRAIN_END - gap - 1,
                             "source": "train-model"}))
    log(f"  train model: fitted on {len(fit_rows):,} committed train rows, "
        f"predicted {len(pred_rows):,} later development matches")
    got = pd.concat(out, ignore_index=True).drop_duplicates("match_id")
    mi = pd.DataFrame({"match_id": match_index["match_id"].astype(str).to_numpy(object),
                       "started_at": match_index["started_at"].to_numpy(np.int64)})
    table = mi.merge(got, on="match_id", how="left")
    none = table["p"].isna().to_numpy()
    table.loc[none, "p"] = NO_PRIOR
    table.loc[none, "fitted_through"] = 0
    table.loc[none, "source"] = "none"
    table["fitted_through"] = table["fitted_through"].astype(np.int64)
    bad = table["fitted_through"] >= table["started_at"]
    if bad.any():
        raise AssertionError(f"{int(bad.sum())} priors fitted through their own start")
    log(f"  {int(none.sum()):,} of {len(table):,} matches without a fitted prior (p=0.5)")
    return table[["match_id", "p", "fitted_through", "source"]]


def write_manifest(table_path: Path, command: str, scheme: dict | None = None,
                   rebuilt: bool = True) -> Path:
    """<table stem>.manifest.json beside the table: the producing command, the
    commit, the table's sha256, and each fold's fitted-through boundary (the
    gate's prior contract). Checks one prior per match, strictly in (0, 1).
    `rebuilt=False` (the manifest step) says the table was already there: the
    commit is the one that described it, not the one that built it."""
    import hashlib
    import subprocess
    table_path = Path(table_path)
    t = pd.read_parquet(table_path)
    if t["match_id"].duplicated().any() or not ((t["p"] > 0) & (t["p"] < 1)).all():
        raise AssertionError("every match needs exactly one prior strictly inside (0, 1)")
    me = Path(__file__).resolve()
    root = me.parents[2]
    code = [me, root / "tools" / "inmatch_prior.py"]
    rel = [c.relative_to(root).as_posix() for c in code]
    # Everything that computes the numbers, for the dirty flag.
    computes = [*rel, "valwr/features", "valwr/rating", "valwr/store", "valwr/model"]

    def git(*a):
        return subprocess.run(["git", *a], cwd=root, capture_output=True,
                              text=True, check=True).stdout.strip()
    folds = (t.groupby("source")
             .agg(fitted_through=("fitted_through", "max"),
                  fitted_through_min=("fitted_through", "min"), n=("match_id", "size"))
             .reset_index())
    sch = scheme or SCHEME
    gap = sch["gap"]
    bounds = (*sch["cutoffs"], TRAIN_END)
    desc = {f"fold{k + 1}": {"fitted_on": f"train rows with started_at < {bounds[k] - gap}",
                             "predicts": f"[{bounds[k]}, {bounds[k + 1]})",
                             "norms_as_of": C1}
            for k in range(len(sch["cutoffs"]))}
    desc["train-model"] = {"fitted_on": f"committed epoch-1 v1 matrix rows with "
                           f"started_at < {TRAIN_END - gap}",
                           "predicts": f"[{TRAIN_END}, {DEVELOPMENT_END})",
                           "norms_as_of": TRAIN_END}
    desc["none"] = {"fitted_on": "nothing (constant 0.5)", "predicts":
                    f"matches before {sch['cutoffs'][0]} or with fewer than {MIN_COVERAGE} "
                    f"players with history"}
    desc["thin"] = {"fitted_on": f"nothing (constant 0.5): the fold had fewer than "
                    f"{sch['min_fit']:,} rows to fit on", "predicts": "its fold's matches"}
    man = {"table": str(table_path), "rows": len(t),
           "sha256": hashlib.sha256(table_path.read_bytes()).hexdigest(),
           "command": f".venv/Scripts/python.exe {command}",
           "commit": git("rev-parse", "HEAD"),
           "table_rebuilt": rebuilt,
           "dirty": bool(git("status", "--porcelain", "--", *computes)),
           "code_note": "if dirty, the producing code is uncommitted; its sha256 follow",
           "code_sha256": {r: hashlib.sha256(c.read_bytes()).hexdigest()
                           for r, c in zip(rel, code)},
           "scheme": "time-forward",
           "fold_scheme": {"cutoffs": [int(c) for c in sch["cutoffs"]],
                           "min_fit": int(sch["min_fit"]), "gap_seconds": int(gap)},
           "folds": {r["source"]: {**desc.get(r["source"], {}),
                                   "fitted_through": int(r["fitted_through"]),
                                   "fitted_through_min": int(r["fitted_through_min"]),
                                   "matches": int(r["n"])}
                     for r in folds.to_dict("records")}}
    path = table_path.with_name(table_path.stem + ".manifest.json")
    path.write_text(json.dumps(man, indent=1))
    return path
