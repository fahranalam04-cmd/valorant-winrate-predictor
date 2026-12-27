"""Score on a holdout, and record that you looked -- before you look.

    python tools/score_holdout.py --set prospective  [--bundle models/model.joblib]
    python tools/score_holdout.py --set confirmation [--note "why this look"]
    python tools/score_holdout.py --set live
    python tools/score_holdout.py --set confirmation \
        --incumbent <bundle> --incumbent-sha256 <hex> \
        --candidate <bundle> --candidate-sha256 <hex> \
        --confirm-rule gain-over-2se [--repeat-look]

The ONLY code allowed to read outcomes past the development end (see
valwr/model/holdout.py; test/test_holdout.py enforces it). Three sets:

  prospective   matches started at or after PROSPECTIVE_START: collected after
                the freeze, never seen by anything. The headline number comes
                from here. Refused until it holds MIN_PROSPECTIVE eligible
                matches. It grows between looks; each look records its size
                and id hash.
  confirmation  the frozen id list, reports/holdout_confirmation_ids.txt.gz
                (matches started in [HOLDOUT_START, HOLDOUT_END), first seen by
                FREEZE_SEEN_AT, eligible at the freeze). Refused unless the file
                hashes to holdout.CONFIRMATION_IDS_SHA256. Stored ids that are
                no longer eligible (re-parsed, flagged, roster changed) are
                dropped and counted by reason, never replaced. Touched once by
                an exploratory diagnostic before the freeze (look #0).
  live          the dashboard's own recorded predictions, made at or after the
                development end, on games you played. A separate evaluation of
                the model as it actually ran; no bundle is scored.

Ledger protocol, append-only, reports/holdout_ledger.jsonl:

  1. a "look" line -- set, window, the candidate ids' count, hash and first
     and last start time, model sha256, git commit -- written BEFORE any
     outcome is read. Candidates are chosen without reading a winner: the
     frozen list for confirmation; start time, mode, flag and roster
     otherwise (pre_look_sql);
  2. a "result" line with the eligible ids (count and hash -- eligibility
     needs a recorded winner, so it is decided after the look), the
     confirmation drop reasons, the number actually scored, their first and
     last start time, and log loss, AUC, accuracy and ECE, each with a standard
     error from a bootstrap over calendar days -- or with the error, or "no
     scorable matches", if the look went no further. holdout.validate_epoch
     reads these to decide whether an epoch may roll.

So a look that crashes is still counted, and one interrupted (Ctrl-C) still
gets its error result line. `--ledger` and `--database` exist for
tests: a non-default ledger is refused for the configured database, and for
any database holding REAL_DATA_MIN or more candidate matches in total, whatever
set is asked for -- so a copy of the real data cannot be scored off the record.

Paired mode (--incumbent and --candidate, never with --bundle or --set live)
compares two bundles in ONE look. Before the look line: each file is read once,
its bytes must hash to the sha256 given for it (so the two cannot be swapped),
and the bundle is loaded from those bytes; each must prove it was fitted on
development data, use only columns build_match computes, and be servable; and
the whole paired pipeline is rehearsed on the latest REHEARSAL_N development
matches through the development connection (which cannot return a holdout
row), so a bundle that would crash the scoring is refused instead of spending
the look. A second paired look at the same set in the same epoch is refused
unless --repeat-look is passed. The connection opens one snapshot (BEGIN)
before its first read, so everything after -- both builds included -- reads
one state of the database. Then one look line, naming both bundles (path,
sha256, model, feature set, norms cutoff, column digest), the confirm rule,
--repeat-look and the sha256 of the code that decides the look, written before
any outcome is read, exactly as above. Then each bundle builds
its own features (its own norms, prior and roles) over the same eligible
matches; both are scored on the matches BOTH kept (the intersection, joined on
match id, with start time and target required to agree); and the result line
holds each model's log loss, AUC, accuracy and ECE on those matches, how many
each kept and why the rest were not scored, how many one model scored and the
other did not, and the paired per-match log-loss gain, incumbent minus
candidate, with the day-cluster and 7-day moving-block standard errors of
tools/gate.py's own paired_decision (2,000 draws, seed 0; its pass/fail is not
used), the number of days, and the gain on each day. The builds print counts as they
go. The verdict is the confirm rule's, decided by the tool (CONFIRM_RULES,
`judge`), before the descriptive metrics: if those fail, the result line keeps
the verdict with an "extras_error" note. A result line that cannot be written
is retried; if it still fails the verdict is printed with a statement that the
line is missing (exit 2).

  gain-over-2se   CONFIRMED if and only if the day-cluster SE and the 7-day
                  moving-block SE are both computable (at least 2 days, and
                  the scored matches spanning at least 8 calendar days) and
                  gain > 2 x max(day SE, block SE). Otherwise NOT CONFIRMED,
                  with the reason: an SE not computable, "directionally
                  consistent" (0 < gain <= 2 SE), or "contradicted" (gain <= 0).
                  No minimum number of days beyond that, and no quarters rule:
                  those are the gate's, not this rule's.

Paired mode keeps no per-match value anywhere: predictions, outcomes and
per-match gains live in memory for the run and are never written or printed.
Each day's match count is reported; if ANY day holds fewer than
MIN_REPORT_CELL matches, every day's gain is withheld (one withheld day among
shown ones would follow from the overall mean). A paired look line leaves model_sha256
empty, so it can never be the shipped-model look an epoch roll needs.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")

from valwr.features import build as fb
from valwr.model import evaluate, holdout, serving, split
from valwr.store import schema

ROOT = Path(__file__).resolve().parent.parent
SETS = (*holdout.SETS, "live")
# A database this size is real data, not a test fixture.
REAL_DATA_MIN = 1000

# --- paired mode -------------------------------------------------------------
ROLES = ("incumbent", "candidate")
# The confirm rules a paired look may be judged by: name -> SE multiple. The
# rule is named on the command line and written on the look line, before any
# outcome is read; `judge` applies it.
CONFIRM_RULES = {"gain-over-2se": 2.0}
# tools/gate.py's paired_decision defaults, fixed here so no run can tune them.
PAIRED_BOOT = 2000
PAIRED_SEED = 0
BLOCK_DAYS = 7          # evaluate.moving_block_mean_se's block length
# A day's mean gain over fewer matches than this would nearly be per-match
# values; if any day falls below it, every day's gain is withheld (per_day).
MIN_REPORT_CELL = 30
# The pre-look rehearsal: the whole paired pipeline on this many of the latest
# development matches, through the development connection (rehearse).
REHEARSAL_N = 50
REHEARSAL_DRAWS = 20
# Matches per build chunk; a count is printed after each.
PROGRESS_CHUNK = 2000
# The paired result line is tried this many times before the run reports it
# missing (append_result_retrying).
RESULT_TRIES = 3
RESULT_WAIT = 2.0


def load_frozen(conn) -> int:
    """Put the frozen confirmation ids in a temp table; return how many."""
    ids = holdout.confirmation_ids()
    conn.execute("CREATE TEMP TABLE IF NOT EXISTS frozen (match_id TEXT PRIMARY KEY)")
    conn.execute("DELETE FROM temp.frozen")
    conn.executemany("INSERT INTO temp.frozen VALUES (?)", ((i,) for i in ids))
    return len(ids)


def _members(name: str) -> tuple[str, list]:
    if name == "confirmation":
        return "m.match_id IN (SELECT match_id FROM temp.frozen)", []
    return holdout.set_clause(name)


WINNER_TERM = "m.winner IN ('Blue','Red') AND "


def pre_look_sql() -> str:
    """split.TARGET_SQL without its winner term: the part of eligibility that
    reads no outcome (mode, data-quality flag, 5v5 roster). Everything read
    before the look line goes through this; the winner is read only after."""
    sql = split.TARGET_SQL
    if WINNER_TERM not in sql:
        raise AssertionError("split.TARGET_SQL no longer starts with the winner "
                             "term; update pre_look_sql")
    out = sql.replace(WINNER_TERM, "", 1)
    if "winner" in out:
        raise AssertionError("pre_look_sql still reads the winner")
    return out


def candidate_ids(conn, name: str) -> list[str]:
    """The ids a look covers, chosen BEFORE the look line, oldest first.

    Reads no outcome, and no winner: the frozen list itself for the
    confirmation set; start time, mode, flag and roster for the prospective
    set; made_at and mode for the live set."""
    if name == "confirmation":
        return [r[0] for r in conn.execute(
            "SELECT f.match_id FROM temp.frozen f LEFT JOIN matches m "
            "ON m.match_id = f.match_id ORDER BY m.started_at, f.match_id")]
    if name == "live":
        return [r[0] for r in conn.execute(
            "SELECT match_id FROM live_predictions WHERE made_at >= ? "
            "AND standard_mode = 1 ORDER BY made_at", (holdout.DEVELOPMENT_END,))]
    where, params = _members(name)
    return [r[0] for r in conn.execute(
        f"SELECT m.match_id FROM matches m WHERE {pre_look_sql()} AND {where} "
        "ORDER BY m.started_at", params)]


def set_ids(conn, name: str) -> list[str]:
    """Eligible match ids in a set, oldest first. Reads whether each match
    has a winner, so it runs only AFTER the look line is written."""
    if name == "live":
        return [r[0] for r in conn.execute(
            "SELECT match_id FROM live_predictions WHERE made_at >= ? "
            "AND settled_at IS NOT NULL AND standard_mode = 1 "
            "ORDER BY made_at", (holdout.DEVELOPMENT_END,))]
    where, params = _members(name)
    return [r[0] for r in conn.execute(
        f"SELECT m.match_id FROM matches m WHERE {split.TARGET_SQL} AND {where} "
        "ORDER BY m.started_at", params)]


# The last reason: a frozen id that is not eligible yet fails none of the
# checks in dropped(). They mirror TARGET_SQL, so this should stay empty; it
# exists so the reasons always add up to n_frozen - n_eligible.
OTHER = "other/unexplained"


def dropped(conn, eligible) -> dict[str, int]:
    """Frozen confirmation ids no longer eligible, one reason each, in order.

    Every frozen id not in `eligible` gets exactly one reason, so the counts
    sum to n_frozen - len(eligible)."""
    eligible = set(eligible)
    out: dict[str, int] = {}
    rows = conn.execute(
        "SELECT f.match_id, m.match_id AS present, m.mode, m.data_quality, "
        "  m.winner IN ('Blue','Red') AS decided, "
        "  (SELECT COUNT(*) FROM match_players p WHERE p.match_id = f.match_id "
        "   AND p.team = 'Blue') AS blue, "
        "  (SELECT COUNT(*) FROM match_players p WHERE p.match_id = f.match_id "
        "   AND p.team = 'Red') AS red "
        "FROM temp.frozen f LEFT JOIN matches m ON m.match_id = f.match_id")
    for r in rows:
        if r["match_id"] in eligible:
            continue
        if r["present"] is None:
            why = "no longer in the database"
        elif r["data_quality"] is not None:
            why = f"flagged {r['data_quality']}"
        elif r["mode"] != "competitive":
            why = f"mode now {r['mode']}"
        elif not r["decided"]:
            why = "no recorded winner"
        elif (r["blue"], r["red"]) != (5, 5):
            why = "roster no longer 5v5"
        else:
            why = OTHER
        out[why] = out.get(why, 0) + 1
    return out


def started_range(conn, name: str) -> tuple[int | None, int | None]:
    """First and last start time among a set's candidates (candidate_ids).
    Reads no outcome: recorded on the look line, before anything is scored."""
    if name == "live":
        return tuple(conn.execute(
            "SELECT MIN(made_at), MAX(made_at) FROM live_predictions "
            "WHERE made_at >= ? AND standard_mode = 1",
            (holdout.DEVELOPMENT_END,)).fetchone())
    if name == "confirmation":
        return tuple(conn.execute(
            "SELECT MIN(m.started_at), MAX(m.started_at) FROM matches m "
            "WHERE m.match_id IN (SELECT match_id FROM temp.frozen)").fetchone())
    where, params = _members(name)
    return tuple(conn.execute(
        f"SELECT MIN(m.started_at), MAX(m.started_at) FROM matches m "
        f"WHERE {pre_look_sql()} AND {where}", params).fetchone())


def set_matches(conn, name: str) -> list:
    where, params = _members(name)
    return conn.execute(
        f"SELECT m.* FROM matches m WHERE {split.TARGET_SQL} AND {where} "
        "ORDER BY m.started_at", params).fetchall()


def git_commit() -> tuple[str | None, bool | None]:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                                    capture_output=True, text=True,
                                    check=True).stdout.strip())
        return sha, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metrics(y, p, started_at, draws: int) -> dict:
    """Headline metrics, each with a day-block bootstrap standard error."""
    from sklearn.metrics import roc_auc_score
    sc = evaluate.score("holdout", y, p)
    ll = evaluate.per_match_log_loss(y, p)
    called = (np.asarray(p) >= 0.5).astype(int) == np.asarray(y)
    # The larger of the day-cluster and 7-day moving-block SEs: the interval
    # train and the gate use, so the three agree on how wide "noise" is.
    ll_c = evaluate.cluster_mean_se(ll, started_at)
    ll_se, days = ll_c["se"], ll_c["n_days"]
    acc_se = evaluate.cluster_mean_se(called.astype(float), started_at)["se"]
    auc_se = evaluate.cluster_metric_se(roc_auc_score, y, p, started_at, draws=draws)
    ece_se = evaluate.cluster_metric_se(
        evaluate.expected_calibration_error, y, p, started_at, draws=draws)
    return {"n": sc.n, "n_days": days,
            "log_loss": sc.log_loss, "log_loss_se": ll_se,
            "auc": sc.auc, "auc_se": auc_se,
            "accuracy": sc.accuracy, "accuracy_se": acc_se,
            "ece": sc.ece, "ece_se": ece_se}


def score_model(conn, name, bundle, min_coverage, draws) -> dict:
    rows = fb.build_rows(conn, set_matches(conn, name), bundle["norms"],
                         bundle["prior_rate"], bundle["roles"],
                         min_coverage=min_coverage, verbose=False)
    if not rows:
        return {"status": "no scorable matches"}
    df = fb.to_frame(rows).sort_values("started_at")
    df = df.drop_duplicates(subset="match_id", keep="first")
    y = df["target"].to_numpy(int)
    p = serving.probabilities(bundle, df)
    t = df["started_at"].to_numpy()
    return {"status": "scored", "min_coverage": min_coverage,
            "scored_started_min": int(t.min()), "scored_started_max": int(t.max()),
            **metrics(y, p, t, draws)}


def score_live(conn, draws) -> dict:
    rows = conn.execute(
        "SELECT made_at, own_probability, own_won FROM live_predictions "
        "WHERE made_at >= ? AND settled_at IS NOT NULL AND standard_mode = 1 "
        "AND own_won IS NOT NULL AND own_probability IS NOT NULL "
        "ORDER BY made_at", (holdout.DEVELOPMENT_END,)).fetchall()
    if not rows:
        return {"status": "no scorable matches"}
    t = np.array([r[0] for r in rows])
    p = np.array([r[1] for r in rows], dtype=float)
    y = np.array([r[2] for r in rows], dtype=int)
    return {"status": "scored", "scored_started_min": int(t.min()),
            "scored_started_max": int(t.max()), **metrics(y, p, t, draws)}


# --- paired mode -------------------------------------------------------------

def fitted_problem(bundle: dict) -> str | None:
    """Why a bundle may not be scored on a holdout, or None. Fitted entirely
    on development data, and able to prove it: the norms cutoff alone does not
    say where validation (early stopping, calibration, the margin link) ended."""
    b = bundle.get("boundaries") or {}
    fitted = [bundle.get("norms_as_of"), b.get("train_end"), b.get("val_end")]
    if None in fitted:
        return ("the bundle does not record its norms cutoff and "
                "train/validation boundaries")
    if max(fitted) > holdout.DEVELOPMENT_END:
        return f"the bundle was fitted past the development end ({max(fitted)})"
    return None


def unbuilt_columns(bundle: dict) -> str | None:
    """Why a bundle's columns cannot all be built here, or None.
    serving.probabilities reads a column the frame lacks as 0.0, so a bundle
    using a column build_match does not compute would be scored on zeros --
    caught before the look, from the column names alone."""
    from valwr.features import candidates
    cols = list(bundle.get("columns") or ())
    if not cols:
        return "the bundle records no columns"
    known = set(fb.feature_names()) | {f"d_{n}" for n in candidates.feature_names()}
    unknown = [c for c in cols if c not in known]
    if unknown:
        return (f"{len(unknown)} of its {len(cols)} columns are not built by "
                f"build_match (first: {unknown[0]}); they would be scored as 0.0")
    return None


def describe(path: Path, bundle: dict, sha: str) -> dict:
    """What the look line records about one bundle of a pair. `sha` is the
    hash of the very bytes the bundle was loaded from (load_pinned)."""
    cols = list(bundle.get("columns") or ())
    return {"path": str(Path(path).resolve()), "sha256": sha,
            "model": bundle.get("best"),
            "feature_set": bundle.get("feature_set", fb.BASE_FEATURE_SET),
            "norms_as_of": bundle.get("norms_as_of"), "n_columns": len(cols),
            "columns_sha256": hashlib.sha256("\n".join(cols).encode("utf-8")).hexdigest()}


def load_pinned(path: Path, expected: str):
    """(bundle, sha256, problem). The file is read once; its bytes are hashed
    and, only if they match the sha256 given on the command line, loaded --
    so the hash on the look line describes the object that is scored, and a
    swapped incumbent and candidate are refused before the look."""
    import io

    import joblib
    data = Path(path).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if sha != str(expected).strip().lower():
        return None, sha, (f"its sha256 is {sha[:12]}..., not the "
                           f"{str(expected)[:12]}... given for it")
    return joblib.load(io.BytesIO(data)), sha, None


def code_digests() -> dict:
    """sha256 of the code that decides a paired look, for the look line."""
    return {rel: sha256(ROOT / rel) for rel in
            ("tools/score_holdout.py", "tools/gate.py", "valwr/model/evaluate.py")}


def _gate():
    """tools/gate.py, loaded by path: the paired standard errors are its
    paired_decision, not a copy of it."""
    import importlib.util
    name = "score_holdout_gate"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / "gate.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod          # dataclasses look their module up by name
        spec.loader.exec_module(mod)
    return sys.modules[name]


def paired_frame(conn, matches, bundle, min_coverage, label=None):
    """One bundle's feature frame over `matches`, built with its own norms,
    prior and roles, and why the rest were not scored. The same filter as
    score_model (build_rows at min_coverage), with the reasons kept apart.
    Built in chunks sharing one cache (the same rows as one call), printing
    counts only, so a long build is visibly alive."""
    rows, cache = [], {}
    for i in range(0, len(matches), PROGRESS_CHUNK):
        rows += fb.build_rows(conn, matches[i:i + PROGRESS_CHUNK], bundle["norms"],
                              bundle["prior_rate"], bundle["roles"], min_coverage=0,
                              verbose=False, cache=cache)
        if label:
            print(f"  {label}: {min(i + PROGRESS_CHUNK, len(matches)):,}/"
                  f"{len(matches):,} built", flush=True)
    kept = [r for r in rows if r.coverage >= min_coverage]
    why = {}
    if len(matches) - len(rows):
        why["no winner, or a side with no roster"] = len(matches) - len(rows)
    if len(rows) - len(kept):
        why[f"fewer than {min_coverage} players with history"] = len(rows) - len(kept)
    if not kept:
        return None, why
    df = fb.to_frame(kept).sort_values(["started_at", "match_id"])
    return df.drop_duplicates(subset="match_id", keep="first"), why


def judge(rule: str, gain: float, se_day: float, se_block: float) -> tuple[str, str]:
    """The confirm rule's verdict: ("CONFIRMED" | "NOT CONFIRMED", why).

    gain-over-2se: CONFIRMED iff both standard errors are computable and the
    gain exceeds the multiple times the larger. A window too short for the
    7-day block bootstrap is NOT CONFIRMED -- never judged on the day SE alone,
    which is the narrower one when day effects persist."""
    k = CONFIRM_RULES[rule]
    if not (np.isfinite(se_day) and np.isfinite(se_block)):
        gone = [n for n, s in (("day-cluster", se_day), ("7-day block", se_block))
                if not np.isfinite(s)]
        return "NOT CONFIRMED", (f"the {' and '.join(gone)} SE is not computable, "
                                 f"so {rule} cannot be met")
    se = max(se_day, se_block)
    if gain > k * se:
        return "CONFIRMED", f"gain {gain:+.5f} > {k:g} x SE {se:.5f} = {k * se:.5f}"
    if gain > 0:
        return "NOT CONFIRMED", (f"directionally consistent: gain {gain:+.5f} is "
                                 f"positive but not above {k:g} x SE = {k * se:.5f}")
    return "NOT CONFIRMED", f"contradicted: gain {gain:+.5f} is not positive"


def _finite(x) -> float | None:
    return float(x) if x is not None and np.isfinite(x) else None


def per_day(d, t) -> list[dict]:
    """The number of matches and mean gain on each UTC day. If ANY day holds
    fewer than MIN_REPORT_CELL matches, every day's gain is withheld: one
    withheld day among shown ones is recoverable by subtraction from the
    overall mean."""
    days = np.asarray(t, dtype=np.int64) // evaluate.DAY
    cells = [(day, d[days == day]) for day in np.unique(days)]
    show = all(len(part) >= MIN_REPORT_CELL for _, part in cells)
    return [{"day": datetime.fromtimestamp(int(day) * evaluate.DAY, timezone.utc)
             .strftime("%Y-%m-%d"), "n": int(len(part)),
             "gain": float(part.mean()) if show else None} for day, part in cells]


def pair_scores(conn, matches, pair, min_coverage, draws, rule, progress=True) -> dict:
    """Both bundles on the same matches; aggregates only, nothing per match.
    The verdict is decided first; the descriptive extras after it, so their
    failure cannot turn a decided look into an error."""
    frames, base = {}, {"mode": "paired", "min_coverage": min_coverage,
                        "confirm_rule": rule, "n_matches": len(matches),
                        "kept": {}, "not_scored": {}}
    for role in ROLES:
        frames[role], base["not_scored"][role] = paired_frame(
            conn, matches, pair[role][1], min_coverage, label=role if progress else None)
        base["kept"][role] = 0 if frames[role] is None else len(frames[role])
    none = {"status": "no scorable matches", **base, "verdict": "NOT CONFIRMED",
            "verdict_reason": "no match was scored by both models"}
    if any(f is None for f in frames.values()):
        return none
    inc, cand = frames["incumbent"], frames["candidate"]
    both = set(inc["match_id"]) & set(cand["match_id"])
    base["dropped_from_pair"] = {"scored by the incumbent only": len(inc) - len(both),
                                 "scored by the candidate only": len(cand) - len(both)}
    if not both:
        return {**none, **base}
    inc = inc[inc["match_id"].isin(both)].reset_index(drop=True)
    cand = cand.set_index("match_id").reindex(inc["match_id"]).reset_index()
    # Same matches, same answers: built from one snapshot in one run they
    # cannot differ, so a difference is a bug and the look errors (counts only
    # in the message -- it is written to the ledger).
    clash = int(((inc["target"].to_numpy(float) != cand["target"].to_numpy(float))
                 | (inc["started_at"].to_numpy(float)
                    != cand["started_at"].to_numpy(float))).sum())
    if clash:
        raise ValueError(f"the two builds disagree on the start time or target of "
                         f"{clash:,} of {len(both):,} shared matches")
    y = inc["target"].to_numpy(int)
    t = inc["started_at"].to_numpy(np.int64)
    p_i = serving.probabilities(pair["incumbent"][1], inc)
    p_c = serving.probabilities(pair["candidate"][1], cand)
    for role, p in (("incumbent", p_i), ("candidate", p_c)):
        if np.shape(p) != (len(inc),):
            raise ValueError(f"the {role} returned {np.shape(p)} probabilities for "
                             f"{len(inc):,} matches")
    d = evaluate.per_match_log_loss(y, p_i) - evaluate.per_match_log_loss(y, p_c)
    _, info = _gate().paired_decision(d, t, boot=PAIRED_BOOT, seed=PAIRED_SEED)
    verdict, why = judge(rule, info["gain"], info["se_day"], info["se_block"])
    # "se" is the larger of the two only when both exist: cluster_mean_se
    # falls back to the day SE alone, which the rule does not accept.
    both_se = _finite(info["se_day"]) is not None and _finite(info["se_block"]) is not None
    paired = {"gain": info["gain"], "se": _finite(info["se"]) if both_se else None,
              "se_day": _finite(info["se_day"]), "se_block": _finite(info["se_block"]),
              "n_days": int(info["n_days"]), "span_days": int(info["span_days"]),
              "block_days": BLOCK_DAYS, "boot": PAIRED_BOOT, "seed": PAIRED_SEED}
    out = {"status": "scored", **base, "n": len(d),
           "scored_started_min": int(t.min()), "scored_started_max": int(t.max()),
           "paired": paired, "verdict": verdict, "verdict_reason": why}
    try:
        paired["naive_se"] = (_finite(d.std(ddof=1) / np.sqrt(len(d)))
                              if len(d) > 1 else None)
        paired["min_report_cell"] = MIN_REPORT_CELL
        paired["per_day"] = per_day(d, t)
        out["incumbent"] = metrics(y, p_i, t, draws)
        out["candidate"] = metrics(y, p_c, t, draws)
    except Exception as e:
        out["extras_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return out


def score_paired(conn, name, pair, min_coverage, draws, rule) -> dict:
    """The paired look itself, on the scorer's own connection -- which must
    still hold the snapshot BEGIN opened, so both builds read one state of
    the database whatever the crawler writes meanwhile."""
    if not conn.in_transaction:
        raise AssertionError("the scorer's connection holds no snapshot")
    return pair_scores(conn, set_matches(conn, name), pair, min_coverage, draws, rule)


def rehearse(db_path, pair, rule) -> str | None:
    """Run the whole paired pipeline on the latest REHEARSAL_N development
    matches, through the development connection (which cannot return a
    holdout row), and return why it failed, or None. Run before the look
    line: a bundle defect that would crash the scoring is a refusal, not a
    spent look. Results are discarded and nothing is printed."""
    try:
        dev = holdout.open_development(db_path)
    except Exception as e:
        return f"the development connection would not open: {type(e).__name__}: {e}"
    try:
        rows = dev.execute(f"SELECT m.* FROM matches m WHERE {split.TARGET_SQL} "
                           "ORDER BY m.started_at DESC LIMIT ?", (REHEARSAL_N,)).fetchall()
        if not rows:
            return "there is no development match to rehearse the pair on"
        matches = rows[::-1]
        holdout.assert_development([m["started_at"] for m in matches], "rehearsal match")
        r = pair_scores(dev, matches, pair, 0, REHEARSAL_DRAWS, rule, progress=False)
        if r["status"] != "scored":
            return (f"the rehearsal on {len(matches)} development matches scored "
                    f"nothing ({r['status']})")
        if "extras_error" in r:
            return f"the rehearsal's descriptive metrics failed: {r['extras_error']}"
    except Exception as e:
        return (f"the rehearsal on development matches failed: "
                f"{type(e).__name__}: {str(e)[:300]}")
    finally:
        dev.close()
    return None


def append_result_retrying(look: int, entry: dict, ledger: Path) -> bool:
    """append_result, tried RESULT_TRIES times (a lock timeout or a
    filesystem error may pass); False if every try failed."""
    import time
    for attempt in range(RESULT_TRIES):
        try:
            holdout.append_result(look, entry, ledger)
            return True
        except OSError:                   # TimeoutError included
            time.sleep(RESULT_WAIT * (attempt + 1))
    return False


def report_paired(result: dict, desc: dict) -> int:
    """Print a paired look's aggregates and the rule's verdict. `desc` is what
    the look line recorded about each bundle (describe)."""
    for role in ROLES:
        b = desc[role]
        print(f"  {role:<9} {b['model']!r}, feature set {b['feature_set']}, "
              f"sha256 {b['sha256'][:12]}, kept {result['kept'][role]:,} of "
              f"{result['n_matches']:,}"
              + "".join(f"; {n:,} {why}" for why, n in result["not_scored"][role].items()))
    if "dropped_from_pair" in result:
        print("  dropped from the pair: " + ", ".join(
            f"{n:,} {why}" for why, n in result["dropped_from_pair"].items()))
    if result["status"] != "scored":
        print(f"  {result['status']}")
        print(f"\n  {result['verdict']} under {result['confirm_rule']}: "
              f"{result['verdict_reason']}")
        return 1
    p = result["paired"]
    print(f"  {result['n']:,} matches scored by both, over {p['n_days']} days "
          f"(spanning {p['span_days']})")
    if "incumbent" in result and "candidate" in result:
        print(f"  {'':<9} {'incumbent':>18} {'candidate':>18}")
        for k in ("log_loss", "auc", "accuracy", "ece"):
            i, c = result["incumbent"], result["candidate"]
            print(f"  {k:<9} {i[k]:.4f} +/- {i[k + '_se']:.4f}  "
                  f"{c[k]:.4f} +/- {c[k + '_se']:.4f}")
    print(f"  paired log-loss gain (incumbent - candidate) {p['gain']:+.5f}")
    day = f"{p['se_day']:.5f}" if p["se_day"] is not None else "not computable"
    block = f"{p['se_block']:.5f}" if p["se_block"] is not None else "not computable"
    naive = p.get("naive_se")
    print(f"    SE day-cluster {day} over {p['n_days']} days; {p['block_days']}-day "
          f"moving block {block}; naive "
          f"{naive if naive is not None else float('nan'):.5f} "
          f"({p['boot']:,} draws, seed {p['seed']})")
    if p["se_block"] is None:
        print(f"    the scored matches span {p['span_days']} calendar days; a "
              f"{p['block_days']}-day moving block needs at least "
              f"{p['block_days'] + 1}, so only the day-cluster SE is computable")
    if "per_day" in p:
        if all(x["gain"] is not None for x in p["per_day"]):
            print("    gain per day: " + ", ".join(
                f"{x['day']} {x['gain']:+.5f} (n {x['n']:,})" for x in p["per_day"]))
        else:
            print(f"    gain per day withheld (a day holds fewer than "
                  f"{p['min_report_cell']} matches); matches per day: " + ", ".join(
                      f"{x['day']} {x['n']:,}" for x in p["per_day"]))
    if "extras_error" in result:
        print(f"    descriptive metrics failed ({result['extras_error']}); the "
              f"verdict below does not depend on them")
    if p["n_days"] < _gate().MIN_DAYS:
        print(f"    note: {p['n_days']} days; the gate would require "
              f"{_gate().MIN_DAYS} before judging a paired gain at all")
    print(f"\n  {result['verdict']} under {result['confirm_rule']}: "
          f"{result['verdict_reason']}")
    return 0


def refuse(msg: str, rehearsed: bool = False) -> int:
    # Accurate about what a refusal read: before the look line the scorer
    # touches start times, modes, flags, rosters and the frozen id list --
    # never a winner, a score or a prediction's outcome. A paired refusal
    # after the rehearsal has read development outcomes, and says so.
    if rehearsed:
        print(f"refused: {msg}. No holdout outcome or winner was read (the "
              f"rehearsal read development matches only), and nothing was "
              f"recorded.")
        return 1
    print(f"refused: {msg}. No outcome or winner was read, and nothing was "
          f"recorded.")
    return 1


def main(argv=None) -> int:
    import joblib

    from valwr import config
    ap = argparse.ArgumentParser(prog="score_holdout")
    ap.add_argument("--set", required=True, choices=SETS)
    ap.add_argument("--bundle", default=None,
                    help="model bundle (default: models/model.joblib)")
    ap.add_argument("--database", default=None,
                    help="database (default: DATABASE_PATH); opened read-only")
    ap.add_argument("--ledger", default=str(holdout.LEDGER))
    ap.add_argument("--min-coverage", type=int, default=5)
    ap.add_argument("--draws", type=int, default=500,
                    help="bootstrap draws for the AUC and ECE standard errors")
    ap.add_argument("--note", default="")
    ap.add_argument("--incumbent", default=None,
                    help="paired mode: the incumbent bundle (no default)")
    ap.add_argument("--candidate", default=None,
                    help="paired mode: the candidate bundle (no default)")
    ap.add_argument("--incumbent-sha256", default=None,
                    help="paired mode, required: the incumbent file's sha256")
    ap.add_argument("--candidate-sha256", default=None,
                    help="paired mode, required: the candidate file's sha256")
    ap.add_argument("--confirm-rule", default=None, choices=sorted(CONFIRM_RULES),
                    help="paired mode, required: the pre-registered rule that "
                         "decides CONFIRMED / NOT CONFIRMED")
    ap.add_argument("--repeat-look", action="store_true",
                    help="paired mode: allow a second paired look at this set "
                         "in this epoch (recorded on the look line)")
    args = ap.parse_args(argv)

    s = config.load(require_key=False)
    db_path = Path(args.database) if args.database else s.database_path
    ledger = Path(args.ledger)
    real_ledger = ledger.resolve() == holdout.LEDGER.resolve()

    paired = args.incumbent is not None or args.candidate is not None
    if paired:
        if args.incumbent is None or args.candidate is None:
            return refuse("paired mode needs both --incumbent and --candidate")
        if args.bundle is not None:
            return refuse("--bundle is single-bundle mode; paired mode takes "
                          "--incumbent and --candidate")
        if args.set == "live":
            return refuse("the live set scores the dashboard's own predictions; "
                          "it has no bundles to pair")
        if args.confirm_rule is None:
            return refuse("paired mode needs --confirm-rule, so the verdict is "
                          "fixed before the look")
        if args.incumbent_sha256 is None or args.candidate_sha256 is None:
            return refuse("paired mode needs --incumbent-sha256 and "
                          "--candidate-sha256, so neither file can be swapped")
        if not args.repeat_look and any(
                e.get("kind") == "look" and e.get("mode") == "paired"
                and e.get("set") == args.set and e.get("epoch") == holdout.EPOCH
                for e in holdout.read_ledger(ledger)):
            return refuse(f"{ledger} already holds a paired look at the "
                          f"{args.set} set in epoch {holdout.EPOCH}; a second "
                          f"one needs --repeat-look, and is recorded as one")
    elif (args.confirm_rule is not None or args.incumbent_sha256 is not None
          or args.candidate_sha256 is not None or args.repeat_look):
        return refuse("--confirm-rule, --incumbent-sha256, --candidate-sha256 and "
                      "--repeat-look belong to a paired look; pass --incumbent "
                      "and --candidate")

    bundle, bundle_path, bundle_sha = None, None, None
    pair: dict[str, tuple[Path, dict]] = {}
    shas: dict[str, str] = {}
    if args.set != "live" and not paired:
        bundle_path = Path(args.bundle) if args.bundle else s.models_path / "model.joblib"
        # One read: the bytes scored are the bytes the look line names.
        raw = bundle_path.read_bytes()
        bundle_sha = hashlib.sha256(raw).hexdigest()
        bundle = joblib.load(io.BytesIO(raw))
        why = fitted_problem(bundle) or unbuilt_columns(bundle)
        if not why and not serving.servable(bundle.get("best"), bundle.get("estimators") or {}):
            why = f"it ships {bundle.get('best')!r} but does not hold what serving needs"
        if why:
            return refuse(why)
    for role in ROLES if paired else ():
        path = Path(getattr(args, role))
        b, shas[role], pin = load_pinned(path, getattr(args, f"{role}_sha256"))
        if pin:
            return refuse(f"the {role} bundle: {pin}")
        why = fitted_problem(b) or unbuilt_columns(b)
        if not why and not serving.servable(b.get("best"), b.get("estimators") or {}):
            why = f"it ships {b.get('best')!r} but does not hold what serving needs"
        if why:
            return refuse(f"the {role} bundle: {why}")
        pair[role] = (path, b)
    if paired:
        # Loaded now, not after the look line: an import failure there would
        # spend the look having scored nothing.
        try:
            _gate()
        except Exception as e:
            return refuse(f"tools/gate.py (its paired_decision gives the standard "
                          f"errors) cannot be loaded: {type(e).__name__}: {e}")

    if not real_ledger and db_path.resolve() == s.database_path.resolve():
        return refuse(f"a look at the configured database is recorded in "
                      f"{holdout.LEDGER}, not {ledger}")

    conn = sqlite3.connect(schema.uri(db_path), uri=True)
    conn.row_factory = sqlite3.Row
    # One snapshot for the whole run, opened before the first read: under WAL
    # every later read -- candidates, eligibility, both paired builds -- sees
    # the database as it was here, whatever the crawler commits meanwhile.
    conn.execute("BEGIN")
    lost: dict[str, int] = {}
    n_stored = None
    if args.set == "confirmation":
        try:
            n_stored = load_frozen(conn)
        except (OSError, holdout.HoldoutViolation) as e:
            return refuse(f"the frozen confirmation list is unusable: {e}")
    # Before the look line: no winner is read (pre_look_sql, candidate_ids).
    cands = candidate_ids(conn, args.set)
    total = conn.execute(
        f"SELECT COUNT(*) FROM matches m WHERE {pre_look_sql()}").fetchone()[0]
    if not real_ledger and total >= REAL_DATA_MIN:
        return refuse(f"this database holds {total:,} candidate matches -- a "
                      f"look at real data is recorded in {holdout.LEDGER}")
    if args.set == "prospective" and len(cands) < holdout.MIN_PROSPECTIVE:
        return refuse(f"the prospective set holds {len(cands):,} candidate "
                      f"matches; it is scored once it reaches "
                      f"{holdout.MIN_PROSPECTIVE:,}")
    if paired:
        if not conn.in_transaction:
            return refuse("the scorer's connection holds no snapshot, so the two "
                          "builds could read different states of the database")
        problem = rehearse(db_path, pair, args.confirm_rule)
        if problem:
            return refuse(problem, rehearsed=True)

    commit, dirty = git_commit()
    desc = {role: describe(pair[role][0], pair[role][1], shas[role]) for role in pair}
    look = holdout.append_look({
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "set": args.set, "n_candidates": len(cands),
        "candidates_sha256": holdout.ids_digest(cands),
        "window": list(holdout.window(args.set)) if args.set != "live" else None,
        "candidate_started_range": list(started_range(conn, args.set)),
        **({"n_frozen": n_stored} if args.set == "confirmation" else {}),
        "git_commit": commit, "git_dirty": dirty,
        "model": bundle.get("best") if bundle else None,
        "model_sha256": bundle_sha,
        "norms_as_of": bundle.get("norms_as_of") if bundle else None,
        "note": args.note,
        # Paired: both bundles and the rule, on disk before any outcome.
        **({"mode": "paired",
            "incumbent": desc["incumbent"],
            "candidate": desc["candidate"],
            "confirm_rule": args.confirm_rule,
            "confirm_se_multiple": CONFIRM_RULES[args.confirm_rule],
            "paired_boot": PAIRED_BOOT, "paired_seed": PAIRED_SEED,
            "min_coverage": args.min_coverage, "repeat_look": args.repeat_look,
            "code_sha256": code_digests()} if paired else {}),
    }, ledger)["look"]

    # After the look line: eligibility (which reads whether a winner was
    # recorded), the drop reasons, then the score.
    ids, digest = [], None
    try:
        ids = set_ids(conn, args.set)
        digest = holdout.ids_digest(ids)
        if args.set == "confirmation":
            lost = dropped(conn, ids)
            if n_stored - len(ids) != sum(lost.values()):
                raise AssertionError(f"{n_stored:,} frozen, {len(ids):,} eligible, "
                                     f"but the drop reasons count "
                                     f"{sum(lost.values()):,}")
        result = (score_live(conn, args.draws) if args.set == "live" else
                  score_paired(conn, args.set, pair, args.min_coverage, args.draws,
                               args.confirm_rule) if paired else
                  score_model(conn, args.set, bundle, args.min_coverage, args.draws))
    except Exception as e:
        holdout.append_result(look, {"status": "error", "set": args.set,
                                     "n_eligible": len(ids), "ids_sha256": digest,
                                     "error": f"{type(e).__name__}: {e}"}, ledger)
        if paired:
            print(f"look #{look} crashed after its look line: it counts as a "
                  f"look, and the comparison is NOT CONFIRMED")
        raise
    except BaseException as e:
        # Ctrl-C, or SystemExit: the look still gets its result line.
        holdout.append_result(look, {"status": "error", "set": args.set,
                                     "n_eligible": len(ids), "ids_sha256": digest,
                                     "error": f"{type(e).__name__}: interrupted"},
                              ledger)
        raise
    finally:
        conn.close()
    entry = {"set": args.set, "n_eligible": len(ids), "ids_sha256": digest,
             **({"n_frozen": n_stored, "dropped": lost}
                if args.set == "confirmation" else {}),
             **result}
    if not paired:
        holdout.append_result(look, entry, ledger)
    elif not append_result_retrying(look, entry, ledger):
        print(f"look #{look} at the {args.set} set: its RESULT LINE IS MISSING from "
              f"{ledger} after {RESULT_TRIES} tries. The look counts. The "
              f"verdict, decided before the write failed:")
        report_paired(result, desc)
        print(f"\n  record this verdict against look #{look} by hand; do not "
              f"re-run the look")
        return 2

    print(f"look #{look} at the {args.set} set ({len(ids):,} eligible), "
          f"recorded in {ledger}")
    if lost:
        print(f"  {sum(lost.values()):,} of the {n_stored:,} frozen ids dropped: "
              + ", ".join(f"{n:,} {why}" for why, n in lost.items()))
    if paired:
        return report_paired(result, desc)
    if result["status"] != "scored":
        print(f"  {result['status']}")
        return 1
    print(f"  {result['n']:,} scored over {result['n_days']} days")
    for k in ("log_loss", "auc", "accuracy", "ece"):
        print(f"  {k:<9} {result[k]:.4f} +/- {result[k + '_se']:.4f}"
              f"   (SE over {result['n_days']} days)")
    print("  every SE is the larger of a day and a 7-day-block bootstrap")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
