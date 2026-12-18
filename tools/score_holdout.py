"""Score on a holdout, and record that you looked -- before you look.

    python tools/score_holdout.py --set prospective  [--bundle models/model.joblib]
    python tools/score_holdout.py --set confirmation [--note "why this look"]
    python tools/score_holdout.py --set live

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

So a look that crashes is still counted. `--ledger` and `--database` exist for
tests: a non-default ledger is refused for the configured database, and for
any database holding REAL_DATA_MIN or more candidate matches in total, whatever
set is asked for -- so a copy of the real data cannot be scored off the record.
"""

from __future__ import annotations

import argparse
import hashlib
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


def refuse(msg: str) -> int:
    # Accurate about what a refusal read: before the look line the scorer
    # touches start times, modes, flags, rosters and the frozen id list --
    # never a winner, a score or a prediction's outcome.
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
    args = ap.parse_args(argv)

    s = config.load(require_key=False)
    db_path = Path(args.database) if args.database else s.database_path
    ledger = Path(args.ledger)
    real_ledger = ledger.resolve() == holdout.LEDGER.resolve()

    bundle, bundle_path = None, None
    if args.set != "live":
        bundle_path = Path(args.bundle) if args.bundle else s.models_path / "model.joblib"
        bundle = joblib.load(bundle_path)
        # Fitted entirely on development data, and able to prove it: the
        # norms cutoff alone does not say where validation (early stopping,
        # calibration, the margin link) ended.
        b = bundle.get("boundaries") or {}
        fitted = [bundle.get("norms_as_of"), b.get("train_end"), b.get("val_end")]
        if None in fitted:
            return refuse("the bundle does not record its norms cutoff and "
                          "train/validation boundaries")
        if max(fitted) > holdout.DEVELOPMENT_END:
            return refuse(f"the bundle was fitted past the development end "
                          f"({max(fitted)})")

    if not real_ledger and db_path.resolve() == s.database_path.resolve():
        return refuse(f"a look at the configured database is recorded in "
                      f"{holdout.LEDGER}, not {ledger}")

    conn = sqlite3.connect(schema.uri(db_path), uri=True)
    conn.row_factory = sqlite3.Row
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

    commit, dirty = git_commit()
    look = holdout.append_look({
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "set": args.set, "n_candidates": len(cands),
        "candidates_sha256": holdout.ids_digest(cands),
        "window": list(holdout.window(args.set)) if args.set != "live" else None,
        "candidate_started_range": list(started_range(conn, args.set)),
        **({"n_frozen": n_stored} if args.set == "confirmation" else {}),
        "git_commit": commit, "git_dirty": dirty,
        "model": bundle.get("best") if bundle else None,
        "model_sha256": sha256(bundle_path) if bundle_path else None,
        "norms_as_of": bundle.get("norms_as_of") if bundle else None,
        "note": args.note,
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
                  score_model(conn, args.set, bundle, args.min_coverage, args.draws))
    except Exception as e:
        holdout.append_result(look, {"status": "error", "set": args.set,
                                     "n_eligible": len(ids), "ids_sha256": digest,
                                     "error": f"{type(e).__name__}: {e}"}, ledger)
        raise
    finally:
        conn.close()
    holdout.append_result(look, {"set": args.set, "n_eligible": len(ids),
                                 "ids_sha256": digest,
                                 **({"n_frozen": n_stored, "dropped": lost}
                                    if args.set == "confirmation" else {}),
                                 **result}, ledger)

    print(f"look #{look} at the {args.set} set ({len(ids):,} eligible), "
          f"recorded in {ledger}")
    if lost:
        print(f"  {sum(lost.values()):,} of the {n_stored:,} frozen ids dropped: "
              + ", ".join(f"{n:,} {why}" for why, n in lost.items()))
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
