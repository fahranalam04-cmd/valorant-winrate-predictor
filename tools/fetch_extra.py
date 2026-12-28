"""Collect extra per-player history for chosen lobbies, into a separate store.

    tools/fetch_extra.py prepare [--lobbies 2000] [--seed 20261217]
    tools/fetch_extra.py queue-validation
    tools/fetch_extra.py run [--dry-run] [--max-lobbies N] [--until HH:MM]
    tools/fetch_extra.py status
    tools/fetch_extra.py export [--out DIR]
    tools/fetch_extra.py compact

`prepare` picks the training pilot (seeded, training slice only) through the
guarded development connection and writes plan.json. `queue-validation` adds
the validation plan (3,000 lobbies, 125 per day of the validation slice, read
without any result). `run` works through the queue lobby by lobby -- each new
player's stored competitive matches, and their stored MMR history where it can
reach before the target -- prunes each body to items strictly before the
player's latest planned lobby, and journals each request so a later run resumes
where this one stopped. When the queue is done it queues the validation plan if
missing, then a further training batch of 2,000, and carries on. Nothing is
ever written to the crawl database. See docs/DATA-EXTRA.md.

`run` refuses to start between 01:30 and 08:30 local time or while any other
valwr fetcher is running, stops itself a few minutes before 01:30, stands
aside while VALORANT runs, and stops when a STOP file appears in the store.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, time as dtime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from valwr.extra import guards  # noqa: E402
from valwr.extra import plan as plans  # noqa: E402
from valwr.extra.plan import DEFAULT_SEED, choose, first_target  # noqa: E402
from valwr.extra.store import KINDS, Store, compact, export  # noqa: E402

DEFAULT_ROOT = Path("D:/valwr/data/extra")


def make_logger(store: Store):
    def log(msg: str) -> None:
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
        print(line, flush=True)
        try:
            store.root.mkdir(parents=True, exist_ok=True)
            with open(store.log_path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            pass
    return log


def cmd_prepare(args, store: Store) -> int:
    if store.plan_path.exists() and not args.force:
        print(f"{store.plan_path} exists; a new plan would orphan the progress made "
              "against it. Pass --force to replace it.", file=sys.stderr)
        return 1
    from valwr import config
    db = config.load(require_key=False).database_path
    plan = choose(db, args.lobbies, seed=args.seed)
    store.write_plan(plan)
    players = first_target(plan)
    make_logger(store)(f"prepare: {len(plan['lobbies'])} lobbies of {plan['candidates']:,} "
                       f"candidate training matches (seed {plan['seed']}), "
                       f"{len(players):,} unique players, "
                       f"{len(players) * len(KINDS):,} requests planned")
    return 0


VALIDATION_PLAN = "plan-validation.json"


def _db():
    from valwr import config
    return config.load(require_key=False).database_path


def queue_validation(store: Store, db=None) -> str | None:
    if VALIDATION_PLAN in store.queue()["plans"]:
        return None
    plan = plans.choose_validation(db or _db())
    store.append_plan(VALIDATION_PLAN, plan)
    return (f"{VALIDATION_PLAN}: {len(plan['lobbies'])} validation lobbies "
            f"({min(plan['per_day_counts'].values())}-{max(plan['per_day_counts'].values())} "
            f"per day over {len(plan['per_day_counts'])} days)")


def next_plan(store: Store, db=None) -> str | None:
    """What to queue when the queue is done: the validation plan if it is
    missing, else the next training batch. None when nothing is left."""
    added = queue_validation(store, db)
    if added:
        return added
    q = store.queue()
    k = int(q.get("next_train_batch", 1))
    planned = {lob["match_id"] for _, pl in store.plans() for lob in pl["lobbies"]}
    batch = plans.choose_training_batch(db or _db(), k, planned)
    if batch is None:
        return None
    name = f"plan-train-batch-{k:04d}.json"
    store.append_plan(name, batch, next_train_batch=k + 1)
    return f"{name}: {len(batch['lobbies'])} training lobbies"


def cmd_queue_validation(args, store: Store) -> int:
    if not store.queue()["plans"]:
        print("no pilot plan yet; run `prepare` first", file=sys.stderr)
        return 1
    added = queue_validation(store)
    make_logger(store)(f"queue-validation: {added or 'already queued'}")
    return 0


def cmd_run(args, store: Store) -> int:
    log = make_logger(store)
    until = dtime.fromisoformat(args.until) if args.until else None
    try:
        deadline = guards.deadline_for(datetime.now(), until)
    except guards.NotAllowed as e:
        log(f"refused: {e}")
        return 2
    if not store.queue()["plans"]:
        log(f"refused: no plan at {store.plan_path}; run `prepare` first")
        return 2
    lock = guards.Lock(store.lock_path)
    try:
        lock.acquire()
    except guards.NotAllowed as e:
        log(f"refused: {e}")
        return 2
    try:
        def others():
            return guards.other_fetchers(guards.list_python_processes())
        try:
            found = others()
        except guards.NotAllowed as e:
            log(f"refused: {e}")
            return 2
        if found:
            log("refused: another valwr fetcher is running: "
                + "; ".join(f"pid {p.pid}" for p in found))
            return 2
        if store.stop_path.exists():
            log(f"refused: {store.stop_path} exists; delete it to allow a run")
            return 2

        from valwr import config
        from valwr.collect.client import HenrikClient
        from valwr.collect.limiter import TokenBucket
        from valwr.extra.fetch import Fetcher
        from valwr.live import lockfile

        s = config.load(require_key=not args.dry_run)
        prio = guards.lower_own_priority() if not args.dry_run else "unchanged (dry run)"
        limiter = TokenBucket(s.requests_per_minute)
        log(f"=== fetch_extra run, pid {__import__('os').getpid()}, "
            f"{'DRY RUN' if args.dry_run else 'live'}; {s.henrik_tier} tier "
            f"({limiter.stated_per_minute}/min stated, reconciled to the server's quota "
            f"headers); stop by {deadline:%Y-%m-%d %H:%M}; {prio} ===")
        client = None if args.dry_run else HenrikClient(s.henrik_api_key, conn=None,
                                                        limiter=limiter)
        try:
            f = Fetcher(store, client, limiter, s.region, s.platform, log=log,
                        game_running=lockfile.game_is_running, other_fetchers=others,
                        until=until, dry_run=args.dry_run, max_lobbies=args.max_lobbies,
                        extend=None if args.dry_run else (lambda _: next_plan(store)))
            stats = f.run()
        finally:
            if client is not None:
                client.close()
        mins = (time.monotonic() - stats.started) / 60
        log(f"=== stopped: {stats.stop_reason}. {stats.requests} requests in {mins:.1f} min "
            f"({stats.requests / max(mins, 1e-9):.1f}/min), ok {stats.ok}, 404 {stats.not_found}, "
            f"errors {stats.errors}, 429 {stats.rate_limited}, network {stats.transient}; "
            f"{stats.lobbies_completed} lobbies completed; items kept {stats.items_kept:,}, "
            f"dropped as late {stats.items_dropped_late:,}; "
            f"limiter cost/request {getattr(limiter, 'cost_per_request', 0):.2f} ===")
        bad = ("consecutive" in stats.stop_reason or "another valwr" in stats.stop_reason)
        return 3 if bad else 0
    finally:
        lock.release()


def progress(store: Store) -> dict:
    """Per-plan progress and coverage, computed exactly as the run does."""
    from valwr.extra.fetch import Fetcher
    from valwr.extra.plan import work_order
    f = Fetcher(store, None, None, "", "")
    f.done = done = store.done()
    flat = f._state()
    order = work_order(flat)
    per_plan: dict[str, dict] = {}
    for (name, lob, _), (_, new) in zip(flat, order):
        d = per_plan.setdefault(name, {"lobbies": 0, "complete": 0, "requests_left": 0})
        d["lobbies"] += 1
        d["complete"] += all(f.finished(k, p) for p in lob["puuids"] for k in f.wanted(p))
        d["requests_left"] += sum(1 for p in new for k in f.wanted(p) if not f.finished(k, p))
    by = Counter((r["kind"], r["status"]) for r in done.values())
    out = {"plans": per_plan, "players": len(f.cuts),
           "requests_left": sum(d["requests_left"] for d in per_plan.values()),
           "by_kind_status": {f"{k}/{s}": n for (k, s), n in sorted(by.items())}}
    for kind in KINDS:
        pre = sorted(r.get("n_before_target") or 0 for r in done.values()
                     if r["kind"] == kind and r["status"] == "ok")
        if pre:
            out[f"{kind}_before_target"] = {
                "n": len(pre), "median": pre[len(pre) // 2],
                "share_ge_50": round(sum(x >= 50 for x in pre) / len(pre), 3),
                "share_zero": round(sum(x == 0 for x in pre) / len(pre), 3)}
    return out


def cmd_status(args, store: Store) -> int:
    if not store.queue()["plans"]:
        print("no plan yet")
        return 0
    out = progress(store)
    lock = store.lock_path.read_text().split() if store.lock_path.exists() else []
    pid = int(lock[0]) if lock and lock[0].isdigit() else None
    out["running_pid"] = pid if pid and guards._pid_alive(pid) else None
    out["stop_file"] = store.stop_path.exists()
    if store.log_path.exists():
        with open(store.log_path, encoding="utf-8") as fh:
            out["last_log"] = fh.readlines()[-1].strip()[:300]
    print(json.dumps(out, indent=1))
    return 0


def cmd_export(args, store: Store) -> int:
    out = Path(args.out) if args.out else store.root / "items"
    print(json.dumps(export(store, out)))
    return 0


def cmd_compact(args, store: Store) -> int:
    lock = guards.Lock(store.lock_path)
    try:
        lock.acquire()
    except guards.NotAllowed as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    try:
        print(json.dumps(compact(store)))
    finally:
        lock.release()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tools/fetch_extra.py")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="the extra store directory")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--lobbies", type=int, default=2000)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--force", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--max-lobbies", type=int)
    r.add_argument("--until", help="HH:MM local; earlier than the 01:30 stop only")
    sub.add_parser("queue-validation")
    sub.add_parser("status")
    sub.add_parser("compact")
    e = sub.add_parser("export")
    e.add_argument("--out")
    args = ap.parse_args(argv)
    store = Store(Path(args.root))
    return {"prepare": cmd_prepare, "queue-validation": cmd_queue_validation,
            "run": cmd_run, "status": cmd_status, "export": cmd_export,
            "compact": cmd_compact}[args.cmd](args, store)


if __name__ == "__main__":
    raise SystemExit(main())
