"""The extra fetch loop: lobby by lobby through the queue of plans.

Every request goes through the project's own HenrikClient and TokenBucket
(valwr/collect), which reconcile against the server's quota headers after each
response; nothing here paces requests itself. On top of that this loop:

* never starts requests faster than the configured rate (the limiter's
  effective_per_minute, below the tier's stated limit): the limiter alone
  spends whatever the server's window allows, and for these cheap stored
  endpoints the server allowed more than the configured tier rate;
* checks, before every request, the clock (stop a few minutes before 01:30),
  a STOP file, VALORANT running (stand aside, like the crawler) and, every
  OTHER_CHECK_SECONDS, whether another valwr fetcher has started (stop);
* prunes each body at the player's cut -- the start of their latest planned
  lobby -- before writing, and re-prunes (no request) any stored body whose
  cut is later than a plan now needs; a body cut earlier than a newly planned
  lobby needs is fetched again;
* retries a 429 on the same item after penalising the limiter for the
  server's Retry-After, and stops after MAX_429_STREAK in a row;
* backs off on network failures (60 s doubling, capped, never past the
  deadline) and stops after MAX_TRANSIENT_STREAK in a row;
* records any other HTTP error against the item (404 = nothing stored for
  that player), retries it up to MAX_ATTEMPTS across runs, and stops after
  MAX_ERROR_STREAK consecutive failed requests rather than hammer.
"""

from __future__ import annotations

import re
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

from valwr.collect.client import HenrikError, RateLimited, TransientError
from valwr.extra import guards
from valwr.extra.plan import (cuts, first_target, flatten, mmr_players, player_targets,
                              work_order)
from valwr.extra.store import HARD_CUT, KINDS, Store, rec_cut

MAX_429_STREAK = 3
MAX_TRANSIENT_STREAK = 5
MAX_ERROR_STREAK = 10
MAX_ATTEMPTS = 3
MAX_TRANSIENT_BACKOFF = 300.0
OTHER_CHECK_SECONDS = 120.0
GAME_POLL_SECONDS = 30.0


@dataclass
class Stats:
    requests: int = 0
    ok: int = 0
    not_found: int = 0
    errors: int = 0
    rate_limited: int = 0
    transient: int = 0
    lobbies_completed: int = 0
    items_kept: int = 0
    items_dropped_late: int = 0
    started: float = field(default_factory=time.monotonic)
    stop_reason: str = ""


class Fetcher:
    def __init__(self, store: Store, client, limiter, region: str, platform: str,
                 log: Callable[[str], None] = print,
                 now: Callable[[], datetime] = datetime.now,
                 sleep: Callable[[float], None] = time.sleep,
                 monotonic: Callable[[], float] = time.monotonic,
                 game_running: Callable[[], bool] | None = None,
                 other_fetchers: Callable[[], list] | None = None,
                 until=None, dry_run: bool = False, max_lobbies: int | None = None,
                 extend: Callable[[list], str | None] | None = None):
        self.store, self.client, self.limiter = store, client, limiter
        self.region, self.platform = region, platform
        self.log, self.now, self.sleep, self.monotonic = log, now, sleep, monotonic
        self.game_running = game_running or (lambda: False)
        self.other_fetchers = other_fetchers or (lambda: [])
        self.until, self.dry_run, self.max_lobbies = until, dry_run, max_lobbies
        # Called when every queued plan is done: queues the next plan and
        # returns its name, or None when there is nothing left to queue.
        self.extend = extend
        self.stats = Stats(started=monotonic())
        self._last_other_check = None
        self._last_request = None
        per_min = getattr(limiter, "effective_per_minute", None)
        self.min_interval = 60.0 / per_min if per_min else 0.0

    # --- guards -----------------------------------------------------------
    def _time_left(self) -> float:
        return (self.deadline - self.now()).total_seconds()

    def _may_continue(self) -> bool:
        """Every guard, checked before every request. Sets stop_reason."""
        if self._time_left() <= 0:
            self.stats.stop_reason = f"deadline {self.deadline:%H:%M} reached"
            return False
        if self.store.stop_path.exists():
            self.stats.stop_reason = f"STOP file present ({self.store.stop_path})"
            return False
        t = self.monotonic()
        if self._last_other_check is None or t - self._last_other_check >= OTHER_CHECK_SECONDS:
            self._last_other_check = t
            try:
                others = self.other_fetchers()
            except guards.NotAllowed as e:
                self.stats.stop_reason = str(e)
                return False
            if others:
                self.stats.stop_reason = ("another valwr fetcher is running: "
                                          + "; ".join(f"pid {p.pid}" for p in others))
                return False
        if self.game_running():
            self.log("  VALORANT is running -- standing aside so the dashboard has the quota")
            while self.game_running():
                if self._time_left() <= GAME_POLL_SECONDS or self.store.stop_path.exists():
                    self.stats.stop_reason = "stood aside for VALORANT until the deadline/STOP"
                    return False
                self.sleep(GAME_POLL_SECONDS)
            self.log("  VALORANT closed -- fetching again")
            self._last_other_check = None
            return self._may_continue()
        return True

    def _sleep_capped(self, seconds: float) -> bool:
        """Sleep, but never past the deadline. False if the deadline cut it."""
        left = self._time_left()
        if seconds >= left:
            self.sleep(max(0.0, left))
            return False
        self.sleep(seconds)
        return True

    # --- one request ----------------------------------------------------------
    def _request(self, kind: str, puuid: str):
        path = KINDS[kind].format(region=self.region, platform=self.platform, puuid=puuid)
        params = {"mode": "competitive"} if kind == "stored" else {}
        if kind == "mmr":
            return path, params, self.client.mmr_history(self.region, self.platform, puuid)
        return path, params, self.client.get(path, **params)

    def _fetch_item(self, kind: str, puuid: str, prior_attempts: int) -> str:
        """Fetch one item until it is recorded. Returns 'ok', 'recorded'
        (a failure written to the journal) or 'stop'."""
        streak_429 = streak_net = 0
        while True:
            if not self._may_continue():
                return "stop"
            if self._last_request is not None and self.min_interval:
                gap = self.min_interval - (self.monotonic() - self._last_request)
                if gap > 0 and not self._sleep_capped(gap):
                    self.stats.stop_reason = f"deadline {self.deadline:%H:%M} reached"
                    return "stop"
            self._last_request = self.monotonic()
            try:
                self.stats.requests += 1
                path, params, doc = self._request(kind, puuid)
            except RateLimited as e:
                self.stats.rate_limited += 1
                streak_429 += 1
                if streak_429 >= MAX_429_STREAK:
                    self.stats.stop_reason = f"{streak_429} consecutive 429s"
                    return "stop"
                wait = e.retry_after or 60.0
                self.log(f"  [429] backing off {wait:.0f}s (streak {streak_429})")
                self.limiter.penalise(wait)
                if not self._sleep_capped(wait):
                    self.stats.stop_reason = "deadline reached during a 429 backoff"
                    return "stop"
                continue
            except TransientError as e:
                self.stats.transient += 1
                streak_net += 1
                if streak_net >= MAX_TRANSIENT_STREAK:
                    self.stats.stop_reason = f"{streak_net} consecutive network failures"
                    return "stop"
                wait = min(60.0 * 2 ** (streak_net - 1), MAX_TRANSIENT_BACKOFF)
                self.log(f"  [net] {e} -- retrying in {wait:.0f}s (streak {streak_net})")
                if not self._sleep_capped(wait):
                    self.stats.stop_reason = "deadline reached during a network backoff"
                    return "stop"
                continue
            except HenrikError as e:
                code = _status_of(e)
                self.error_streak += 1
                prev = self.done.get(f"{kind}:{puuid}") or {}
                keep = prev if prev.get("status") == "ok" else prev.get("previous_ok")
                if code == 404:
                    self.stats.not_found += 1
                    rec = self.store.record_failure(kind, puuid, "not_found", str(e),
                                                    prior_attempts + 1, keep)
                else:
                    self.stats.errors += 1
                    status = "failed" if prior_attempts + 1 >= MAX_ATTEMPTS else "error"
                    rec = self.store.record_failure(kind, puuid, status, str(e),
                                                    prior_attempts + 1, keep)
                    self.log(f"  [http {code}] {kind} {puuid[:8]}: {str(e)[:120]}")
                self.done[rec["key"]] = rec
                if self.error_streak >= MAX_ERROR_STREAK:
                    self.stats.stop_reason = (f"{self.error_streak} consecutive failed "
                                              "requests -- stopping rather than hammer")
                    return "stop"
                return "recorded"
            self.error_streak = 0
            rec = self.store.record_ok(kind, puuid, doc, self.cuts[puuid], path, params,
                                       target=self.targets.get(puuid),
                                       targets=self.ptargets.get(puuid))
            self.stats.ok += 1
            self.stats.items_kept += rec["n_kept"]
            self.stats.items_dropped_late += rec["n_dropped_late"]
            self.done[rec["key"]] = rec
            return "ok"

    # --- the run ----------------------------------------------------------
    def _state(self) -> list:
        """Flatten the queue and work out every player's cut and kinds."""
        flat = flatten(self.store.plans())
        self.ptargets = player_targets(flat)
        self.cuts = {p: min(c, HARD_CUT) for p, c in cuts(flat).items()}
        self.targets = first_target(flat)
        self.mmr = mmr_players(flat)
        return flat

    def wanted(self, p: str) -> tuple[str, ...]:
        return tuple(k for k in KINDS if k != "mmr" or p in self.mmr)

    def finished(self, kind: str, p: str) -> bool:
        rec = self.done.get(f"{kind}:{p}")
        if rec is None:
            return False
        if rec["status"] in ("not_found", "failed"):
            return True
        return rec["status"] == "ok" and rec_cut(rec) >= self.cuts[p]

    def _reprune_all(self) -> int:
        """Bodies stored at a later cut than the queue now needs are cut back
        to it, from the stored bytes -- no request."""
        n = 0
        for key, rec in list(self.done.items()):
            p = rec.get("puuid")
            if rec.get("status") == "ok" and p in self.cuts and rec_cut(rec) > self.cuts[p]:
                if not self.dry_run:
                    self.done[key] = self.store.reprune(rec, self.cuts[p], self.ptargets[p],
                                                        self.targets[p])
                n += 1
        return n

    def run(self) -> Stats:
        self.deadline = guards.deadline_for(self.now(), self.until)
        self.error_streak = 0
        self.done = self.store.done()
        attempted_now: set[str] = set()
        n_lobbies = 0
        while True:
            flat = self._state()
            order = work_order(flat)
            repruned = self._reprune_all()

            def lobby_done(lob: dict) -> bool:
                return all(self.finished(k, p) for p in lob["puuids"] for k in self.wanted(p))

            todo = sum(1 for _, ps in order for p in ps for k in self.wanted(p)
                       if not self.finished(k, p))
            by_plan: dict[str, list[int]] = {}
            for (name, lob, _), (_, _) in zip(flat, order):
                c = by_plan.setdefault(name, [0, 0])
                c[0] += 1
                c[1] += lobby_done(lob)
            self.log("queue: " + "; ".join(f"{n} {d}/{t} lobbies done"
                                             for n, (t, d) in by_plan.items())
                     + f"; {len(self.cuts)} players, {todo} requests to go; "
                     + (f"{repruned} stored bodies {'would be ' if self.dry_run else ''}"
                        f"re-pruned to a per-lobby cut; " if repruned else "")
                     + f"stop at {self.deadline:%Y-%m-%d %H:%M}")
            if self.dry_run:
                self.log("dry run: no request sent, nothing written")
                self.stats.stop_reason = "dry run"
                return self.stats

            stop = False
            for lob, players in order:
                pending = [(k, p) for p in players for k in self.wanted(p)
                           if not self.finished(k, p)]
                if not pending:
                    continue
                if self.max_lobbies is not None and n_lobbies >= self.max_lobbies:
                    self.stats.stop_reason = f"--max-lobbies {self.max_lobbies} reached"
                    stop = True
                    break
                n_lobbies += 1
                for kind, p in pending:
                    prior = int((self.done.get(f"{kind}:{p}") or {}).get("attempts") or 0)
                    attempted_now.add(f"{kind}:{p}")
                    if self._fetch_item(kind, p, prior) == "stop":
                        stop = True
                        break
                if stop:
                    break
                if lobby_done(lob):
                    self.stats.lobbies_completed += 1
                self._report(lob, attempted_now)
            if stop:
                break
            left = sum(1 for _, ps in order for p in ps for k in self.wanted(p)
                       if not self.finished(k, p))
            if left:
                # Items that failed with a retryable error: retried on the next
                # run, not in a tight loop now.
                self.stats.stop_reason = f"queue done except {left} items to retry next run"
                break
            added = self.extend(self.store.plans()) if self.extend else None
            if not added:
                self.stats.stop_reason = "queue finished"
                break
            self.log(f"queued {added}")
        return self.stats

    def _report(self, lob: dict, attempted_now: set[str]) -> None:
        """One line per lobby: how much fetched history lies before each new
        player's (earliest) target, and the measured throughput."""
        parts = []
        for kind in KINDS:
            recs = [self.done[k] for k in (f"{kind}:{p}" for p in lob["puuids"])
                    if k in attempted_now and self.done.get(k, {}).get("status") == "ok"]
            if recs:
                pre = [r.get("n_before_target") or 0 for r in recs]
                parts.append(f"{kind}: {len(recs)} ok, before-target items median "
                             f"{statistics.median(pre):.0f} (>=50: {sum(x >= 50 for x in pre)}, "
                             f"0: {sum(x == 0 for x in pre)})")
        s = self.stats
        mins = max((self.monotonic() - s.started) / 60, 1e-9)
        cost = getattr(self.limiter, "cost_per_request", None)
        self.log(f"  lobby {lob['match_id'][:8]} ({datetime.fromtimestamp(lob['started_at']):%Y-%m-%d}) | "
                 + " | ".join(parts or ["no new players"])
                 + f" || {s.requests} req, {s.requests / mins:.1f}/min"
                 + (f", cost/req {cost:.1f}" if isinstance(cost, (int, float)) else "")
                 + (f", server quota {self.limiter.server_remaining}/{self.limiter.server_limit}"
                    if getattr(self.limiter, "server_remaining", None) is not None else "")
                 + f", ok {s.ok}, 404 {s.not_found}, err {s.errors}, 429 {s.rate_limited}"
                 + f", lobbies done {s.lobbies_completed}")


_STATUS = re.compile(r"^(\d{3}) on ")


def _status_of(e: HenrikError) -> int | None:
    m = _STATUS.match(str(e))
    return int(m.group(1)) if m else None
