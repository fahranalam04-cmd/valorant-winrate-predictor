"""The extra fetcher (valwr/extra, tools/fetch_extra.py), with a fake client.

No test touches the network or the real store: every client here is a fake and
every store lives in tmp_path.
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from valwr.collect.client import HenrikError, RateLimited, TransientError
from valwr.extra import guards
from valwr.extra.fetch import MAX_ERROR_STREAK, Fetcher
from valwr.extra import plan as planmod
from valwr.extra.plan import choose, first_target, work_order
from valwr.extra.store import HARD_CUT, KINDS, Store, export, iter_items, prune
from valwr.model import holdout
from valwr.model.holdout import TRAIN_END, VAL_END
from valwr.store import schema

ROOT = Path(__file__).resolve().parent.parent
DAY = 86400


def iso(t: int) -> str:
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def stored_item(mid: str, t: int) -> dict:
    return {"meta": {"id": mid, "started_at": iso(t), "mode": "competitive",
                     "map": {"name": "Ascent"}, "season": {"short": "e9a1"}},
            "stats": {"team": "Red", "character": {"name": "Jett"}, "tier": 12, "level": 90,
                      "score": 4000, "kills": 20, "deaths": 15, "assists": 5,
                      "shots": {"head": 10, "body": 30, "leg": 2},
                      "damage": {"made": 3000, "received": 2500}},
            "teams": {"red": 13, "blue": 9}}


def mmr_item(mid: str, t: int) -> dict:
    return {"match_id": mid, "date": iso(t), "elo": 1234, "rr": 34, "last_change": 18,
            "tier": {"id": 12, "name": "Gold 1"}, "tier_before_update": {"id": 12},
            "rr_before_update": 16, "afk_penalty": 0, "map": {"name": "Ascent"},
            "season": {"short": "e9a1"}}


def history(kind: str, puuid: str, n_early=3, n_late=2) -> dict:
    make = stored_item if kind == "stored" else mmr_item
    early = [make(f"{puuid}-E{i}", TRAIN_END - (i + 1) * DAY) for i in range(n_early)]
    late = [make(f"{puuid}-LATE{i}", TRAIN_END + i * 3600) for i in range(n_late)]
    return {"status": 200, "data": early + late,
            "results": {"total": n_early + n_late, "returned": n_early + n_late}}


class FakeLimiter:
    cost_per_request = 1.0

    def __init__(self):
        self.penalties = []

    def penalise(self, s):
        self.penalties.append(s)


class FakeClient:
    """Answers like HenrikClient. `script[(kind, puuid)]` is a list of
    outcomes consumed in order (an exception instance is raised); anything
    unscripted gets a normal history."""

    def __init__(self, clock=None, script=None, per_call_seconds=0.0):
        self.calls, self.script, self.clock = [], dict(script or {}), clock
        self.per_call_seconds = per_call_seconds

    def _answer(self, kind, puuid, path):
        self.calls.append((kind, puuid, path, self.clock.now() if self.clock else None))
        if self.clock:
            self.clock.advance(self.per_call_seconds)
        queue = self.script.get((kind, puuid))
        if queue:
            out = queue.pop(0)
            if isinstance(out, Exception):
                raise out
            return out
        return history(kind, puuid)

    def get(self, path, **params):
        assert "stored-matches" in path and params == {"mode": "competitive"}
        return self._answer("stored", path.rsplit("/", 1)[1], path)

    def mmr_history(self, region, platform, puuid):
        return self._answer("mmr", puuid, f"/valorant/v2/by-puuid/stored-mmr-history/"
                                          f"{region}/{platform}/{puuid}")


class Clock:
    def __init__(self, start: datetime):
        self.t0, self.elapsed, self.sleeps = start, 0.0, []

    def now(self):
        return self.t0 + timedelta(seconds=self.elapsed)

    def advance(self, s):
        self.elapsed += s

    def sleep(self, s):
        self.sleeps.append(s)
        self.elapsed += s

    def monotonic(self):
        return self.elapsed


def make_plan(store: Store, n_lobbies=3, overlap=True) -> dict:
    lobbies = []
    for i in range(n_lobbies):
        ps = [f"p{i}-{j}" for j in range(10)]
        if overlap and i:
            ps[0] = "p0-0"                       # one player shared with lobby 0
        lobbies.append({"match_id": f"L{i}", "started_at": TRAIN_END - (10 - i) * DAY,
                        "puuids": sorted(ps)})
    plan = {"seed": 1, "before": TRAIN_END, "candidates": n_lobbies, "lobbies": lobbies}
    store.write_plan(plan)
    return plan


def fetcher(store, client, clock, **kw):
    kw.setdefault("game_running", lambda: False)
    kw.setdefault("other_fetchers", lambda: [])
    return Fetcher(store, client, FakeLimiter() if "limiter" not in kw else kw.pop("limiter"),
                   "na", "pc", log=lambda m: None, now=clock.now, sleep=clock.sleep,
                   monotonic=clock.monotonic, **kw)


EVENING = datetime(2026, 12, 17, 20, 0)


# --- pruning: no item at or after the cut is ever written --------------------

@pytest.mark.parametrize("kind", list(KINDS))
def test_pruning_happens_before_anything_is_written(tmp_path, kind):
    store = Store(tmp_path)
    rec = store.record_ok(kind, "pA", history(kind, "pA"), TRAIN_END, "/x", {},
                          target=TRAIN_END - 2 * DAY)
    assert (rec["n_total"], rec["n_kept"], rec["n_dropped_late"]) == (5, 3, 2)
    assert rec["n_before_target"] == 1          # only the item 3 days before the cut
    assert rec["kept_max"] < TRAIN_END
    body = store.read_body(rec)
    assert all("LATE" not in json.dumps(it) for it in body["data"])
    # The pack holds compressed bytes; decompress every record and search.
    from valwr.store import raw
    import struct
    blob = (tmp_path / "packs" / rec["pack"]).read_bytes()
    n = struct.unpack(">I", blob[:4])[0]
    assert "LATE" not in raw.decompress(blob[4:4 + n])
    assert "LATE" not in (tmp_path / "checkpoint.jsonl").read_text(encoding="utf-8")


def test_an_undated_item_is_dropped_not_kept():
    doc = {"data": [{"match_id": "x", "date": None}, mmr_item("y", TRAIN_END - DAY)]}
    out, counts = prune("mmr", doc, TRAIN_END)
    assert [it["match_id"] for it in out["data"]] == ["y"] and counts["n_undated"] == 1


def test_items_read_back_are_dated_and_before_the_cut(tmp_path):
    store = Store(tmp_path)
    for kind in KINDS:
        store.record_ok(kind, "pA", history(kind, "pA"), TRAIN_END, "/x", {})
    rows = list(iter_items(store, "stored"))
    assert len(rows) == 3 and all(r["started_at"] < TRAIN_END for r in rows)
    assert rows[0]["won"] == 1 and rows[0]["agent"] == "Jett"
    mmr = list(iter_items(store, "mmr"))
    assert len(mmr) == 3 and all(r["date"] < TRAIN_END and r["match_id"] for r in mmr)
    written = export(store, tmp_path / "items")
    assert written == {"stored": 3, "mmr": 3, "targets": 0}
    import pandas as pd
    df = pd.read_parquet(tmp_path / "items" / "mmr")
    assert (df["date"] < TRAIN_END).all() and {"rr_before", "elo", "afk_penalty"} <= set(df)


# --- when it may run ---------------------------------------------------------

@pytest.mark.parametrize("now,expected", [
    (datetime(2026, 12, 17, 20, 0), datetime(2026, 12, 18, 1, 27)),
    (datetime(2026, 12, 18, 0, 30), datetime(2026, 12, 18, 1, 27)),
    (datetime(2026, 12, 17, 8, 30), datetime(2026, 12, 18, 1, 27)),
])
def test_the_deadline_is_three_minutes_before_the_next_0130(now, expected):
    assert guards.deadline_for(now) == expected


@pytest.mark.parametrize("now", [datetime(2026, 12, 18, 1, 30), datetime(2026, 12, 18, 2, 0),
                                 datetime(2026, 12, 18, 8, 29)])
def test_it_refuses_inside_the_quiet_hours(now):
    with pytest.raises(guards.NotAllowed):
        guards.deadline_for(now)


def test_until_can_only_bring_the_stop_earlier():
    from datetime import time as t
    assert guards.deadline_for(EVENING, t(23, 0)) == datetime(2026, 12, 17, 23, 0)
    assert guards.deadline_for(EVENING, t(3, 0)) == datetime(2026, 12, 18, 1, 27)


def test_no_request_is_sent_after_the_deadline(tmp_path):
    store = Store(tmp_path)
    make_plan(store, n_lobbies=3)
    clock = Clock(datetime(2026, 12, 18, 1, 10))
    client = FakeClient(clock, per_call_seconds=120)
    stats = fetcher(store, client, clock).run()
    assert "deadline" in stats.stop_reason
    assert client.calls and all(c[3] < datetime(2026, 12, 18, 1, 27) for c in client.calls)
    assert len(client.calls) < 2 * 28


def test_a_backoff_never_sleeps_past_the_deadline(tmp_path):
    store = Store(tmp_path)
    make_plan(store, n_lobbies=1)
    clock = Clock(datetime(2026, 12, 18, 1, 25))
    first = sorted(store.read_plan()["lobbies"][0]["puuids"])[0]
    client = FakeClient(clock, script={("mmr", first): [TransientError("reset")] * 3},
                        per_call_seconds=30)
    stats = fetcher(store, client, clock).run()
    assert stats.stop_reason == "deadline reached during a network backoff"
    assert clock.sleeps == [60.0, 0.0]               # the 120 s backoff was cut to nothing
    assert clock.now() <= datetime(2026, 12, 18, 1, 27)


# --- other fetchers, the game, the STOP file, the lock ---------------------------

def P(pid, ppid, cmd):
    return guards.Proc(pid, ppid, cmd)


def test_other_fetchers_are_found_and_this_process_is_not():
    procs = [P(10, 9, r"C:\venv\python.exe tools/fetch_extra.py run"),   # launcher (parent)
             P(11, 10, r"C:\Python\python.exe tools/fetch_extra.py run"),  # this process
             P(20, 1, r"pythonw.exe -m valwr.collect.supervise --hours 6"),
             P(21, 1, r"python.exe -m valwr.dash"),
             P(22, 1, r"python.exe -m pytest -q"),
             P(23, 1, r"python.exe tools/fetch_extra.py run"),             # another copy
             P(24, 1, r"python.exe tools/fetch_extra.py status --mmr-lobbies 100"),
             P(25, 1, r"python.exe tools/fetch_extra.py run --dry-run"),
             P(26, 1, r"python.exe tools/fetch_extra.py --root D:/x export"),
             P(27, 1, r"pythonw.exe -u tools/fetch_extra.py run --mmr-lobbies 100")]
    found = {p.pid for p in guards.other_fetchers(procs, own_pid=11, own_ppid=10)}
    assert found == {20, 21, 23, 27}          # status, export and dry runs fetch nothing


def test_another_fetcher_stops_the_run_before_any_request(tmp_path):
    store = Store(tmp_path)
    make_plan(store)
    clock = Clock(EVENING)
    client = FakeClient(clock)
    stats = fetcher(store, client, clock,
                    other_fetchers=lambda: [P(20, 1, "valwr.collect.supervise")]).run()
    assert client.calls == [] and "another valwr fetcher" in stats.stop_reason


def test_failing_to_list_processes_stops_rather_than_assumes(tmp_path):
    store = Store(tmp_path)
    make_plan(store)
    clock = Clock(EVENING)

    def broken():
        raise guards.NotAllowed("could not list processes")
    client = FakeClient(clock)
    stats = fetcher(store, client, clock, other_fetchers=broken).run()
    assert client.calls == [] and "could not list" in stats.stop_reason


def test_it_stands_aside_while_valorant_runs(tmp_path):
    store = Store(tmp_path)
    make_plan(store, n_lobbies=1)
    clock = Clock(EVENING)
    answers = iter([True, True, True, False])
    client = FakeClient(clock)
    stats = fetcher(store, client, clock,
                    game_running=lambda: next(answers, False)).run()
    assert clock.sleeps[:2] == [30.0, 30.0]
    assert stats.stop_reason == "queue finished" and len(client.calls) == 20


def test_a_stop_file_stops_the_run(tmp_path):
    store = Store(tmp_path)
    make_plan(store)
    store.stop_path.write_text("")
    clock = Clock(EVENING)
    client = FakeClient(clock)
    stats = fetcher(store, client, clock).run()
    assert client.calls == [] and "STOP" in stats.stop_reason


def test_only_one_copy_holds_the_lock(tmp_path):
    a = guards.Lock(tmp_path / "fetch.lock", pid_alive=lambda pid: True)
    a.acquire()
    b = guards.Lock(tmp_path / "fetch.lock", pid_alive=lambda pid: True)
    with pytest.raises(guards.NotAllowed):
        b.acquire()
    stale = guards.Lock(tmp_path / "fetch.lock", pid_alive=lambda pid: False)
    stale.acquire()                              # the holder is gone: taken over
    assert stale.held
    stale.release()
    assert not (tmp_path / "fetch.lock").exists()


# --- resuming, retrying, stopping on errors ----------------------------------------

def test_a_second_run_resumes_without_refetching(tmp_path):
    store = Store(tmp_path)
    plan = make_plan(store, n_lobbies=3)
    clock = Clock(EVENING)
    client = FakeClient(clock)
    s1 = fetcher(store, client, clock, max_lobbies=1).run()
    assert s1.lobbies_completed == 1 and len(client.calls) == 20
    s2 = fetcher(store, client, clock).run()
    players = first_target(plan)
    assert len(client.calls) == 2 * len(players) == 2 * 28    # nobody fetched twice
    assert len({(c[0], c[1]) for c in client.calls}) == len(client.calls)
    assert s2.stop_reason == "queue finished" and s2.lobbies_completed == 2


def test_a_torn_checkpoint_line_is_refetched_not_trusted(tmp_path):
    store = Store(tmp_path)
    store.record_ok("mmr", "pA", history("mmr", "pA"), TRAIN_END, "/x", {})
    with open(store.checkpoint, "a", encoding="utf-8") as fh:
        fh.write('{"key": "stored:pA", "kind": "stored", "sta')
    assert set(store.done()) == {"mmr:pA"}


def test_a_429_retries_the_same_item_and_three_in_a_row_stop(tmp_path):
    store = Store(tmp_path)
    make_plan(store, n_lobbies=1)
    first = sorted(store.read_plan()["lobbies"][0]["puuids"])[0]
    clock = Clock(EVENING)
    lim = FakeLimiter()
    client = FakeClient(clock, script={("mmr", first): [RateLimited(7), RateLimited(None)]})
    stats = fetcher(store, client, clock, limiter=lim).run()
    assert lim.penalties == [7, 60.0] and store.done()[f"mmr:{first}"]["status"] == "ok"
    assert stats.stop_reason == "queue finished"

    store2 = Store(tmp_path / "b")
    make_plan(store2, n_lobbies=1)
    client2 = FakeClient(clock, script={("mmr", first): [RateLimited(1)] * 3})
    stats2 = fetcher(store2, client2, clock).run()
    assert "consecutive 429s" in stats2.stop_reason and store2.done() == {}


def test_404_is_final_and_server_errors_are_retried_then_given_up(tmp_path):
    store = Store(tmp_path)
    make_plan(store, n_lobbies=1)
    a, b = sorted(store.read_plan()["lobbies"][0]["puuids"])[:2]
    clock = Clock(EVENING)
    script = {("mmr", a): [HenrikError("404 on /x: not found")],
              ("stored", b): [HenrikError("500 on /x: boom")] * 3}
    client = FakeClient(clock, script=script)
    for _ in range(3):
        fetcher(store, client, clock).run()
    done = store.done()
    assert done[f"mmr:{a}"]["status"] == "not_found"
    assert sum(1 for c in client.calls if c[:2] == ("mmr", a)) == 1
    assert done[f"stored:{b}"]["status"] == "failed" and done[f"stored:{b}"]["attempts"] == 3
    assert sum(1 for c in client.calls if c[:2] == ("stored", b)) == 3


def test_a_run_of_failures_stops_rather_than_hammers(tmp_path):
    store = Store(tmp_path)
    make_plan(store, n_lobbies=3)
    clock = Clock(EVENING)

    class Down(FakeClient):
        def _answer(self, kind, puuid, path):
            self.calls.append((kind, puuid, path, None))
            raise HenrikError("502 on /x: bad gateway")
    client = Down(clock)
    stats = fetcher(store, client, clock).run()
    assert len(client.calls) == MAX_ERROR_STREAK and "consecutive failed" in stats.stop_reason


def test_a_dry_run_sends_nothing(tmp_path):
    store = Store(tmp_path)
    make_plan(store)
    clock = Clock(EVENING)
    stats = fetcher(store, None, clock, dry_run=True).run()
    assert stats.requests == 0 and stats.stop_reason == "dry run"
    assert not store.checkpoint.exists()


def test_only_dated_history_endpoints_are_ever_requested(tmp_path):
    """Current-rank endpoints describe today -- the future of every training
    match -- so the fetcher must never ask for them."""
    store = Store(tmp_path)
    make_plan(store, n_lobbies=2)
    clock = Clock(EVENING)
    client = FakeClient(clock)
    fetcher(store, client, clock).run()
    import re
    paths = {re.sub(r"/na(/pc)?/[^/]+$", "", c[2]) for c in client.calls}
    assert paths == {"/valorant/v2/by-puuid/stored-mmr-history",
                     "/valorant/v1/by-puuid/stored-matches"}
    assert all("/mmr/" not in k for k in KINDS.values())


def test_work_is_lobby_by_lobby_and_deduplicated(tmp_path):
    plan = make_plan(Store(tmp_path), n_lobbies=3)
    order = work_order(plan)
    assert [len(ps) for _, ps in order] == [10, 9, 9]
    assert first_target(plan)["p0-0"] == plan["lobbies"][0]["started_at"]


# --- choosing the lobbies ----------------------------------------------------------

def _match(conn, mid, t, mode="competitive", winner="Blue", n_blue=5, n_red=5):
    conn.execute("INSERT INTO matches (match_id, started_at, map, mode, region, winner, "
                 "ingested_at) VALUES (?,?,?,?,?,?,?)", (mid, t, "Ascent", mode, "na", winner, t))
    for i in range(n_blue + n_red):
        conn.execute("INSERT INTO match_players (match_id, puuid, team, agent, started_at, won) "
                     "VALUES (?,?,?,?,?,?)",
                     (mid, f"{mid}-p{i}", "Blue" if i < n_blue else "Red", "Jett", t, None))


def test_lobbies_are_chosen_from_the_training_slice_only(tmp_path):
    db = tmp_path / "valwr.db"
    conn = schema.connect(db)
    schema.create_all(conn)
    for i in range(30):
        _match(conn, f"T{i:02d}", TRAIN_END - (i + 1) * 3600)
    for i in range(10):
        _match(conn, f"V{i:02d}", TRAIN_END + i * 3600)           # validation slice
    _match(conn, "SWIFT", TRAIN_END - 99, mode="swiftplay")
    _match(conn, "NOWIN", TRAIN_END - 98, winner=None)
    _match(conn, "SHORT", TRAIN_END - 97, n_red=4)
    conn.commit()
    conn.close()
    a = choose(db, 12, seed=5)
    b = choose(db, 12, seed=5)
    assert a["lobbies"] == b["lobbies"]                          # seeded
    ids = [lob["match_id"] for lob in a["lobbies"]]
    assert len(ids) == 12 and all(i.startswith("T") for i in ids)
    assert a["candidates"] == 31                   # SHORT passes the pre-filter only
    assert all(lob["started_at"] < TRAIN_END and len(lob["puuids"]) == 10 for lob in a["lobbies"])
    assert "winner" not in json.dumps(a) and "won" not in json.dumps(a)
    with pytest.raises(ValueError):
        choose(db, 5, before=TRAIN_END + 1)


# --- the command line --------------------------------------------------------------

def _tool():
    spec = importlib.util.spec_from_file_location("fetch_extra", ROOT / "tools" / "fetch_extra.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_command_refuses_inside_the_quiet_hours(tmp_path, monkeypatch):
    tool = _tool()
    store = Store(tmp_path)
    make_plan(store)

    class Night(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 18, 2, 0)
    monkeypatch.setattr(tool, "datetime", Night)
    assert tool.main(["--root", str(tmp_path), "run", "--dry-run"]) == 2
    assert "quiet hours" in store.log_path.read_text(encoding="utf-8")


def test_the_command_refuses_when_another_fetcher_runs(tmp_path, monkeypatch):
    tool = _tool()
    store = Store(tmp_path)
    make_plan(store)

    class Evening(datetime):
        @classmethod
        def now(cls, tz=None):
            return EVENING
    monkeypatch.setattr(tool, "datetime", Evening)
    monkeypatch.setattr(guards, "list_python_processes",
                        lambda: [P(20, 1, "pythonw.exe -m valwr.collect.supervise")])
    assert tool.main(["--root", str(tmp_path), "run", "--dry-run"]) == 2
    assert "another valwr fetcher" in store.log_path.read_text(encoding="utf-8")
    assert not store.lock_path.exists()


def test_mmr_history_only_where_it_can_reach_before_the_target(tmp_path):
    """MMR history for validation lobbies and training lobbies from October
    2026 on; stored matches for every lobby."""
    store = Store(tmp_path)
    old = {"match_id": "OLD", "started_at": planmod.MMR_FROM - DAY,
           "puuids": [f"o{j}" for j in range(10)]}
    new = {"match_id": "NEW", "started_at": planmod.MMR_FROM + DAY,
           "puuids": [f"n{j}" for j in range(10)]}
    store.write_plan({"kind": "train", "before": TRAIN_END, "lobbies": [old, new]})
    clock = Clock(EVENING)
    client = FakeClient(clock)
    stats = fetcher(store, client, clock).run()
    mmr = {c[1] for c in client.calls if c[0] == "mmr"}
    assert mmr == set(new["puuids"]) and sum(c[0] == "stored" for c in client.calls) == 20
    assert stats.lobbies_completed == 2 and stats.stop_reason == "queue finished"
    assert fetcher(store, client, clock).run().requests == 0            # nothing left
    assert planmod.mmr_wanted({"kind": "validation"}, old)


def test_requests_never_start_faster_than_the_configured_rate(tmp_path):
    """The limiter spends whatever the server's window allows; for cheap
    endpoints that was more than the tier's configured rate, so the fetcher
    adds its own ceiling at the limiter's effective_per_minute."""
    store = Store(tmp_path)
    make_plan(store, n_lobbies=2)
    clock = Clock(EVENING)
    lim = FakeLimiter()
    lim.effective_per_minute = 27
    client = FakeClient(clock, per_call_seconds=0.5)
    fetcher(store, client, clock, limiter=lim).run()
    starts = [c[3] for c in client.calls]
    gaps = [(b - a).total_seconds() for a, b in zip(starts, starts[1:])]
    assert len(starts) == 38 and min(gaps) >= 60 / 27 - 1e-6
    span = (starts[-1] - starts[0]).total_seconds() / 60
    assert (len(starts) - 1) / span <= 27 + 1e-6


# --- per-lobby cuts, the queue, the validation plan -----------------------------------

def spread_history(kind, puuid, times):
    make = stored_item if kind == "stored" else mmr_item
    return {"status": 200, "data": [make(f"{puuid}-{t}", t) for t in times]}


class TimedClient(FakeClient):
    """Every player's history holds one item at each of `times`."""

    def __init__(self, clock, times):
        super().__init__(clock)
        self.times = times

    def _answer(self, kind, puuid, path):
        self.calls.append((kind, puuid, path, None))
        return spread_history(kind, puuid, self.times)


def _all_pack_dates(store):
    out = []
    for kind in KINDS:
        for rec in store.done().values():
            if rec["status"] == "ok" and rec["kind"] == kind:
                out += [planmod_item_date(kind, it) for it in store.read_body(rec)["data"]]
    return out


def planmod_item_date(kind, it):
    from valwr.extra.store import item_date
    return item_date(kind, it)


def _pack_text(store):
    from valwr.store import raw
    import struct
    out = []
    for f in sorted(store.packs.glob("raw-*.pack")):
        blob, i = f.read_bytes(), 0
        while i < len(blob):
            (n,) = struct.unpack(">I", blob[i:i + 4])
            out.append(raw.decompress(blob[i + 4:i + 4 + n]))
            i += 4 + n
    return "\n".join(out)


def test_each_player_is_stored_once_cut_at_their_latest_target(tmp_path):
    store = Store(tmp_path)
    t1, t2 = TRAIN_END - 20 * DAY, TRAIN_END - 10 * DAY
    a = {"match_id": "A", "started_at": t1, "puuids": ["shared"] + [f"a{j}" for j in range(9)]}
    b = {"match_id": "B", "started_at": t2, "puuids": ["shared"] + [f"b{j}" for j in range(9)]}
    store.write_plan({"kind": "train", "before": TRAIN_END, "lobbies": [a, b]})
    times = [t1 - DAY, t1, t1 + DAY, t2, t2 + DAY, TRAIN_END + DAY]
    clock = Clock(EVENING)
    client = TimedClient(clock, times)
    fetcher(store, client, clock).run()
    assert sum(1 for c in client.calls if c[1] == "shared") == 2        # once per kind
    done = store.done()
    rec = done["stored:shared"]
    assert rec["cut"] == t2 and rec["targets"] == [["A", t1], ["B", t2]]
    assert rec["n_before_target"] == 1                                   # before t1
    kept = [planmod_item_date("stored", it) for it in store.read_body(rec)["data"]]
    assert kept == [t1 - DAY, t1, t1 + DAY]                              # strictly < t2
    a0 = [planmod_item_date("stored", it) for it in store.read_body(done["stored:a0"])["data"]]
    assert a0 == [t1 - DAY]                                              # strictly < t1
    assert all(t < t2 for t in _all_pack_dates(store))
    rows = list(iter_items(store, "stored"))
    assert all(r["started_at"] < r["cut"] for r in rows)


def test_validation_plan_pruning_never_writes_its_results_or_anything_later(tmp_path):
    """A validation lobby's players are stored strictly before the lobby's
    start: never the lobby itself, nothing after it, nothing at or after
    VAL_END -- not in the pack, not in the journal."""
    store = Store(tmp_path)
    store.write_plan({"kind": "train", "before": TRAIN_END, "lobbies": []})
    v_start = TRAIN_END + 5 * DAY
    lob = {"match_id": "VLOBBY", "started_at": v_start, "puuids": [f"v{j}" for j in range(10)]}
    store.append_plan("plan-validation.json", {"kind": "validation", "before": VAL_END,
                                               "lobbies": [lob]})
    times = [TRAIN_END - DAY, v_start - 60, v_start, v_start + 60, VAL_END - 1, VAL_END,
             VAL_END + 30 * DAY]
    clock = Clock(EVENING)
    client = TimedClient(clock, times)
    stats = fetcher(store, client, clock).run()
    assert stats.stop_reason == "queue finished"
    assert sum(c[0] == "mmr" for c in client.calls) == 10               # validation: MMR too
    dates = _all_pack_dates(store)
    assert dates and max(dates) == v_start - 60 and all(t < v_start for t in dates)
    text = _pack_text(store) + store.checkpoint.read_text(encoding="utf-8")
    for t in times[2:]:
        assert f"-{t}" not in text                                      # ids of late items
    for rec in store.done().values():
        assert rec["cut"] == v_start and rec["targets"] == [["VLOBBY", v_start]]
        assert rec["n_kept"] == 2 and rec["n_dropped_late"] == 5


def test_nothing_at_or_after_val_end_can_be_written(tmp_path):
    with pytest.raises(ValueError):
        prune("stored", {"data": []}, VAL_END + 1)
    with pytest.raises(ValueError):
        Store(tmp_path).record_ok("stored", "p", {"data": []}, HARD_CUT + 1, "/x", {})
    out, _ = prune("stored", spread_history("stored", "p", [VAL_END - 1, VAL_END]), HARD_CUT)
    assert len(out["data"]) == 1


def test_an_older_record_is_cut_back_without_a_request(tmp_path):
    """Pilot records were cut at TRAIN_END; the next run re-prunes them to
    the player's own latest target from the stored bytes."""
    store = Store(tmp_path)
    t = TRAIN_END - 10 * DAY
    lob = {"match_id": "L", "started_at": t, "puuids": [f"p{j}" for j in range(10)]}
    store.write_plan({"kind": "train", "before": TRAIN_END, "lobbies": [lob]})
    for p in lob["puuids"]:
        for kind in KINDS:
            store.record_ok(kind, p, spread_history(kind, p, [t - DAY, t, t + DAY]),
                            TRAIN_END, "/x", {})
    clock = Clock(EVENING)
    client = FakeClient(clock)
    stats = fetcher(store, client, clock).run()
    assert client.calls == [] and stats.stop_reason == "queue finished"
    rec = store.done()["stored:p0"]
    assert rec["cut"] == t and rec["repruned_from"] == TRAIN_END and rec["n_kept"] == 1
    assert [planmod_item_date("stored", it) for it in store.read_body(rec)["data"]] == [t - DAY]


def test_a_later_target_refetches_a_player_cut_too_early(tmp_path):
    store = Store(tmp_path)
    t1 = TRAIN_END - 10 * DAY
    a = {"match_id": "A", "started_at": t1, "puuids": [f"p{j}" for j in range(10)]}
    store.write_plan({"kind": "train", "before": TRAIN_END, "lobbies": [a]})
    clock = Clock(EVENING)
    client = FakeClient(clock)
    fetcher(store, client, clock).run()
    n = len(client.calls)
    later = {"match_id": "V", "started_at": TRAIN_END + DAY,
             "puuids": ["p0"] + [f"v{j}" for j in range(9)]}
    store.append_plan("plan-validation.json", {"kind": "validation", "lobbies": [later]})
    fetcher(store, client, clock).run()
    again = [c for c in client.calls[n:] if c[1] == "p0"]
    assert len(again) == 2 and store.done()["stored:p0"]["cut"] == TRAIN_END + DAY


def test_when_the_queue_is_done_the_next_plan_is_queued_and_fetched(tmp_path):
    store = Store(tmp_path)
    make_plan(store, n_lobbies=1)
    added = []

    def extend(plans):
        if added:
            return None
        lob = {"match_id": "X", "started_at": TRAIN_END - DAY,
               "puuids": [f"x{j}" for j in range(10)]}
        store.append_plan("plan-train-batch-0001.json", {"kind": "train", "lobbies": [lob]},
                          next_train_batch=2)
        added.append(1)
        return "plan-train-batch-0001.json"
    clock = Clock(EVENING)
    client = FakeClient(clock)
    stats = fetcher(store, client, clock, extend=extend).run()
    assert stats.stop_reason == "queue finished" and stats.lobbies_completed == 2
    assert len(client.calls) == 40
    assert store.queue() == {"plans": ["plan.json", "plan-train-batch-0001.json"],
                             "next_train_batch": 2}


def _val_db(tmp_path):
    db = tmp_path / "valwr.db"
    conn = schema.connect(db)
    schema.create_all(conn)
    for d in range(planmod.VALIDATION_DAYS):
        for k in range(4):
            _match(conn, f"V{d:02d}-{k}", TRAIN_END + d * DAY + k * 3600)
    _match(conn, "VSHORT", TRAIN_END + 3600 + 5, n_red=4)
    _match(conn, "VSWIFT", TRAIN_END + 3600 + 6, mode="swiftplay")
    _match(conn, "TRAINING", TRAIN_END - 60)
    _match(conn, "AFTER", VAL_END)
    _match(conn, "LATER", VAL_END + 3 * DAY)
    conn.commit()
    conn.close()
    return db


def test_the_validation_plan_is_seeded_stratified_and_inside_the_slice(tmp_path):
    db = _val_db(tmp_path)
    a = planmod.choose_validation(db, per_day=3, seed=7)
    b = planmod.choose_validation(db, per_day=3, seed=7)
    assert a["lobbies"] == b["lobbies"]
    assert len(a["lobbies"]) == 3 * 24 and set(a["per_day_counts"].values()) == {3}
    days = [(lob["started_at"] - TRAIN_END) // DAY for lob in a["lobbies"]]
    assert all(days.count(d) == 3 for d in range(24))
    ids = {lob["match_id"] for lob in a["lobbies"]}
    assert not ids & {"VSHORT", "VSWIFT", "TRAINING", "AFTER", "LATER"}
    assert all(TRAIN_END <= lob["started_at"] < VAL_END and len(lob["puuids"]) == 10
               for lob in a["lobbies"])
    assert a["before"] == VAL_END and "winner" not in json.dumps(a)


def test_the_validation_read_touches_only_the_allowed_columns(tmp_path, monkeypatch):
    """Every statement the validation chooser sends, as SQLite ran it (with
    bound values): only match id, start, queue and the roster (puuid, team);
    no winner, score, rounds or per-player stat; bounded below VAL_END."""
    import re
    db = _val_db(tmp_path)
    ran = []
    real = holdout.open_development

    def traced(path):
        conn = real(path)
        conn.set_trace_callback(ran.append)
        return conn
    monkeypatch.setattr(holdout, "open_development", traced)
    planmod.choose_validation(db, per_day=2, seed=3)
    assert ran
    allowed = set().union(*planmod.VALIDATION_COLUMNS.values()) | {"matches", "match_players"}
    keywords = {"select", "from", "where", "and", "in", "competitive"}
    for sql in ran:
        assert re.match(r"^SELECT ", sql), sql
        words = {w.lower() for w in re.findall(r"[A-Za-z_][A-Za-z_0-9]*", re.sub(r"'[^']*'", "", sql))}
        assert words <= allowed | keywords, (words - allowed - keywords, sql)
        for bad in ("winner", "won", "rounds", "score", "kills", "deaths", "assists",
                    "rr", "data_quality", "*"):
            assert bad not in re.findall(r"[A-Za-z_*]+", sql.lower()), (bad, sql)
    bounds = [sql for sql in ran if "started_at <" in sql]
    assert len(bounds) == 24
    for sql in bounds:
        lo, hi = map(int, re.findall(r"started_at >= (\d+) AND started_at < (\d+)", sql)[0])
        assert TRAIN_END <= lo < hi <= VAL_END
    assert all("started_at" in sql or "match_players" in sql for sql in ran)


def test_the_cut_lobby_itself_is_dropped_even_if_its_clock_runs_early(tmp_path):
    store = Store(tmp_path)
    t = TRAIN_END + 3 * DAY
    doc = {"data": [stored_item("VLOBBY", t - 5), stored_item("OLDER", t - DAY)]}
    rec = store.record_ok("stored", "p", doc, t, "/x", {}, targets=[["VLOBBY", t]])
    assert [it["meta"]["id"] for it in store.read_body(rec)["data"]] == ["OLDER"]


def test_compact_keeps_every_live_record_readable_and_moves_old_bytes_aside(tmp_path):
    from valwr.extra.store import compact
    store = Store(tmp_path)
    t = TRAIN_END - 10 * DAY
    lob = {"match_id": "L", "started_at": t, "puuids": [f"p{j}" for j in range(10)]}
    store.write_plan({"kind": "train", "before": TRAIN_END, "lobbies": [lob]})
    for p in lob["puuids"]:
        store.record_ok("stored", p, spread_history("stored", p, [t - DAY, t + DAY]),
                        TRAIN_END, "/x", {})
    store.record_failure("mmr", "p0", "not_found", "404", 1)
    clock = Clock(EVENING)
    fetcher(store, FakeClient(clock), clock).run()                       # re-prunes
    before = {k: (r["status"], store.read_body(r)["data"] if r["status"] == "ok" else None)
              for k, r in store.done().items()}
    out = compact(store)
    after = {k: (r["status"], store.read_body(r)["data"] if r["status"] == "ok" else None)
             for k, r in store.done().items()}
    assert after == before and out["bodies_copied"] == sum(s == "ok" for s, _ in before.values())
    assert len(list(tmp_path.glob("packs-superseded-*"))) == 1
    assert len(list(tmp_path.glob("checkpoint-superseded-*.jsonl"))) == 1
    assert all(f"-{t + DAY}" not in x for x in _pack_text(store).split("\n"))


def test_a_failed_refetch_keeps_the_earlier_body_readable(tmp_path):
    store = Store(tmp_path)
    t1 = TRAIN_END - 10 * DAY
    a = {"match_id": "A", "started_at": t1, "puuids": [f"p{j}" for j in range(10)]}
    store.write_plan({"kind": "train", "before": TRAIN_END, "lobbies": [a]})
    clock = Clock(EVENING)
    fetcher(store, TimedClient(clock, [t1 - DAY]), clock).run()
    later = {"match_id": "V", "started_at": TRAIN_END + DAY,
             "puuids": ["p0"] + [f"v{j}" for j in range(9)]}
    store.append_plan("plan-validation.json", {"kind": "validation", "lobbies": [later]})
    client = FakeClient(clock, script={("stored", "p0"): [HenrikError("404 on /x: gone")]})
    fetcher(store, client, clock).run()
    rec = store.done()["stored:p0"]
    assert rec["status"] == "not_found" and rec["previous_ok"]["cut"] == t1
    assert [r["started_at"] for r in iter_items(store, "stored") if r["puuid"] == "p0"] == [t1 - DAY]


def test_a_record_written_after_a_torn_line_survives(tmp_path):
    store = Store(tmp_path)
    store.record_ok("mmr", "pA", history("mmr", "pA"), TRAIN_END, "/x", {})
    with open(store.checkpoint, "a", encoding="utf-8") as fh:
        fh.write('{"key": "stored:pA", "kind": "stored", "sta')
    store.record_ok("mmr", "pB", history("mmr", "pB"), TRAIN_END, "/x", {})
    assert set(store.done()) == {"mmr:pA", "mmr:pB"}


def test_a_plan_written_but_never_queued_can_be_queued(tmp_path):
    store, plan = Store(tmp_path), {"kind": "train", "lobbies": [], "created_at": 2}
    (tmp_path / "plan-x.json").write_text(json.dumps({**plan, "created_at": 1}), encoding="utf-8")
    with pytest.raises(FileExistsError):
        store.append_plan("plan-x.json", {**plan, "other": 1})
    store.append_plan("plan-x.json", plan)
    assert store.queue()["plans"] == ["plan-x.json"]
    with pytest.raises(FileExistsError):
        store.append_plan("plan-x.json", plan)


@pytest.mark.parametrize("code, out", [(1, ""), (0, ""), (0, "999999\t1\tpython other.py\n")],
                         ids=["failed", "empty", "without this process"])
def test_an_unreadable_process_list_is_not_an_empty_one(monkeypatch, code, out):
    monkeypatch.setattr(guards.subprocess, "run", lambda *a, **k:
                        guards.subprocess.CompletedProcess(a, code, out, ""))
    with pytest.raises(guards.NotAllowed, match="could not list"):
        guards.list_python_processes()


def test_the_watchdog_is_not_a_fetcher_but_its_crawler_is():
    P = guards.Proc
    found = guards.other_fetchers([P(20, 1, "python -m valwr.collect.watchdog"),
                                   P(21, 20, "python -m valwr.collect.supervise")], 11, 10)
    assert [p.pid for p in found] == [21]
