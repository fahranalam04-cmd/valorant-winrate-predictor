"""The extra store: pruned responses in pack files, and a checkpoint journal.

Plain files rather than SQLite, on purpose. The crawl database must not be
written to, and test/test_holdout.py fails any new module that opens a
database outside its guarded/exempt lists, so a separate SQLite file would
need an exemption only the owner can grant. Files need none, and at pilot scale
they are easy to read into pandas (see `iter_items` and `export`).

Layout under the root (D:/valwr/data/extra by default):

    plan.json            the training pilot (tools/fetch_extra.py prepare)
    plan-*.json          later plans: validation, training batches
    queue.json           the plans, in the order they are fetched
    checkpoint.jsonl     one line per finished request: the resumable state
    packs/raw-NNNN.pack  length-prefixed zlib JSON bodies, after pruning
    fetch.log            progress log
    fetch.lock           pid of the running fetcher

**Pruned per lobby, not verbatim.** A player's history runs up to the day it is
fetched, so it carries results of matches after their planned lobbies --
validation, test and holdout matches among them. Each body is pruned *before
anything is written*, raw bodies included, to items dated strictly before the
player's cut: the start of their latest planned lobby. The journal line lists
every target (match id, start) so features are built strictly before each one,
and records only how many items were removed. Nothing dated at or after
HARD_CUT (VAL_END) can be written whatever the cut: `prune` refuses a later one.
"""

from __future__ import annotations

import json
import os
import struct
import time
from pathlib import Path
from typing import Any, Iterator

from valwr.model.holdout import VAL_END
from valwr.store import normalize, raw

# Nothing at or after this is ever written, whatever a plan says.
HARD_CUT = VAL_END

PACK_LIMIT = 256 * 1024 * 1024          # rotate pack files at ~256 MB

# What each kind of request is, as stored in the journal. Only endpoints that
# return dated, per-match history are here. The current-rank endpoints
# (/v3/by-puuid/mmr and kin) describe today, i.e. the future of every training
# match, and are deliberately absent: they are useful live, never for training.
KINDS = {
    # Henrik's stored MMR history: one entry per competitive match, with the
    # match id, its date, and RR/elo after it (rr_before_update before it).
    "mmr": "/valorant/v2/by-puuid/stored-mmr-history/{region}/{platform}/{puuid}",
    # Henrik's stored matches for the player: their own stats per match, with
    # the match's start time and the round score. Lighter than a v4 matchlist
    # and not limited to the newest 10 per call.
    "stored": "/valorant/v1/by-puuid/stored-matches/{region}/{puuid}",
}


def item_date(kind: str, item: dict) -> int | None:
    """Unix start time of one history item, or None if it has none."""
    try:
        if kind == "stored":
            return normalize.parse_started_at((item.get("meta") or {}).get("started_at"))
        if kind == "mmr":
            return normalize.parse_started_at(item.get("date"))
    except normalize.ParseError:
        return None
    raise ValueError(f"unknown kind {kind!r}")


def item_match_id(kind: str, item: dict) -> str | None:
    if kind == "stored":
        return (item.get("meta") or {}).get("id")
    return item.get("match_id")


def prune(kind: str, doc: dict, keep_before: int,
          exclude_ids: frozenset = frozenset()) -> tuple[dict, dict]:
    """Drop every item not strictly dated before `keep_before`.

    Returns (pruned document, counts). An undated item is dropped too: it
    cannot be placed before or after anything. An item whose match id is in
    `exclude_ids` (the lobby the cut is set at) is dropped whatever its date:
    a second guard on the target's own result, should a clock disagree.
    """
    if keep_before > HARD_CUT:
        raise ValueError(f"cut {keep_before} is past the hard cut {HARD_CUT}")
    items = doc.get("data")
    if not isinstance(items, list):
        items = []
    kept, dropped, undated, dates = [], 0, 0, []
    for it in items:
        t = item_date(kind, it) if isinstance(it, dict) else None
        if t is None:
            undated += 1
        elif t < keep_before and item_match_id(kind, it) not in exclude_ids:
            kept.append(it)
            dates.append(t)
        else:
            dropped += 1
    out = {k: v for k, v in doc.items() if k != "data"}
    out["data"] = kept
    counts = {"n_total": len(items), "n_kept": len(kept), "n_dropped_late": dropped,
              "n_undated": undated,
              "kept_min": min(dates) if dates else None,
              "kept_max": max(dates) if dates else None}
    return out, counts


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.packs = self.root / "packs"
        self.checkpoint = self.root / "checkpoint.jsonl"
        self.plan_path = self.root / "plan.json"
        self.queue_path = self.root / "queue.json"
        self.log_path = self.root / "fetch.log"
        self.lock_path = self.root / "fetch.lock"
        self.stop_path = self.root / "STOP"

    # --- plan -----------------------------------------------------------
    def write_plan(self, plan: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.plan_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(plan), encoding="utf-8")
        os.replace(tmp, self.plan_path)

    def read_plan(self) -> dict:
        return json.loads(self.plan_path.read_text(encoding="utf-8"))

    # --- the queue of plans --------------------------------------------------
    def queue(self) -> dict:
        if self.queue_path.exists():
            return json.loads(self.queue_path.read_text(encoding="utf-8"))
        return {"plans": [self.plan_path.name] if self.plan_path.exists() else [],
                "next_train_batch": 1}

    def plans(self) -> list[tuple[str, dict]]:
        out = []
        for name in self.queue()["plans"]:
            plan = json.loads((self.root / name).read_text(encoding="utf-8"))
            plan.setdefault("kind", "train")
            out.append((name, plan))
        return out

    def append_plan(self, name: str, plan: dict, **queue_updates) -> None:
        """Write a plan file, then add it to the queue (atomic replaces)."""
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / name
        # The same plan outside the queue is a kill between the two writes.
        def content(p):
            return {k: v for k, v in p.items() if k != "created_at"}
        if path.exists() and (name in self.queue()["plans"] or content(json.loads(
                path.read_text(encoding="utf-8"))) != content(json.loads(json.dumps(plan)))):
            raise FileExistsError(f"{path} exists")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(plan), encoding="utf-8")
        os.replace(tmp, path)
        q = self.queue()
        q["plans"].append(name)
        q.update(queue_updates)
        tmp = self.queue_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(q, indent=1), encoding="utf-8")
        os.replace(tmp, self.queue_path)

    # --- journal ----------------------------------------------------------
    def done(self) -> dict[str, dict]:
        """Every finished request, keyed '<kind>:<puuid>' (the last line wins).

        A torn last line -- the process killed mid-write -- is ignored, so its
        request is simply fetched again.
        """
        out: dict[str, dict] = {}
        if not self.checkpoint.exists():
            return out
        with open(self.checkpoint, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict) and "key" in rec:
                    out[rec["key"]] = rec
        return out

    def _journal(self, rec: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        torn = False                # a line cut off by a kill must not swallow this one
        if self.checkpoint.exists() and self.checkpoint.stat().st_size:
            with open(self.checkpoint, "rb") as fh:
                fh.seek(-1, os.SEEK_END)
                torn = fh.read(1) != b"\n"
        with open(self.checkpoint, "a", encoding="utf-8") as fh:
            if torn:
                fh.write("\n")
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    # --- packs ------------------------------------------------------------
    def _current_pack(self, size: int) -> Path:
        self.packs.mkdir(parents=True, exist_ok=True)
        existing = sorted(self.packs.glob("raw-*.pack"))
        if existing and existing[-1].stat().st_size + size <= PACK_LIMIT:
            return existing[-1]
        return self.packs / f"raw-{len(existing) + 1:04d}.pack"

    def _append_pack(self, body: bytes) -> tuple[str, int, int]:
        path = self._current_pack(len(body) + 4)
        with open(path, "ab") as fh:
            offset = fh.tell()
            fh.write(struct.pack(">I", len(body)))
            fh.write(body)
            fh.flush()
            os.fsync(fh.fileno())
        return path.name, offset, len(body)

    def read_body(self, rec: dict) -> Any:
        with open(self.packs / rec["pack"], "rb") as fh:
            fh.seek(rec["offset"])
            (n,) = struct.unpack(">I", fh.read(4))
            if n != rec["length"]:
                raise ValueError(f"pack record length mismatch for {rec['key']}")
            return json.loads(raw.decompress(fh.read(n)))

    # --- recording ----------------------------------------------------------
    def record_ok(self, kind: str, puuid: str, doc: dict, keep_before: int,
                  path: str, params: dict, target: int | None = None,
                  targets: list | None = None, fetched_at: int | None = None,
                  repruned_from: int | None = None) -> dict:
        """Prune to `keep_before` (the player's cut), then write the body and
        its journal line, in that order: a crash between the two leaves an
        orphan pack record, never a journal line pointing at nothing.

        `targets` -- every (match_id, start) the player is planned in -- is
        recorded so features can be built strictly before each one. `target`
        (the earliest) only feeds a coverage count."""
        cut_ids = frozenset(m for m, t in (targets or []) if t == keep_before)
        pruned, counts = prune(kind, doc, keep_before, cut_ids)
        if target is not None:
            counts["n_before_target"] = sum(
                1 for it in pruned["data"] if (item_date(kind, it) or target) < target)
        fetched_at = fetched_at or int(time.time())
        pruned.pop("_extra", None)
        pruned["_extra"] = {"kind": kind, "puuid": puuid, "endpoint": path,
                            "params": params, "fetched_at": fetched_at,
                            "keep_before": keep_before, "cut": keep_before,
                            "targets": targets, **counts}
        pack, offset, length = self._append_pack(
            raw.compress(json.dumps(pruned, sort_keys=True)))
        rec = {"key": f"{kind}:{puuid}", "kind": kind, "puuid": puuid, "status": "ok",
               "fetched_at": fetched_at, "keep_before": keep_before, "cut": keep_before,
               "targets": targets, "pack": pack, "offset": offset, "length": length,
               "results": doc.get("results") if isinstance(doc.get("results"), dict) else None,
               **counts}
        if repruned_from is not None:
            rec["repruned_from"] = repruned_from
        self._journal(rec)
        return rec

    def reprune(self, rec: dict, cut: int, targets: list | None = None,
                target: int | None = None) -> dict:
        """Rewrite a stored body at an earlier cut, with no request. The new
        journal line supersedes the old; the old bytes stay in their pack
        until `compact` moves live records to fresh packs."""
        if cut >= rec_cut(rec):
            raise ValueError("reprune only ever cuts earlier")
        body = self.read_body(rec)
        extra = body.pop("_extra", {}) or {}
        return self.record_ok(rec["kind"], rec["puuid"], body, cut,
                              extra.get("endpoint", ""), extra.get("params", {}),
                              target=target, targets=targets,
                              fetched_at=rec.get("fetched_at"), repruned_from=rec_cut(rec))

    def record_failure(self, kind: str, puuid: str, status: str, detail: str,
                       attempts: int, previous_ok: dict | None = None) -> dict:
        """A failed request. `previous_ok` -- the body stored earlier at a
        smaller cut, when a later target forced this refetch -- stays readable:
        it is still valid for the earlier targets."""
        rec = {"key": f"{kind}:{puuid}", "kind": kind, "puuid": puuid, "status": status,
               "fetched_at": int(time.time()), "detail": detail[:300], "attempts": attempts}
        if previous_ok:
            rec["previous_ok"] = previous_ok
        self._journal(rec)
        return rec


def live_body(rec: dict) -> dict | None:
    """The journal record whose body is readable for this key: the record
    itself if ok, else the earlier ok record a failed refetch kept."""
    if rec.get("status") == "ok":
        return rec
    return rec.get("previous_ok")


def rec_cut(rec: dict) -> int:
    """The cut a stored record was pruned at (older records: keep_before)."""
    return int(rec.get("cut", rec.get("keep_before")))


# --- reading back ----------------------------------------------------------

STORED_COLS = ["puuid", "match_id", "started_at", "mode", "map", "season", "cluster",
               "team", "agent", "tier", "level", "score", "kills", "deaths", "assists",
               "headshots", "bodyshots", "legshots", "damage_made", "damage_received",
               "rounds_blue", "rounds_red", "won", "fetched_at", "cut"]
MMR_COLS = ["puuid", "match_id", "date", "elo", "rr", "last_change", "tier",
            "tier_before", "rr_before", "afk_penalty", "rr_penalty", "refunded_rr",
            "was_derank_protected", "is_placement_match", "competitive_movement",
            "season", "map", "queue_id", "match_length_ms", "fetched_at", "cut"]


def _stored_row(puuid: str, it: dict, fetched_at: int) -> dict:
    meta, st = it.get("meta") or {}, it.get("stats") or {}
    teams, shots, dmg = it.get("teams") or {}, st.get("shots") or {}, st.get("damage") or {}
    team = (st.get("team") or "").lower()
    blue, red = teams.get("blue"), teams.get("red")
    won = None
    if isinstance(blue, int) and isinstance(red, int) and blue != red and team in ("blue", "red"):
        won = int((blue > red) == (team == "blue"))
    return {"puuid": puuid, "match_id": meta.get("id"),
            "started_at": item_date("stored", it), "mode": meta.get("mode"),
            "map": (meta.get("map") or {}).get("name"),
            "season": (meta.get("season") or {}).get("short"), "cluster": meta.get("cluster"),
            "team": st.get("team"), "agent": (st.get("character") or {}).get("name"),
            "tier": st.get("tier"), "level": st.get("level"), "score": st.get("score"),
            "kills": st.get("kills"), "deaths": st.get("deaths"), "assists": st.get("assists"),
            "headshots": shots.get("head"), "bodyshots": shots.get("body"),
            "legshots": shots.get("leg"), "damage_made": dmg.get("made"),
            "damage_received": dmg.get("received"), "rounds_blue": blue, "rounds_red": red,
            "won": won, "fetched_at": fetched_at}


def _mmr_row(puuid: str, it: dict, fetched_at: int) -> dict:
    return {"puuid": puuid, "match_id": it.get("match_id"), "date": item_date("mmr", it),
            "elo": it.get("elo"), "rr": it.get("rr"), "last_change": it.get("last_change"),
            "tier": (it.get("tier") or {}).get("id"),
            "tier_before": (it.get("tier_before_update") or {}).get("id"),
            "rr_before": it.get("rr_before_update"), "afk_penalty": it.get("afk_penalty"),
            "rr_penalty": it.get("rr_penalty"), "refunded_rr": it.get("refunded_rr"),
            "was_derank_protected": it.get("was_derank_protected"),
            "is_placement_match": it.get("is_placement_match"),
            "competitive_movement": it.get("competitive_movement"),
            "season": (it.get("season") or {}).get("short"),
            "map": (it.get("map") or {}).get("name"), "queue_id": it.get("queue_id"),
            "match_length_ms": it.get("match_length"), "fetched_at": fetched_at}


def iter_items(store: Store, kind: str) -> Iterator[dict]:
    """One flat row per stored history item of `kind`, every row dated.

    Rows carry the item's own date (`started_at` for stored matches, `date`
    for MMR entries) and the fetch time. Features must use only rows dated
    strictly before the target match AND, for MMR, never the target's own
    match_id: an MMR entry's rr/elo/tier/last_change are AFTER its match.
    """
    make = {"stored": _stored_row, "mmr": _mmr_row}[kind]
    for rec in store.done().values():
        rec = live_body(rec)
        if rec is None or rec.get("kind") != kind:
            continue
        doc = store.read_body(rec)
        keep_before = rec_cut(rec)
        for it in doc.get("data") or []:
            row = make(rec["puuid"], it, rec["fetched_at"])
            row["cut"] = keep_before
            date = row["started_at" if kind == "stored" else "date"]
            # Pruned at write time; asserted again so a hand-edited pack
            # cannot slip a later item through.
            if date is None or date >= keep_before:
                raise ValueError(f"{rec['key']}: item dated {date} not before {keep_before}")
            yield row


def export(store: Store, out_dir: Path, chunk: int = 200_000) -> dict[str, int]:
    """Write items to parquet parts under out_dir/<kind>/, chunked to keep
    memory flat. Returns rows written per kind."""
    import pandas as pd
    written = {}
    for kind, cols in (("stored", STORED_COLS), ("mmr", MMR_COLS)):
        d = Path(out_dir) / kind
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("part-*.parquet"):
            old.unlink()
        buf, part, n = [], 0, 0
        for row in iter_items(store, kind):
            buf.append(row)
            if len(buf) >= chunk:
                part += 1
                pd.DataFrame(buf, columns=cols).to_parquet(d / f"part-{part:05d}.parquet", index=False)
                n += len(buf)
                buf = []
        if buf:
            part += 1
            pd.DataFrame(buf, columns=cols).to_parquet(d / f"part-{part:05d}.parquet", index=False)
            n += len(buf)
        written[kind] = n
    # Every (plan, target match, start, player): features for a target use only
    # that player's rows dated strictly before the target's start.
    rows = [{"plan": name, "plan_kind": plan.get("kind"), "match_id": lob["match_id"],
             "started_at": lob["started_at"], "puuid": p}
            for name, plan in store.plans() for lob in plan["lobbies"] for p in lob["puuids"]]
    pd.DataFrame(rows, columns=["plan", "plan_kind", "match_id", "started_at", "puuid"]) \
        .to_parquet(Path(out_dir) / "targets.parquet", index=False)
    written["targets"] = len(rows)
    return written


def compact(store: Store) -> dict:
    """Copy only the live (latest) records into fresh packs and a fresh
    journal; move the old ones aside (packs-superseded-<time>/ and
    checkpoint-superseded-<time>.jsonl) for the owner to delete. Run only
    while no fetcher holds the lock. Nothing is deleted here."""
    import shutil
    stamp = time.strftime("%Y%m%d-%H%M%S")
    live = store.done()
    new = Store(store.root / f"compact-{stamp}")
    n = 0
    def copy(r: dict) -> dict:
        body = store.read_body(r)
        pack, offset, length = new._append_pack(raw.compress(json.dumps(body, sort_keys=True)))
        return {**r, "pack": pack, "offset": offset, "length": length}
    for rec in live.values():
        if rec.get("status") == "ok":
            rec = copy(rec)
            n += 1
        elif rec.get("previous_ok"):
            rec = {**rec, "previous_ok": copy(rec["previous_ok"])}
            n += 1
        new._journal(rec)
    store.packs.rename(store.root / f"packs-superseded-{stamp}")
    store.checkpoint.rename(store.root / f"checkpoint-superseded-{stamp}.jsonl")
    if new.packs.exists():
        new.packs.rename(store.packs)
    else:
        store.packs.mkdir()
    if new.checkpoint.exists():
        shutil.move(str(new.checkpoint), str(store.checkpoint))
    new.root.rmdir()
    return {"live_records": len(live), "bodies_copied": n,
            "moved_aside": f"packs-superseded-{stamp}, checkpoint-superseded-{stamp}.jsonl"}
