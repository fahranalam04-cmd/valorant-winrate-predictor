"""Does the game client hand out the score while a match is running?

    python tools/probe_score.py                 # wait for a match, watch it
    python tools/probe_score.py --hours 12 --out D:/valwr/data/score-probe.jsonl

The in-match model needs the score to change as each round ends. Public notes
on the client's presence disagree about where the score sits and none says how
often it moves, so this watches a real match and writes down what it sees:
the NAMES of the presence fields once, then a line each time the score or
match state changes. No gamertag, player id or match id is printed or saved.

Read-only: a GET to 127.0.0.1 every two seconds, only while VALORANT is up.
Finding out which presence is yours uses live/session.py, which also reads the
client's local token endpoints and, if the client will not say its version,
asks valorant-api.com for the current one.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from valwr.live import lockfile, score, session  # noqa: E402

POLL = 2.0
IDLE = 30.0
RETRY = 10.0
# A key that is itself an identifier: a uuid, or a long run of hex or digits.
ID_KEY = re.compile(r"[0-9a-f]{8}-[0-9a-f-]{20,}|[0-9a-f]{16,}|\d{6,}", re.I)


def shape(node, path="") -> dict[str, str]:
    """Every leaf's path and type, never its value, ids in keys masked."""
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            k = ID_KEY.sub("<id>", str(k))
            out.update(shape(v, f"{path}.{k}" if path else k))
        return out
    return {path: type(node).__name__}


def watch(hours: float, emit, *, sleep=time.sleep, clock=time.time) -> int:
    """Changes seen. Survives the game being closed, restarted or updated."""
    end, last, shown, changes = clock() + hours * 3600, None, None, 0
    lock = puuid = None
    while clock() < end:
        if lock is None:
            if not lockfile.game_is_running():
                sleep(IDLE)
                continue
            try:
                lock = lockfile.read()
                puuid = session.build(lock).puuid
            except Exception as e:                      # noqa: BLE001
                emit({"note": f"client not ready ({type(e).__name__})"})
                lock = None
                sleep(IDLE)
                continue
        data = score.own_presence(lock, puuid)
        if data is None:                                # closed, or a new port
            lock = None
            sleep(RETRY)
            continue
        fields = shape(data)
        if fields != shown:
            shown = fields
            emit({"fields": fields})
        s = score.parse(data)
        state = next((v for v in (score._find(data, k) for k in score.STATES) if v), None)
        now = (state, s and s.ally, s and s.enemy)
        if now != last:
            last, changes = now, changes + 1
            emit({"state": now[0], "ally": now[1], "enemy": now[2]})
        sleep(POLL)
    return changes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="probe_score")
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    def emit(row: dict) -> None:
        line = json.dumps({"at": f"{datetime.now():%Y-%m-%d %H:%M:%S}", **row})
        print(line, flush=True)
        if args.out:
            with open(args.out, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    n = watch(args.hours, emit)
    print(f"  {n} score or state changes seen")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
