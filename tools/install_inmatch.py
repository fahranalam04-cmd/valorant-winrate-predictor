"""Put a gate-passed in-match model on the dashboard.

    python tools/install_inmatch.py valwr/inmatch/candidates/match_ml1.py

Copies the candidate's own model file to models/inmatch.pkl. Refuses unless the
newest verdict for that candidate in the gate's ledger is a PASS of exactly
these files (candidate_sha256: code, predictions, training ids, prior, model).
Refuses too if that run was past the third attempt or on uncommitted code, or if
the dashboard cannot get a number from the model. Keeps the judged prior's
manifest as <candidate>.prior.manifest.json, which tools/inmatch_accuracy.py reads.
Delete models/inmatch.pkl to switch the live number off again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from valwr import config  # noqa: E402
from valwr.inmatch import gate  # noqa: E402
from valwr.live import inmatch  # noqa: E402
from valwr.live.score import Score  # noqa: E402


MAX_ATTEMPTS = 3            # reports/inmatch_preregistration.md


class Refused(RuntimeError):
    pass


def passed(ledger: Path, name: str, digest: str) -> dict:
    """The verdict line that allows serving, or Refused with the reason."""
    rows = []
    for line in Path(ledger).read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            rows.append({"event": "unreadable"})
    rows = [r if isinstance(r, dict) else {"event": "unreadable"} for r in rows]
    mine = [r for r in rows if r.get("event") == "verdict" and r.get("candidate") == name
            and r.get("kind") == "match"]
    if not mine:
        raise Refused(f"{name} has no verdict in {ledger}")
    if mine[-1]["verdict"] != "PASS":
        raise Refused(f"{name}'s newest verdict is {mine[-1]['verdict']}")
    if mine[-1]["candidate_sha256"] != digest:
        raise Refused(f"{name} passed, but its files have changed since")
    row = mine[-1]
    if row.get("attempt", 1) > MAX_ATTEMPTS:
        raise Refused(f"{name} passed on attempt {row['attempt']}; only {MAX_ATTEMPTS} count")
    started = [r for r in rows if r.get("event") == "started" and r.get("run_id") == row.get("run_id")]
    if not started or started[-1].get("dirty") is not False:
        raise Refused(f"{name}'s run did not start from a clean, recorded commit")
    # A later run with no verdict, or a line cut off, counts as a failed attempt.
    later = rows[max(i for i, r in enumerate(rows) if r is row) + 1:]
    done = {r.get("run_id") for r in rows if r.get("event") == "verdict"}
    if any(r.get("event") == "unreadable" or (r.get("event") == "started" and r.get("kind") == "match"
           and r.get("run_id") not in done) for r in later):
        raise Refused(f"a gate run after {name}'s PASS did not finish")
    return row


def check_live(path: Path) -> None:
    """Refused unless the dashboard gets a probability from this model, both with
    every round seen and joining late."""
    model = pickle.loads(Path(path).read_bytes())
    seen, late = inmatch.Rounds(), inmatch.Rounds()
    for ally, enemy in ((0, 0), (1, 0), (1, 1), (2, 1)):
        seen.see(Score(ally, enemy))
    for ally, enemy in ((0, 0), (2, 1)):
        late.see(Score(ally, enemy))
    for rounds in (seen, late):
        try:
            p = inmatch.probability(model, rounds, "Blue", "Ascent", 0.5)["own_probability"]
        except Exception as e:                      # noqa: BLE001 -- any failure refuses
            raise Refused(f"the dashboard cannot run this model: {type(e).__name__}: {e}") from e
        if not (math.isfinite(p) and 0 < p < 1):
            raise Refused(f"the dashboard would show {p}")


def install(candidate: Path, models: Path, ledger: Path | None = None) -> str:
    cand, source = gate.load_candidate(candidate)
    row = passed(ledger or gate.LEDGER, cand.name, gate.candidate_digest(cand, source))
    model, = cand.artifacts
    check_live(model)
    target = Path(models) / inmatch.MODEL_FILE
    tmp = target.with_suffix(".tmp")
    shutil.copyfile(model, tmp)
    os.replace(tmp, target)
    table = (cand.prior or {}).get("table")
    if table:
        kept = Path(table).with_name(f"{cand.name}.prior.manifest.json")
        shutil.copyfile(gate.prior_manifest_path(table), kept)
    sha = hashlib.sha256(target.read_bytes()).hexdigest()
    print(f"  installed {cand.name} (sha256 {sha[:12]}, gate PASS {row['timestamp']}) "
          f"at {target}")
    return sha


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="install_inmatch")
    ap.add_argument("candidate", type=Path)
    args = ap.parse_args(argv)
    try:
        install(args.candidate, config.load(require_key=False).models_path)
    except Refused as e:
        print(f"  refused: {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
