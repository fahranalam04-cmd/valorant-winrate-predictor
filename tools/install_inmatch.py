"""Put a gate-passed in-match model on the dashboard.

    python tools/install_inmatch.py valwr/inmatch/candidates/match_ml1.py

Copies the candidate's own model file to models/inmatch.pkl. Refuses unless the
newest verdict for that candidate in the gate's ledger is a PASS of exactly
these files (candidate_sha256: code, predictions, training ids, prior, model).
Delete models/inmatch.pkl to switch the live number off again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from valwr import config  # noqa: E402
from valwr.inmatch import gate  # noqa: E402
from valwr.live import inmatch  # noqa: E402


class Refused(RuntimeError):
    pass


def passed(ledger: Path, name: str, digest: str) -> dict:
    """The verdict line that allows serving, or Refused with the reason."""
    rows = [json.loads(x) for x in Path(ledger).read_text(encoding="utf-8").splitlines() if x]
    mine = [r for r in rows if r.get("event") == "verdict" and r.get("candidate") == name
            and r.get("kind") == "match"]
    if not mine:
        raise Refused(f"{name} has no verdict in {ledger}")
    if mine[-1]["verdict"] != "PASS":
        raise Refused(f"{name}'s newest verdict is {mine[-1]['verdict']}")
    if mine[-1]["candidate_sha256"] != digest:
        raise Refused(f"{name} passed, but its files have changed since")
    return mine[-1]


def install(candidate: Path, models: Path, ledger: Path | None = None) -> str:
    cand, source = gate.load_candidate(candidate)
    row = passed(ledger or gate.LEDGER, cand.name, gate.candidate_digest(cand, source))
    model, = cand.artifacts
    target = Path(models) / inmatch.MODEL_FILE
    tmp = target.with_suffix(".tmp")
    shutil.copyfile(model, tmp)
    os.replace(tmp, target)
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
