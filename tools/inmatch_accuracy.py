"""Plain accuracy of the gate-passed match model, by round. Descriptive only.

    python tools/inmatch_accuracy.py valwr/inmatch/candidates/match_ma2.py

Writes reports/inmatch_accuracy.json.

The gate judges log loss; accuracy is easier to say out loud. This scores
that model's own judged predictions on the validation matches the gate used, beside
the score table (B1) fitted on train. It decides nothing and refuses any
candidate whose newest verdict is not a PASS of exactly the files on disk.

The headline round, 18, was fixed beforehand: it was the best round on the
inner validation matches, all of which come before these.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from install_inmatch import passed  # noqa: E402

from valwr.inmatch import baselines as bl  # noqa: E402
from valwr.inmatch import features, gate, split  # noqa: E402

OUT = ROOT / "reports/inmatch_accuracy.json"
HEADLINE_ROUND = 18
BARS = (0.8, 0.9)


def table(s: pd.DataFrame) -> dict:
    """Accuracy and match-clustered standard errors, from one row per state:
    match_id, round_no, y (Blue won), p (model), b1 (score table)."""
    ok = (s["p"] > .5) == (s["y"] == 1)
    ok_b1 = (s["b1"] > .5) == (s["y"] == 1)
    conf = np.maximum(s["p"], 1 - s["p"])

    def row(m):
        a = ok[m].groupby(s["match_id"][m]).agg(["sum", "size"])
        acc = a["sum"].sum() / a["size"].sum()
        se = np.sqrt(((a["sum"] - acc * a["size"]) ** 2).sum()) / a["size"].sum()
        return {"accuracy": round(float(acc), 4), "se": round(float(se), 4),
                "score_only": round(float(ok_b1[m].mean()), 4),
                "states": int(m.sum()), "matches": int(len(a))}
    every = pd.Series(True, index=s.index)
    return {"all_rounds": row(every),
            "by_round": {str(r): row(s["round_no"] == r) for r in range(24)
                         if (s["round_no"] == r).any()},
            "confident": {str(b): {**row(conf >= b), "share": round(float((conf >= b).mean()), 4)}
                          for b in BARS}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="inmatch_accuracy")
    ap.add_argument("candidate", type=Path)
    cand, source = gate.load_candidate(ap.parse_args(argv).candidate)
    # The prior's manifest names the commit that built it, and is rewritten for
    # each new candidate. The judged one keeps its own copy, <name>.prior.manifest.json; the digest only
    # matches the ledger if it, and everything else, is byte for byte the same.
    gate.prior_manifest_path = lambda table: Path(table).with_name(
        f"{cand.name}.prior.manifest.json")
    digest = gate.candidate_digest(cand, source)
    verdict = passed(gate.LEDGER, cand.name, digest)
    index = split.load("match_index", eligible_only=False, columns=["winner", "map", "eligible"])
    index = index[index["eligible"].astype(bool)]
    states = {sp: gate._match_states(features.load(
        gate.BASELINE_FEATURES, [sp], labels=gate.BASELINE_LABELS), index) for sp in ("train", "val")}
    t, v = states["train"], states["val"]
    b1 = bl.ScoreTable().fit(*(t[c].to_numpy() for c in ("own", "opp", "attacking")),
                               t["map"], t["y"].to_numpy())
    v["b1"] = b1.predict_frame(v)
    for c in ("y", "b1"):
        v[c] = np.where(v["blue_view"], v[c], 1 - v[c])
    s = v[["match_id", "round_no", "y", "b1"]].merge(
        gate.read_predictions(cand.predictions, "match")[0], on=["match_id", "round_no"], validate="1:1")
    out = {"candidate": cand.name, "candidate_sha256": digest,
           "gate_verdict": verdict["timestamp"], "slice": "validation (development data)",
           "train_matches": len(set(gate._ids(cand.train_match_ids))),
           "headline_round": HEADLINE_ROUND, **table(s)}
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("all_rounds", "confident")}, indent=1))
    for r, x in out["by_round"].items():
        print(f"{r:>3} {x['accuracy']:.4f} +/- {x['se']:.4f}  score only {x['score_only']:.4f}  {x['matches']:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
