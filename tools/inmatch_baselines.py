"""Fit the in-match baselines on train; report on val and dev-test.

    .venv/Scripts/python.exe tools/inmatch_baselines.py [--base DEV_DIR] [--report-dir DIR] [--draws 1000] [--metric-draws 100]

Reads only development data, through valwr.inmatch.features.load (rounds,
by feature name) and valwr.inmatch.split.load (the match index), which
refuse the holdouts. `--base` is the development directory. Writes
baselines.json and baselines.md to `--report-dir` (default: `--base`) and
prints the markdown. See docs/INMATCH.md.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")

import numpy as np
import pandas as pd

from valwr.inmatch import baselines as bl
from valwr.inmatch import features, split


def _fmt(v, se):
    if v is None or not np.isfinite(v):
        return "n/a"
    return f"{v:.4f} ± {se:.4f}" if np.isfinite(se) else f"{v:.4f}"


def table_md(df: pd.DataFrame, models: list[str], order: list[str] | None,
             pooled: bool) -> str:
    metrics = bl.METRICS
    head = ["group", "matches", "days", "rows"]
    for m in models:
        head += [f"{m} {k}" for k in metrics]
    has_d = "d_log_loss" in df
    if has_d:
        head += [f"{models[-1]}-{models[0]} log_loss"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    groups = order or list(pd.unique(df["group"]))
    for g in groups:
        sub = df[df["group"] == g]
        if sub.empty:
            continue
        first = sub.iloc[0]
        cells = [str(g), f"{first['n_matches']:,}", f"{first['n_days']}",
                 f"{first['n_rows']:,}"]
        for m in models:
            r = sub[sub["model"] == m].iloc[0]
            cells += [_fmt(r[k], r[k + "_se"]) for k in metrics]
        if has_d:
            r = sub[sub["model"] == models[-1]].iloc[0]
            cells.append(_fmt(r["d_log_loss"], r["d_log_loss_se"]))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render(allres: pd.DataFrame, header: str) -> str:
    md = [header]
    for task, models in (("match", ["B0", "B1"]), ("round", ["R0", "R1"])):
        for sp in ("val", "test"):
            for gb, order in (("pooled", None),
                              ("rounds_played", bl.bucket_order(bl.RP_BUCKETS)),
                              ("abs_score_diff", bl.bucket_order(bl.DIFF_BUCKETS))):
                sub = allres[(allres.task == task) & (allres.split == sp)
                             & (allres.group_by == gb)]
                md.append(f"\n#### {task} outcome, {sp}, by {gb}\n")
                md.append(table_md(sub, models, order, pooled=gb == "pooled"))
    return "\n".join(md)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="inmatch_baselines")
    ap.add_argument("--base", type=Path, default=split.DEFAULT_DIR,
                    help="the extraction's development directory")
    ap.add_argument("--report-dir", type=Path, default=None,
                    help="where baselines.json/.md go (default: --base)")
    ap.add_argument("--draws", type=int, default=1000,
                    help="bootstrap draws for mean metrics (log loss, Brier, accuracy)")
    ap.add_argument("--metric-draws", type=int, default=100,
                    help="bootstrap draws for AUC and ECE (slower per draw)")
    ap.add_argument("--render-only", action="store_true",
                    help="rebuild baselines.md from baselines.json without refitting")
    args = ap.parse_args(argv)
    t0 = time.time()
    report = args.report_dir or args.base
    if args.render_only:
        saved = json.loads((report / "baselines.json").read_text())
        text = render(pd.DataFrame(saved["results"]), saved["header"])
        (report / "baselines.md").write_text(text, encoding="utf-8")
        print(text)
        return 0

    bounds = split.boundaries()
    index = split.load("match_index", base=args.base, bounds=bounds,
                       columns=["winner", "map"])
    counts = index.groupby("split").size().to_dict()
    days = (index.assign(day=index["started_at"] // bl.DAY)
            .groupby("split")["day"].nunique().to_dict())
    print(f"epoch {bounds.epoch}: train_end {bounds.train_end}, val_end "
          f"{bounds.val_end}; eligible matches {counts}, calendar days with "
          f"matches {days} ({time.time() - t0:.0f}s)", flush=True)

    def rows_of(sp):
        """One split's score states and round rows; one split in memory at a
        time keeps a full run inside this machine's memory budget."""
        rounds = features.load(bl.ROUND_INPUTS, [sp], labels=bl.LABEL_COLS,
                               base=args.base, bounds=bounds)
        st, rr = bl.score_states(rounds, index), bl.round_rows(rounds)
        print(f"  {sp}: {len(rounds):,} round rows, {len(st):,} states, "
              f"{len(rr):,} played rounds", flush=True)
        del rounds
        gc.collect()
        return st, rr

    # ---- match outcome: B0, B1
    tr, rtr = rows_of("train")
    b1 = bl.ScoreTable().fit(tr["own"].to_numpy(), tr["opp"].to_numpy(),
                             tr["attacking"].to_numpy(), tr["map"].to_numpy(),
                             tr["y"].to_numpy())
    # ---- round outcome: R0, R1
    r0 = bl.AttackerRate().fit(rtr["map"].to_numpy(), rtr["y"].to_numpy())
    r1 = bl.EconLogit().fit(rtr)
    print(f"fitted ({time.time() - t0:.0f}s); attacker base rate "
          f"{r0.global_rate:.4f}; B1 prior coef {np.round(b1.coef, 3).tolist()}",
          flush=True)
    del tr, rtr
    gc.collect()

    out: dict = {"bounds": vars(bounds), "matches_per_split": counts,
                 "days_per_split": days,
                 "attacker_rate_train": r0.global_rate,
                 "attacker_rate_by_map_train": r0.by_map,
                 "b1_prior_coef": b1.coef.tolist(),
                 "r1_coef": r1.model.coef_.ravel().tolist(),
                 "r1_features": ["loadout_diff_k", "remaining_diff_k",
                                 "loadout_diff_k*pistol", "pistol", "econ_missing",
                                 *[f"map={m}" for m in r1.maps]],
                 "draws": args.draws, "metric_draws": args.metric_draws,
                 "results": []}
    header = (f"Epoch {bounds.epoch}. Eligible development matches per split: "
          f"{counts}; calendar days with matches: {days}. SE = larger of the "
          f"calendar-day and 7-day moving-block bootstraps "
          f"(valwr.model.evaluate; {args.draws} draws for log loss / Brier / "
          f"accuracy, {args.metric_draws} for AUC / ECE).\n")
    out["header"] = header

    for sp in ("val", "test"):
        s, r = rows_of(sp)
        p1 = b1.predict_frame(s)
        res = bl.evaluate(
            {"B0": np.full(len(s), 0.5), "B1": p1}, s["y"].to_numpy(),
            s["started_at"].to_numpy(), s["match_id"].to_numpy(),
            {"rounds_played": bl.bucket(s["own"] + s["opp"], bl.RP_BUCKETS),
             "abs_score_diff": bl.bucket((s["own"] - s["opp"]).abs(),
                                         bl.DIFF_BUCKETS)},
            reference="B0", draws=args.draws,
            metric_draws=args.metric_draws)
        res.insert(0, "split", sp)
        res.insert(0, "task", "match")
        out["results"].append(res)
        print(f"match/{sp} evaluated ({time.time() - t0:.0f}s)", flush=True)

        q0, q1 = r0.predict(r["map"].to_numpy()), r1.predict(r)
        res = bl.evaluate(
            {"R0": q0, "R1": q1}, r["y"].to_numpy(), r["started_at"].to_numpy(),
            r["match_id"].to_numpy(),
            {"rounds_played": bl.bucket(r["att_score"] + r["def_score"], bl.RP_BUCKETS),
             "abs_score_diff": bl.bucket((r["att_score"] - r["def_score"]).abs(),
                                         bl.DIFF_BUCKETS)},
            reference="R0", draws=args.draws,
            metric_draws=args.metric_draws)
        res.insert(0, "split", sp)
        res.insert(0, "task", "round")
        out["results"].append(res)
        print(f"round/{sp} evaluated ({time.time() - t0:.0f}s)", flush=True)
        del s, r
        gc.collect()

    allres = pd.concat(out["results"], ignore_index=True)
    text = render(allres, header)
    out["results"] = allres.to_dict(orient="records")
    (report / "baselines.json").write_text(json.dumps(out, indent=1, default=str))
    (report / "baselines.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"\ndone in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
