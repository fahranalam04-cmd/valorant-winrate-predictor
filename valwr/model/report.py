"""Regenerate the README results table: python -m valwr.model.report

The numbers in a hand-written results table go stale the moment the crawler
adds another match, and this one had already drifted four times -- each edit a
chance to transcribe a figure wrong, or to leave a claim standing that the
latest run no longer supports.

So the table is generated from reports/results.json instead, between markers
in the README. Run it after every training run. Prose around the markers is
never touched; only the measured figures are.
"""

from __future__ import annotations

import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
README = ROOT / "README.md"
RESULTS = ROOT / "reports" / "results.json"

START = "<!-- results:start -->"
END = "<!-- results:end -->"

# Presentation names, and the order the ladder should be read in. Anything not
# listed still appears, after these.
DISPLAY = {
    # The count comes from results.json: a label fixed at 52 kept describing
    # the old feature set after the 55-feature rank model shipped.
    "logistic regression": "Logistic regression ({n} features)",
    "logistic + margin blend": "Logistic + margin blend",
    "margin regression": "Margin regression",
    "gradient boosting": "Gradient boosting",
    "avg rating (fitted)": "Player rating alone (1 feature)",
    "best player rank": "Best player's rank (1 feature)",
    "avg rank (fitted)": "Average rank — *the baseline to beat*",
    "coin flip": "Coin flip",
}


def _display(name: str, res: dict) -> str:
    return DISPLAY.get(name, name).format(n=res.get("n_features", "?"))


def ci95(accuracy: float, n: int) -> float:
    return 1.96 * math.sqrt(max(accuracy * (1 - accuracy), 1e-9) / n) * 100


def _why_it_ships(name: str, res: dict) -> str:
    """Why the bold row is not the top one, from what the run recorded."""
    out = (f"**Bold is the shipped model.** {_display(name, res)} is not the lowest "
           f"log loss.")
    val = {r["name"]: r["log_loss"] for r in res.get("validation") or []}
    able, se = res.get("shippable") or [], res.get("log_loss_se")
    if name in val and se:
        better = [n for n, v in val.items() if v < val[name]]
        near = max((val[name] - val[n] for n in better), default=0.0) <= se
        if len(able) == 1:
            out += (" It ships because a model must give the same answer when the two "
                    "teams are swapped, and it is the only trained model here that "
                    "passed that test.")
        else:
            out += (" It is the simplest that ties for best "
                    "among those that give the same answer when the teams are swapped.")
        if better:
            out += (f" On the validation slice, where the choice is made, {len(better)} "
                    f"{'other scores' if len(better) == 1 else 'others score'} slightly "
                    f"better, {'all' if near else 'not all'} within one standard error "
                    f"({se:.4f}).")
    return out


def render(res: dict) -> str:
    rows = sorted(res["results"], key=lambda r: r["log_loss"])
    # Mark what actually ships, which is chosen by the one-standard-error rule
    # and is routinely not the top row. Bolding the lowest log loss while the
    # bundle serves something else tells the reader the wrong thing. Older
    # results.json files predate the key, so fall back to the top row.
    shipped_name = res.get("shipped")
    best = next((r for r in rows if r["name"] == shipped_name), rows[0])
    shuf = res.get("shuffled", {})

    out = [
        f"Measured on a held-out, time-ordered test set of "
        f"**{res['n_test']:,} matches** never touched during training or "
        f"tuning. {res['n_train']:,} training matches; "
        f"{res['n_features']} features.",
        "",
        "| Model | Log loss | AUC | Accuracy |",
        "|---|---|---|---|",
    ]
    for r in rows:
        # Calibrated variants are an implementation detail, not a rung.
        if "isotonic" in r["name"] or "platt" in r["name"]:
            continue
        label = _display(r["name"], res)
        mark = "**" if r is best else ""
        acc = f"{r['accuracy'] * 100:.1f}%"
        if r is best:
            acc += f" ± {ci95(r['accuracy'], r['n']):.1f}%"
        out.append(f"| {mark}{label}{mark} | {mark}{r['log_loss']:.4f}{mark} | "
                   f"{r['auc']:.3f} | {mark}{acc}{mark} |")

    # When the shipped model is not the lowest log loss, say so here rather
    # than leaving a reader to wonder why the bold row is not the top one.
    if shipped_name and rows and rows[0]["name"] != shipped_name:
        out += ["", _why_it_ships(shipped_name, res)]

    if shuf:
        out += [
            "",
            f"**Leakage check: {shuf['draws']} independent label shuffles, mean "
            f"AUC {shuf['mean']:.4f} ± {shuf['std']:.4f}, "
            f"{shuf['draws_over_threshold']} of {shuf['draws']} above the 0.55 "
            f"alarm threshold.** One draw is not a test — a single shuffle has "
            f"a standard deviation near {shuf['std']:.3f}, so any one of them "
            f"can land anywhere and mean nothing.",
        ]

    strata = res.get("coverage_strata") or []
    if strata:
        aucs = [c["auc"] for c in strata]
        monotonic = all(a <= b for a, b in zip(aucs, aucs[1:]))
        out += [
            "",
            "Split by how many of the ten players had prior history: "
            + ", ".join(f"**{c['name']}** {c['auc']:.3f}" for c in strata)
            + (". Rising with coverage, as expected."
               if monotonic else
               ". Not monotonic, and it flips between retrains — see "
               "[docs/MODEL-CHOICE.md](docs/MODEL-CHOICE.md)."),
        ]
    return "\n".join(out)


def main(argv=None) -> int:
    if not RESULTS.exists():
        print(f"no results at {RESULTS}; run python -m valwr.model.train first")
        return 1
    res = json.loads(RESULTS.read_text(encoding="utf-8"))
    text = README.read_text(encoding="utf-8")

    if START not in text or END not in text:
        print(f"README is missing the {START} / {END} markers")
        return 1

    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    README.write_text(f"{head}{START}\n{render(res)}\n{END}{tail}",
                      encoding="utf-8", newline="\n")

    best = min(res["results"], key=lambda r: r["log_loss"])
    print(f"README results regenerated from {RESULTS.name}")
    print(f"  best: {best['name']} — log loss {best['log_loss']:.4f}, "
          f"AUC {best['auc']:.3f}, {best['accuracy'] * 100:.1f}% "
          f"(n={res['n_test']:,})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
