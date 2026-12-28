"""Extract round, event and match-index Parquet for the in-match model.

    .venv/Scripts/python.exe tools/inmatch_extract.py            # full / resume
    .venv/Scripts/python.exe tools/inmatch_extract.py --stop-after 200 --out X/development
    .venv/Scripts/python.exe tools/inmatch_extract.py --summary  # counts only

`--out` is the development directory (named `development`); the checkpoint
sits in its parent. Reads the crawler's database strictly read-only and is
safe to interrupt: re-running resumes from the checkpoint. Single process,
bounded memory. `--summary` reports development matches and the raw layer
only: no count of later matches, not even a row count. See
valwr/inmatch/extract.py and docs/INMATCH.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, ".")

from valwr.inmatch import extract
from valwr.inmatch.split import DEFAULT_DIR


def _log(msg: str) -> None:
    print(msg, flush=True)


def summary(out: Path) -> None:
    ck = extract.load_checkpoint(out)
    print(f"checkpoint: last raw id {ck['last_raw_id']:,}, parts {ck['next_part']}")
    for name, n in extract.row_counts(out).items():
        print(f"  development  {name:<12} {n:>12,} rows")
    print(qc_markdown(ck))


# Raw-layer counters safe to print: none counts later matches on its own,
# and no combination of them with a development count gives one. A legacy
# checkpoint's totals ("matches", "match_objects") are left out.
RAW_ROWS = ("responses", "undecodable_responses",
            "non_competitive_objects", "duplicate_copies",
            "duplicate_copies_differing", "unparseable_matches", "quarantined")


QC_ROWS = [
    ("matches", "distinct competitive matches"),
    ("eligible", "eligible (competitive, clean, 5v5, Blue/Red winner)"),
    ("not_5v5", "not exactly 5 v 5"),
    ("no_rounds", "matches without rounds"),
    ("rounds_played", "played rounds"),
    ("rounds_no_economy", "played rounds with no economy for anyone"),
    ("rounds_partial_economy", "played rounds with economy for 1-9 players"),
    ("kill_mismatch_rounds", "rounds where per-player kill stats != kills[] count"),
    ("matches_with_kill_mismatch", "matches with any such round"),
    ("stray_kills", "kills pointing at a round that does not exist"),
    ("revives", "second deaths of a player within a round (revives)"),
    ("surrendered", "surrendered matches (a 'Surrendered' round)"),
    ("surrender_rounds", "phantom surrender rounds"),
    ("early_end_below_13", "matches whose final score never reaches 13"),
    ("overtime", "matches reaching overtime"),
    ("empty_result_rounds", "played rounds with an empty result (defender win)"),
    ("empty_result_inferred_Defuse", "  of which planted and defused -> Defuse"),
    ("empty_result_inferred_UnknownPostPlant", "  of which planted, no defuse -> UnknownPostPlant"),
    ("empty_result_inferred_Elimination", "  of which every attacker killed -> Elimination"),
    ("empty_result_inferred_TimeExpired", "  of which none of those -> TimeExpired"),
    ("score_not_reconciled_played", "played-round score != teams[].rounds.won"),
    ("score_not_reconciled_listed", "all-listed-round score != teams[].rounds.won"),
]

SIDE_ROWS = [
    ("side_evidence", "side clues voted on (plants, defuses, detonations, empty results)"),
    ("plant_violations", "plants by the rule's defenders"),
    ("defuse_violations", "defuses by the rule's attackers"),
    ("detonate_violations", "detonations won by the rule's defenders"),
    ("empty_result_violations", "empty-result rounds won by the rule's attackers"),
    ("matches_with_side_violation", "matches with any violation above"),
    ("role_checks", "API winning_team_role labels checked (non-surrender rounds)"),
    ("role_violations", "role labels disagreeing with the rule"),
    ("side_first_attacker_Red", "matches where Red attacked first"),
    ("side_first_attacker_Blue", "matches where Blue attacked first"),
    ("side_default", "matches with no side evidence (defaulted to Red)"),
]


def qc_markdown(ck: dict) -> str:
    """Quality and side-evidence tables for development matches only: nothing
    at or after DEVELOPMENT_END is tabulated."""
    c = ck["counters"].get("development", {})
    a = {k: v for k, v in ck["counters"].get("_all", {}).items() if k in RAW_ROWS}
    out = ["\nData quality, development matches\n", "| count | value |", "|---|---|"]
    out += [f"| {label} | {c.get(k, 0):,} |" for k, label in QC_ROWS]
    out += ["", "Side evidence, development matches\n", "| check | value |", "|---|---|"]
    out += [f"| {label} | {c.get(k, 0):,} |" for k, label in SIDE_ROWS]
    out += ["", "Raw layer, every response read (no outcomes, no per-period "
            "counts)\n", "| count | value |", "|---|---|"]
    out += [f"| {k} | {v:,} |" for k, v in sorted(a.items())]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="inmatch_extract")
    ap.add_argument("--db", default=extract.DB_URI,
                    help="SQLite URI; must be read-only (mode=ro)")
    ap.add_argument("--out", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--max-id", type=int, default=None)
    ap.add_argument("--stop-after", type=int, default=None,
                    help="process at most this many raw ids (smoke runs)")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args(argv)
    if args.summary:
        summary(args.out)
        return 0
    if "mode=ro" not in args.db:
        ap.error("the database must be opened read-only: put mode=ro in --db")
    extract.run(args.db, args.out, max_id=args.max_id,
                stop_after=args.stop_after, log=_log)
    summary(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
