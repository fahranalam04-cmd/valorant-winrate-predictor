"""The acceptance gate for in-match models.

    .venv/Scripts/python.exe tools/inmatch_gate.py --kind match --candidate tools/candidates/x.py
    .venv/Scripts/python.exe tools/inmatch_gate.py --kind round --candidate tools/candidates/x.py
    .venv/Scripts/python.exe tools/inmatch_gate.py --kind match --baseline-only [--null-study]

A candidate file is Python that defines CANDIDATE, a valwr.inmatch.gate.Candidate:
the prediction file, the trained model's predict callable, a fit(inputs,
labels) callable, the training match ids and its declarations. It must live
under tools/candidates/ or the candidates/ folder beside gate.py
(gate.CANDIDATE_DIRS). The contract is in docs/INMATCH.md, "How in-match
models are judged".

The gate loads development data itself, through valwr.inmatch.split.load. It
fits its own baselines on train and recomputes every metric from the
candidate's predictions and its own labels. Then it re-runs the candidate's
code, and refits its learner, on inputs it cuts and disguises itself. Each
requirement prints PASS, FAIL or FLAG, and any FAIL exits non-zero.
--baseline-only judges nothing: it prints the gate's own baseline numbers
(and, with --null-study, the shuffled-label refits of honest reference
learners behind rule 5's thresholds), ledgered as kind "smoke".

The ledger, reports/inmatch_gate_ledger.jsonl in this repository, gets a
"started" line before the candidate file is even imported, and a verdict
line referencing it before anything is printed. A run killed outright
(os._exit, a kill, a power cut) leaves only the started line; it counts as a
FAIL attempt and the next run says so. There is no option to write the
ledger elsewhere, and the gate refuses to run from another repository.

Memory: the gate loads every development round and event the candidate
declares it needs (all columns if it declares none). Run it through the
bench lock on a shared machine.
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import traceback
from pathlib import Path

# The repository this file belongs to, never the working directory: a
# `valwr` package in some other folder must not be what gets imported.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from valwr.inmatch import gate  # noqa: E402

HELP = ("-h", "--help")


def _peek(argv: list[str], flag: str) -> str | None:
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return None


class _UsageError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message):            # raise, so the ledger is written first
        raise _UsageError(message)


def _parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="inmatch_gate", description=__doc__.split("\n\n")[0],
                 add_help=False)
    ap.add_argument("--kind", required=True, choices=gate.KINDS,
                    help="match: P(team wins the match) at each round start; "
                         "round: P(attackers win the round) at in-round states")
    ap.add_argument("--candidate",
                    help="Python file defining CANDIDATE (a gate.Candidate), under "
                         "one of: " + ", ".join(str(d) for d in gate.CANDIDATE_DIRS))
    ap.add_argument("--baseline-only", action="store_true",
                    help="judge nothing: print the gate's baseline numbers on "
                         "development validation (ledgered as kind 'smoke')")
    ap.add_argument("--null-study", action="store_true",
                    help="with --baseline-only: refit honest reference learners on "
                         "shuffled outcomes (the measurement behind rule 5)")
    # No --ledger, deliberately. No --boot or --draws either: the pass rules
    # and the precision behind them are constants in valwr/inmatch/gate.py.
    return ap


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    parser = _parser()
    if argv and all(a in HELP for a in argv):
        parser.print_help()                     # asks for nothing: not an attempt
        return 0
    smoke = "--baseline-only" in argv
    kind = gate.SMOKE if smoke else _peek(argv, "--kind")
    cpath = _peek(argv, "--candidate")
    # Written before anything else happens, the candidate import included.
    token = gate.start_run(argv, kind, cpath if cpath and Path(cpath).is_file() else None)
    name, digest = cpath, None
    try:
        gate.check_working_directory()
        if any(a in HELP for a in argv):
            raise _UsageError("--help cannot be combined with other arguments")
        try:
            args = parser.parse_args(argv)
        except _UsageError as e:
            raise _UsageError(f"usage error: {e}") from None
        if args.baseline_only:
            if args.candidate:
                raise _UsageError("usage error: --baseline-only judges no candidate")
            data = gate.load_development(token, args.kind, {"rounds": [], "events": []})
            report = gate.baseline_report(
                data, args.kind, null_pairs=gate.NULL_STUDY_PAIRS if args.null_study else 0,
                seed=secrets.randbits(32))
            entry = gate.ledger_entry(gate.SMOKE, f"baseline-only {args.kind}", None, "SMOKE")
            entry["smoke"] = report
            info = gate.finish_run(token, entry)
            print(json.dumps(report, indent=2, default=gate._jsonable))
            print("\n  " + "\n  ".join(gate.attempt_lines(gate.SMOKE, info)))
            return 0
        if args.null_study:
            raise _UsageError("usage error: --null-study needs --baseline-only")
        if not args.candidate:
            raise _UsageError("usage error: --candidate is required")
        cand, source = gate.load_candidate(args.candidate)
        name, digest = cand.name, gate.candidate_digest(cand, source)
        if cand.kind != args.kind:
            raise gate.CandidateError(f"candidate is a {cand.kind!r} model, "
                                      f"--kind says {args.kind!r}")
        check_seed = secrets.randbits(32)       # recorded in the ledger
        data = gate.load_development(token, cand.kind, cand.columns)
        result = gate.judge(cand, data, check_seed=check_seed)
    except BaseException as e:                  # noqa: BLE001 -- ledger first
        # Everything, SystemExit included: a candidate that calls sys.exit(0)
        # at import, in predict or in fit must not end the run unrecorded
        # with a zero exit status.
        err = "".join(traceback.format_exception_only(type(e), e)).strip()
        entry = gate.ledger_entry(kind, name, digest, "ERROR", error=err)
        info = gate.finish_run(token, entry)
        head, *rest = gate.attempt_lines(kind, info)
        print(f"\n  ERROR: {err}\n  FAIL   {head}" + "".join("\n" + x for x in rest))
        if isinstance(e, KeyboardInterrupt):
            raise
        if isinstance(e, _UsageError):
            parser.print_usage(sys.stderr)
        return 2
    info = gate.finish_run(token, gate.ledger_entry(kind, name, digest, result.verdict,
                                                    result=result))
    print(gate.render(result, info))
    return 0 if result.verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
