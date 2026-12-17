"""Every failure this project has recorded, and what now stops it recurring.

    python tools/failure_ledger.py           # regenerate docs/FAILURES.md
    python tools/failure_ledger.py --check   # problems only; exit 1 if any

The source of truth is reports/failure_ledger.json: one entry per failure,
with what went wrong, the evidence (a commit or file), the check that guards
it, and a status. docs/FAILURES.md is generated from it and never edited by
hand, so the two cannot disagree -- tools/audit.py and
test/test_failure_ledger.py both fail when they do.

A guard is written `path::name`: a pytest test (`test/x.py::test_y`) or a
named tool check (`tools/audit.py::check_z`). It must exist -- a `def name(`
in that file -- or the ledger is lying about being guarded. Its `enforcement`
says where it runs: "pytest" (collected by every suite run, CI included),
LOCAL_ONLY (a pytest guard that skips without local files such as models/,
so a fresh clone and CI do not judge it), or "manual audit" (only when
tools/audit.py or a rebuild runs it, because it needs the real database or
the generated docs). The kind must agree with the guard's path.

A pytest guard is judged by test_failure_ledger.py's status check at the end
of a run, and only on a full run (every ledger guard collected): there a
"pytest" guard that skipped fails the run, a LOCAL_ONLY one that skipped is
reported as not judged, and a subset run skips the check with its reason.

Statuses, so the ledger cannot read tidier than the code is:

  guarded          the guard catches the recorded failure and currently passes
  partial          the guard catches only part of it; `uncovered` says what not
  FIRING           the guard exists and is failing right now; `firing` says
                   why. Cross-checked both ways: tools/audit.py fails when an
                   audit guard's FIRING/guarded status disagrees with whether
                   that check raised in the same audit run; the suite's status
                   check fails when a pytest guard marked FIRING passed, or
                   one marked guarded or partial did not
  unguarded        a known hole; fails the checks on purpose
  retracted-claim  a claim withdrawn rather than a bug fixed

`mutation_verified` records whether the fix was removed and the guard seen to
go red (tools/mutate_ledger.py), with `mutation` saying what was removed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = Path("reports") / "failure_ledger.json"
DOC = Path("docs") / "FAILURES.md"
STATUSES = ("guarded", "partial", "FIRING", "unguarded", "retracted-claim")
LOCAL_ONLY = "pytest, local only (needs models/)"
ENFORCEMENT = ("pytest", LOCAL_ONLY, "manual audit")
# Shown first in the doc: the entries a reader most needs to see.
ATTENTION = ("FIRING", "unguarded", "partial")


def load(root: Path = ROOT) -> dict:
    return json.loads((root / LEDGER).read_text(encoding="utf-8"))


def guard_exists(guard: str | None, root: Path = ROOT) -> bool:
    if not guard or "::" not in guard:
        return False
    path, name = guard.split("::", 1)
    file = root / path
    if not file.is_file():
        return False
    if path.startswith("test/") and not name.startswith("test_"):
        return False
    return re.search(rf"^\s*def {re.escape(name)}\(", file.read_text(
        encoding="utf-8"), re.M) is not None


def enforcement_of(guard: str | None) -> str | None:
    if not guard or "::" not in guard:
        return None
    return "pytest" if guard.startswith("test/") else "manual audit"


def render(ledger: dict) -> str:
    rows = ledger["failures"]
    count = {s: sum(f.get("status") == s for f in rows) for s in STATUSES}
    verified = sum(bool(f.get("mutation_verified")) for f in rows)
    out = [
        "# Failures",
        "",
        "<!-- Generated from reports/failure_ledger.json by "
        "tools/failure_ledger.py. Do not edit by hand. -->",
        "",
        ledger.get("description", "").strip(),
        "",
        f"{len(rows)} recorded: " + ", ".join(
            f"{count[s]} {s}" for s in STATUSES if count[s]) + ". "
        f"{verified} mutation-verified (the fix removed, the guard seen to "
        f"fail, the fix restored). `pytest` guards are collected by every suite "
        f"run and judged at its end on a full run, where a skipped one fails; "
        f"`{LOCAL_ONLY}` guards skip without local files, so CI does not judge "
        f"them; `manual audit` guards run only when someone runs "
        f"`tools/audit.py` (or a rebuild does).",
        "",
    ]

    def cell(s) -> str:
        return str(s or "").replace("|", "\\|").replace("\n", " ")

    def table(entries, extra: str | None = None) -> list[str]:
        head = "| ID | What went wrong | Guard | Runs in | Mutation-verified |"
        sep = "|---|---|---|---|---|"
        if extra:
            head, sep = head[:-1] + f" {extra} |", sep + "---|"
        lines = [head, sep]
        for f in entries:
            guard = f"`{cell(f['guard'])}`" if f.get("guard") else "**none**"
            mv = "yes" if f.get("mutation_verified") else "no"
            line = (f"| {cell(f['id'])} | {cell(f['what'])} | {guard} | "
                    f"{cell(f.get('enforcement'))} | {mv} |")
            if extra:
                line += f" {cell(f.get('uncovered') or f.get('firing'))} |"
            lines.append(line)
        return lines

    attention = [f for f in rows if f.get("status") in ATTENTION]
    if attention:
        out += ["## Needs attention", "",
                "FIRING: the guard is failing now. partial: the guard misses "
                "part of the failure. unguarded: no guard.", ""]
        for s in ATTENTION:
            group = [f for f in attention if f["status"] == s]
            if group:
                out += [f"### {s}", ""] + table(group, "What is not covered / "
                                                "what is firing") + [""]
    out += ["## All entries", "",
            "| ID | Status | What went wrong | Evidence | Guard | Runs in | "
            "Mutation-verified | Mutation |",
            "|---|---|---|---|---|---|---|---|"]
    for f in rows:
        guard = f"`{cell(f['guard'])}`" if f.get("guard") else "**none**"
        mv = "yes" if f.get("mutation_verified") else "no"
        out.append(f"| {cell(f['id'])} | {cell(f['status'])} | {cell(f['what'])} | "
                   f"{cell(f.get('evidence'))} | {guard} | "
                   f"{cell(f.get('enforcement'))} | {mv} | {cell(f.get('mutation'))} |")
    return "\n".join(out) + "\n"


def problems(root: Path = ROOT) -> list[str]:
    try:
        ledger = load(root)
    except (OSError, ValueError) as e:
        return [f"{LEDGER}: unreadable ({type(e).__name__}: {e})"]
    out, seen = [], set()
    for f in ledger.get("failures", []):
        fid, status = f.get("id"), f.get("status")
        if fid in seen:
            out.append(f"{LEDGER}: duplicate id {fid}")
        seen.add(fid)
        if status not in STATUSES:
            out.append(f"{LEDGER}: {fid} has unknown status {status!r}")
        if not f.get("guard"):
            out.append(f"{LEDGER}: {fid} has no guarding check -- {f.get('what', '')[:70]}")
            continue
        if not guard_exists(f["guard"], root):
            out.append(f"{LEDGER}: {fid} names {f['guard']}, which does not exist")
        kind = ("pytest" if f.get("enforcement") == LOCAL_ONLY
                else f.get("enforcement"))
        if kind != enforcement_of(f["guard"]):
            out.append(f"{LEDGER}: {fid} enforcement {f.get('enforcement')!r} does "
                       f"not match its guard ({enforcement_of(f['guard'])})")
        if status == "partial" and not f.get("uncovered"):
            out.append(f"{LEDGER}: {fid} is partial but does not say what is uncovered")
        if status == "FIRING":
            if not f.get("firing"):
                out.append(f"{LEDGER}: {fid} is FIRING but does not say what fires")
        if f.get("mutation_verified") and not f.get("mutation"):
            out.append(f"{LEDGER}: {fid} claims a mutation check without saying "
                       f"what was mutated")
    doc = root / DOC
    if not doc.exists():
        out.append(f"{DOC}: missing -- python tools/failure_ledger.py")
    elif doc.read_text(encoding="utf-8") != render(ledger):
        out.append(f"{DOC}: out of step with {LEDGER} -- python tools/failure_ledger.py")
    return out


def firing_problems(fired: dict[str, int], root: Path = ROOT) -> list[str]:
    """Audit-only: an entry's status must match whether its check is failing.

    `fired` maps an audit check's function name to the problems it raised in
    this audit run.
    """
    out = []
    for f in load(root).get("failures", []):
        guard = f.get("guard") or ""
        if not guard.startswith("tools/audit.py::"):
            continue
        name = guard.split("::", 1)[1]
        if name not in fired:
            continue
        n = fired[name]
        if f.get("status") == "FIRING" and n == 0:
            out.append(f"{LEDGER}: {f['id']} is marked FIRING but {name} raised "
                       f"nothing -- mark it guarded")
        elif f.get("status") == "guarded" and n:
            out.append(f"{LEDGER}: {f['id']} is marked guarded but {name} raised "
                       f"{n} problem(s) -- it is FIRING")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="failure_ledger")
    ap.add_argument("--check", action="store_true",
                    help="report problems without regenerating the doc")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    if not args.check:
        (ROOT / DOC).write_text(render(load()), encoding="utf-8", newline="\n")
        print(f"wrote {DOC}")
    found = problems()
    for p in found:
        print(f"  {p}")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
