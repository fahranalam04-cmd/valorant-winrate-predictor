"""Re-derive what the project claims, and report anything that disagrees.

    python tools/audit.py

This project has shipped the same class of defect four times, and every one was
invisible until something unrelated exposed it:

  * a comment saying "the crawler normalises inline" that was false of the
    caller, so every live fetch silently stored nothing
  * a hardcoded "30.5%" in the live output that went wrong at the next retrain
  * an inlined scaler that stopped matching the model it explained
  * documented figures left behind by three retrains

The common thread is a claim nothing re-checks. This checks the ones that can
be checked mechanically.

**What it cannot check**, and this is the important limitation: whether a
comment tells the truth about the code beneath it. Three of the four defects
above were exactly that, and catching them needs reading. This tool narrows the
surface; it does not replace the review.

It is read-only. It never writes, retrains, or fetches.
"""

from __future__ import annotations

import argparse
import ast
import json
import pathlib
import re
import sqlite3
import sys

sys.path.insert(0, ".")

ROOT = pathlib.Path(".")
DOCS = [ROOT / "README.md", ROOT / "docs" / "MODEL-CHOICE.md",
        ROOT / "docs" / "SANDBOX.md", ROOT / "docs" / "MODELING.md"]

# Prose that is *meant* to name an old number -- "an earlier bundle had it at
# 0.5138" is a deliberate historical reference. An audit that flagged those
# would be switched off within a week, so anything on a line matching these is
# left alone.
HISTORICAL = re.compile(
    r"\b(was|were|previously|earlier|used to|before the fix|old|"
    r"an earlier|prior to|at the time)\b", re.I)


class Report:
    def __init__(self) -> None:
        self.problems: list[str] = []
        self.notes: list[str] = []
        # check function name -> problems it raised, for the ledger's FIRING
        # cross-check (check_failure_ledger runs last).
        self.fired: dict[str, int] = {}

    def problem(self, where: str, msg: str) -> None:
        line = f"{where}: {msg}"
        if line not in self.problems:               # overlapping patterns
            self.problems.append(line)

    def note(self, where: str, msg: str) -> None:
        self.notes.append(f"{where}: {msg}")


# --- 1. frozen artefacts -----------------------------------------------

def check_artefacts(rep: Report) -> None:
    """Anything refitted leaves copies behind. This has bitten twice."""
    from valwr import config
    models = config.load(require_key=False).models_path
    model = models / "model.joblib"
    if not model.exists():
        rep.note("models/model.joblib", "absent; skipping artefact checks")
        return
    import joblib
    bundle = joblib.load(model)
    norms_as_of = bundle.get("norms_as_of")

    idx = models / "perf_index.json"
    if idx.exists():
        d = json.loads(idx.read_text(encoding="utf-8"))
        if norms_as_of and d.get("as_of", 0) < norms_as_of:
            rep.problem("models/perf_index.json",
                        f"fitted at {d.get('as_of')}, older than the bundle's "
                        f"norms at {norms_as_of} -- rebuild with "
                        f"tools/build_perf_index.py")
        if d.get("top1_rate") is None:
            rep.note("models/perf_index.json",
                     "top1_rate unmeasured; the live view will omit the figure "
                     "(tools/validate_potential.py --write-index)")

    bench = ROOT / "reports" / "sandbox" / "static_benchmark.json"
    if bench.exists():
        d = json.loads(bench.read_text(encoding="utf-8"))
        if norms_as_of and d.get("norms_as_of", 0) < norms_as_of:
            rep.problem("reports/sandbox/static_benchmark.json",
                        f"frozen against norms {d.get('norms_as_of')}, bundle "
                        f"is {norms_as_of} -- `compare` will report drift that "
                        f"is really staleness; re-freeze with `sandbox benchmark`")

    dash = ROOT / "reports" / "sandbox" / "dashboard_data.json"
    results = ROOT / "reports" / "results.json"
    if dash.exists() and results.exists():
        d = json.loads(dash.read_text(encoding="utf-8"))
        r = json.loads(results.read_text(encoding="utf-8"))
        if r.get("shipped") and d.get("model") != r["shipped"]:
            rep.problem("reports/sandbox/dashboard_data.json",
                        f"built from '{d.get('model')}' but the shipped model "
                        f"is '{r['shipped']}' -- re-export")
        # The win probabilities in this file survive an index refit; the
        # per-player 0-100 scores do not. Raising MIN_MAP_GAMES from 4 to 6
        # moved 1,489 of its 1,620 scores while the model name still matched,
        # so checking the model alone declared a stale file healthy.
        if idx.exists():
            live = json.loads(idx.read_text(encoding="utf-8")).get("as_of")
            got = d.get("index_as_of")
            if got is None:
                rep.problem("reports/sandbox/dashboard_data.json",
                            "records no index_as_of, so nothing can tell "
                            "whether its player scores are current -- "
                            "re-export with tools/export_dashboard.py")
            elif live and got != live:
                rep.problem("reports/sandbox/dashboard_data.json",
                            f"player scores came from the index at {got}, but "
                            f"the index is now {live} -- re-export with "
                            f"tools/export_dashboard.py")

    # The README embeds both charts. They sat two weeks older than the model
    # they claimed to describe, and were drawn from a model that did not ship,
    # with nothing to say so -- a file's age is lost on clone, so provenance
    # is written into the PNG itself and read back here.
    from valwr.model.analyze import STAMP_KEY
    for chart in ("reliability.png", "importance.png"):
        path = ROOT / "reports" / chart
        if not path.exists():
            continue
        raw = png_text(path).get(STAMP_KEY)
        try:
            drawn = json.loads(raw) if raw else None
        except ValueError:
            drawn = None
        if drawn is None:
            rep.problem(f"reports/{chart}",
                        "records no model it was drawn from -- regenerate "
                        "with python -m valwr.model.analyze")
        elif (drawn.get("model"), drawn.get("norms_as_of")) != (
                bundle.get("best"), norms_as_of):
            rep.problem(f"reports/{chart}",
                        f"drawn from {drawn.get('model')!r} at norms "
                        f"{drawn.get('norms_as_of')}, but the bundle ships "
                        f"{bundle.get('best')!r} at {norms_as_of} -- "
                        f"regenerate with python -m valwr.model.analyze")


def png_text(path: pathlib.Path) -> dict[str, str]:
    """A PNG's tEXt and iTXt chunks, without an imaging library.

    The audit runs in CI on the dev extras alone, with no Pillow or matplotlib.
    """
    import struct
    import zlib
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return {}
    out: dict[str, str] = {}
    i = 8
    while i + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[i:i + 8])
        body = data[i + 8:i + 8 + length]
        if kind == b"tEXt":
            key, _, text = body.partition(b"\0")
            out[key.decode("latin-1")] = text.decode("latin-1")
        elif kind == b"iTXt":
            key, _, rest = body.partition(b"\0")
            compressed, rest = rest[0], rest[2:]
            _, _, rest = rest.partition(b"\0")      # language tag
            _, _, text = rest.partition(b"\0")      # translated keyword
            out[key.decode("latin-1")] = (
                zlib.decompress(text) if compressed else text).decode("utf-8")
        elif kind == b"IEND":
            break
        i += 12 + length
    return out


# --- 2. figures quoted in prose ----------------------------------------

def figure_docs() -> list[pathlib.Path]:
    """The prose the figure and claim checks read: README plus every docs/*.md.

    Separate from the module-level DOCS on purpose. DOCS feeds the player-total
    and constant checks, which were tuned against four documents; DATA.md,
    DASHBOARD.md and ROADMAP.md quote their own population figures ("as
    collected" counts, per-page snapshots) that those checks would call stale.
    The checks below are anchored on context words and exempt any number that
    appears anywhere in the reports, so they can read everything.

    Resolved at call time, not import time, so a test can point ROOT elsewhere.
    """
    return [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]


def _read_json(path: pathlib.Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _floats(obj):
    """Every number anywhere inside a parsed JSON value."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield float(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _floats(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _floats(v)


def _spellings(v: float) -> set[str]:
    """The ways a document might write a metric: 0.546 / 0.5465, 54.6 / 55."""
    out = {f"{v:.3f}", f"{v:.4f}"}
    out |= {f"{v * 100:.0f}", f"{v * 100:.1f}", f"{v * 100:.2f}"}
    return out


def _ints(node) -> list[int]:
    """Every match count in a report, however deep: `n` and `matches` keys."""
    if isinstance(node, dict):
        return [v for k, v in node.items() if k in ("n", "matches") and type(v) is int] + [
            x for v in node.values() for x in _ints(v)]
    return [x for v in node for x in _ints(v)] if isinstance(node, list) else []


def report_figures() -> tuple[set[str], set[int], dict]:
    """(every spelling of every metric, every known match count, the shipped row).

    Deliberately every model and every metric, not just the shipped model's. A
    document that quotes the *baseline's* accuracy is correct, and a check that
    cannot tell the two apart would flag it. Anything the reports can account
    for is left alone; only a number nothing in them produced is flagged.
    """
    spellings: set[str] = set()
    sizes: set[int] = set()
    shipped_row: dict = {}
    res = _read_json(ROOT / "reports" / "results.json") or {}
    met = _read_json(ROOT / "reports" / "metrics.json") or {}
    man = _read_json(ROOT / "reports" / "model_manifest.json") or {}
    for blob in (res, met, man):
        for v in _floats(blob):
            if 0 <= v <= 1.5 and v != int(v):
                spellings |= _spellings(v)
    for k in ("n_train", "n_val", "n_test"):
        for blob in (res, met):
            if isinstance(blob.get(k), int):
                sizes.add(blob[k])
    for blob in (res.get("results") or [], met.get("models") or []):
        for row in blob:
            if isinstance(row.get("n"), int):
                sizes.add(row["n"])
            if row.get("name") == (res.get("shipped") or met.get("shipped")):
                shipped_row = shipped_row or row
    model = (man.get("artifacts") or {}).get("model.joblib") or {}
    if isinstance(model.get("test", {}).get("n"), int):
        sizes.add(model["test"]["n"])
    # The locked holdout and the in-match validation slice are other sets of
    # matches than the training run's test slice, each with its own record.
    for v in _ints(man) + _ints(_read_json(ROOT / "reports" / "inmatch_accuracy.json") or {}):
        sizes.add(v)
    return spellings, sizes, shipped_row


def _context(text: str, line_no: int) -> str:
    lines = text.splitlines()
    return "\n".join(lines[max(0, line_no - 2):line_no + 1])


# A written size is read as "the test set" only in wordings that cannot mean a
# subset. "4,132 test matches" and "n = 25,422" are routinely subsets, so those
# two are flagged only when the number is within SIZE_WINDOW of the real size --
# a stale test-set size is a near miss, a subset is not.
SIZE_WINDOW = 0.10
_N = r"\**([\d,]{4,})\**"
EXPLICIT_SIZE = (
    re.compile(_N + r"-match\s+(?:held-out\s+)?test\s+set"),
    re.compile(r"test\s+set\s+of\s+" + _N + r"\s+matches"),
    re.compile(r"[Hh]eld-out\s+test\s+set:\s*" + _N),
    re.compile(r"(?:on|of)\s+" + _N + r"\s+(?:held-out\s+)?matches"),
)
NEAR_SIZE = (
    re.compile(_N + r"[\s-]+held-out\s+matches"),
    re.compile(_N + r"\s+test\s+matches"),
    re.compile(r"\bn\s*=\s*" + _N),
)

# Metric claims, each anchored on the metric's name. A bare 0.6xxx is never
# read: the docs quote validation figures, subsets and replays.
AUC_CLAIM = re.compile(r"\bAUC\b[ \t]*(?:of|=|is|at|:)?[ \t]*\**(0\.\d{3})\b")
LOSS_CLAIM = re.compile(
    r"\blog[ -]loss\b[ \t]*(?:of|=|is|was|at|:)?[ \t]*\**(0\.\d{4})\b", re.I)
ACC_CLAIM = re.compile(
    r"\b(\d{2}(?:\.\d)?)%\s+accuracy|\baccuracy\b[ \t]*(?:of|=|is|at|:)?"
    r"[ \t]*\**(\d{2}(?:\.\d)?)%", re.I)
ECE_CLAIM = re.compile(
    r"\bECE\b[ \t]*(?:of|=|is|at|:)?[ \t]*\**(0\.\d{3,4}|\d\.\d{1,2}(?=%))", re.I)
RANK_CLAIM = re.compile(
    r"\b(?:rank baseline|avg rank \(fitted\)|rank,?)\s+(?:which\s+)?"
    r"(?:scores?|reaches|gets|hits|at|is|of)\s+\**(0\.\d{3,4}|\d{2}\.\d%)", re.I)
METRIC_CLAIMS = (("AUC", AUC_CLAIM), ("log loss", LOSS_CLAIM),
                 ("accuracy", ACC_CLAIM), ("ECE", ECE_CLAIM),
                 ("the rank baseline", RANK_CLAIM))


# A metric figure is only read where the surrounding lines say it is a test
# figure, and not where they say it is something else. Without the first the
# docs' validation and historical quotes are flagged; without the second, the
# equal-rank subset ("rank scores AUC 0.493 there") is.
TEST_CONTEXT = re.compile(r"held-out|test set|test matches|\btest\b|shipped", re.I)
OTHER_SCOPE = re.compile(
    r"equal-rank|subset|\bsuch\b|validation|replay|drift|newer|"
    r"older|bundle", re.I)
# Dated narrative paragraphs record a past retrain's numbers on purpose.
NARRATIVE = re.compile(
    r"held a second time|a third time|a week later|second time", re.I)


def _paragraph(text: str, pos: int) -> str:
    start = text.rfind("\n\n", 0, pos) + 1
    end = text.find("\n\n", pos)
    return text[start:len(text) if end < 0 else end]


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def check_figures(rep: Report) -> None:
    """Claims about the held-out test set, against what the last run produced.

    Deliberately narrow. A first version flagged every `0.6xxx` in the docs and
    produced 27 false positives out of 29 findings: the docs legitimately quote
    *validation* log losses, an equal-rank subset, and live-path replays, none
    of which appear in results.json. A check with that signal-to-noise gets
    switched off, which is worse than not having it.

    So this reads only claims that name what they describe, in README.md and
    every docs/*.md:

      * the size of the test set, in the wordings that cannot mean a subset
        ("N-match test set", "test set of N matches", "on N matches"), and in
        the looser ones ("N held-out matches", "N test matches", "n = N") only
        when N is a near miss of the real size;
      * AUC, log loss, accuracy, ECE and the rank baseline, each only directly
        after its own name.

    A number is never flagged if any model's metric in results.json,
    metrics.json or the manifest spells it that way, and a line is skipped if
    it is HISTORICAL. It prefers missing a claim to crying wolf.
    """
    results = ROOT / "reports" / "results.json"
    if not results.exists():
        rep.note("reports/results.json", "absent; skipping figure checks")
        return
    r = json.loads(results.read_text(encoding="utf-8"))
    n_test, shipped = r.get("n_test"), r.get("shipped")
    by_name = {m["name"]: m for m in r["results"]}
    spellings, sizes, _ = report_figures()
    man = _read_json(ROOT / "reports" / "model_manifest.json") or {}
    db_matches = ((man.get("built") or {}).get("database") or {}).get("matches")

    for doc in figure_docs():
        if not doc.exists():
            continue
        if doc.name == "INMATCH.md":
            continue            # its own slices and batch sizes, not this test set
        text = doc.read_text(encoding="utf-8")
        # Matched across the whole document, not line by line: prose wraps, and
        # the stale claim this was written to catch had "on 6,132" ending one
        # line and "matches:" starting the next.
        for pat in EXPLICIT_SIZE + NEAR_SIZE:
            near = pat in NEAR_SIZE
            for m in pat.finditer(text):
                line_no = _line_of(text, m.start())
                if (HISTORICAL.search(_context(text, line_no))
                        or NARRATIVE.search(_paragraph(text, m.start()))):
                    continue
                got = int(m.group(1).replace(",", ""))
                if not n_test or got in sizes:
                    continue
                if near and abs(got - n_test) / n_test > SIZE_WINDOW:
                    continue
                rep.problem(f"{doc}:{line_no}",
                            f"describes {m.group(1)} matches; the last run used "
                            f"{n_test:,} test / {r.get('n_train', 0):,} train")

        # The database the shipped model was built from, as the manifest
        # recorded it. A figure for the live database is expected to differ.
        if db_matches:
            for m in re.finditer(r"(?:built|trained|retrained|rebuilt)\s+(?:on|from)"
                                 r"\s+(?:a\s+database\s+of\s+)?\**([\d,]{5,})\**"
                                 r"\s+matches", text):
                line_no = _line_of(text, m.start())
                got = int(m.group(1).replace(",", ""))
                if got != db_matches and not HISTORICAL.search(
                        _context(text, line_no)):
                    rep.problem(f"{doc}:{line_no}",
                                f"says built on {m.group(1)} matches; the "
                                f"manifest recorded {db_matches:,}")

        for label, pat in METRIC_CLAIMS:
            for m in pat.finditer(text):
                line_no = _line_of(text, m.start())
                ctx = _context(text, line_no)
                if (HISTORICAL.search(ctx) or OTHER_SCOPE.search(ctx)
                        or not TEST_CONTEXT.search(ctx)
                        or NARRATIVE.search(_paragraph(text, m.start()))):
                    continue
                shown = next(g for g in m.groups() if g)
                token = shown.rstrip("%")
                if token in spellings or f"0{token}" in spellings:
                    continue
                rep.problem(f"{doc}:{line_no}",
                            f"quotes {label} {shown}; no model in the reports "
                            f"has that figure")
    if shipped and shipped in by_name:
        s = by_name[shipped]
        rep.note("reports/results.json",
                 f"shipped '{shipped}': log loss {s['log_loss']:.4f}, "
                 f"auc {s['auc']:.3f}, acc {s['accuracy'] * 100:.1f}% "
                 f"on {n_test:,} test matches")


# --- 2b. the model manifest ---------------------------------------------

# The one figure the dashboard quotes is the per-role score's best-of-five
# rate, and SCORE-SPEC states it in this table row. The spec is a record kept
# in order -- the first build measured 27.7% and failed its criteria -- so the
# last such row is the current claim and the ones before it are history.
QUOTED_RATE = re.compile(r"\|\s*\*\*the per-role score\*\*\s*\|\s*\*\*([\d.]+)%\*\*")


def check_manifest(rep: Report) -> None:
    """The committed description of the models, against everything else.

    Runs without the models too -- CI has none -- because most of it is the
    manifest against the committed reports and docs.
    """
    from valwr.model import manifest
    m = manifest.load()
    if m is None:
        rep.problem("reports/model_manifest.json",
                    "missing -- python -m valwr.model.manifest")
        return
    arts = m.get("artifacts") or {}
    model, role = arts.get("model.joblib") or {}, arts.get("role_index.json") or {}

    results = ROOT / "reports" / "results.json"
    if results.exists() and model:
        r = json.loads(results.read_text(encoding="utf-8"))
        if r.get("shipped") != model.get("model"):
            rep.problem("reports/model_manifest.json",
                        f"describes {model.get('model')!r}, but results.json "
                        f"ships {r.get('shipped')!r}")
        if r.get("n_test") != (model.get("test") or {}).get("n"):
            rep.problem("reports/model_manifest.json",
                        f"model tested on {(model.get('test') or {}).get('n')} "
                        f"matches, results.json on {r.get('n_test')}")

    # The gap that motivated the manifest: a retrain that refitted one index
    # and left the per-role one -- the one the page scores with -- behind.
    norms = model.get("norms_as_of")
    for name in ("role_index.json", "perf_index.json"):
        fitted = (arts.get(name) or {}).get("as_of")
        if norms and fitted and fitted < norms:
            rep.problem(f"models/{name}",
                        f"fitted at {fitted}, before the model's norms at "
                        f"{norms} -- refit it: tools/build_role_index.py or "
                        f"tools/build_perf_index.py")

    spec = ROOT / "docs" / "SCORE-SPEC.md"
    rate = role.get("top1_rate")
    if spec.exists() and rate is not None:
        quoted = QUOTED_RATE.findall(spec.read_text(encoding="utf-8"))
        if not quoted:
            rep.problem("docs/SCORE-SPEC.md",
                        "no longer states the per-role score's top-1 rate in "
                        "the table this checks")
        elif abs(float(quoted[-1]) - rate * 100) > 0.05:
            rep.problem("docs/SCORE-SPEC.md",
                        f"quotes the per-role score at {quoted[-1]}%, but its "
                        f"index measured {rate * 100:.1f}%")

    from valwr import config
    models = config.load(require_key=False).models_path
    if not (models / "model.joblib").exists():
        rep.note("reports/model_manifest.json",
                 "no models on disk; files not compared")
        return
    off = manifest.mismatches(models, m)
    if off:
        rep.problem("models/", f"{', '.join(off)} differ from the manifest -- "
                               f"rebuilt by hand? python -m valwr.model.manifest "
                               f"describes what is there")


# --- 2c. reports the docs cite that hold nothing -------------------------

COUNT_KEYS = ("recorded", "settled", "n")


def empty_report(blob) -> bool:
    """True when a report's own top-level counts exist and are all zero.

    `reports/live_review.json` is committed with recorded 0 and settled 0: it is
    the empty state of a page that fills as the user plays. Citing it as
    evidence reads as a result and is the absence of one.
    """
    if not isinstance(blob, dict):
        return False
    counts = [v for k, v in blob.items()
              if (k in COUNT_KEYS or k.startswith("n_"))
              and isinstance(v, int) and not isinstance(v, bool)]
    return bool(counts) and not any(counts)


def check_empty_reports(rep: Report) -> None:
    """A committed report with n = 0 that README.md or docs/*.md points at."""
    empty = [p.name for p in sorted((ROOT / "reports").glob("*.json"))
             if empty_report(_read_json(p))]
    for doc in figure_docs():
        if not doc.exists():
            continue
        for i, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1):
            for name in empty:
                if name in line:
                    rep.problem(f"{doc}:{i}",
                                f"cites reports/{name}, which holds no "
                                f"observations (every count is 0)")


# --- 2d. claims bigger than their evidence ---------------------------------

SE_GAP = re.compile(r"(\d+(?:\.\d+)?)\s+(?:standard\s+errors?|SEs?)\b", re.I)
SMALL_N = re.compile(
    r"\b(?:n\s*=\s*|on\s+|across\s+)\**(\d{1,3}(?:,\d{3})?|\d+)\**"
    r"\s*(?:matches|players|teams|lobbies|games)?", re.I)
WINNING = re.compile(
    r"\b(?:beats?|outperforms?|improves?|improved|real edge|significant(?:ly)?|"
    r"better by|wins? by)\b", re.I)
LABELLED_NULL = re.compile(
    r"\b(?:null|retract\w*|not significant|noise|tie[sd]?|indistinguishable|"
    r"within one standard error|no (?:gap|edge|effect)|does not|did not|"
    r"fails?|failed|not a)\b", re.I)
MIN_CLAIM_N = 2_000


def check_claim_size(rep: Report) -> None:
    """A win claimed from fewer than 2,000 observations or under 2 standard errors.

    The narrow form, on purpose. The docs are full of small samples that are
    reported honestly, as nulls, and of "n = 25,422" style sizes that are not
    the evidence for a claim. So it flags a paragraph only when all of these
    hold: it contains a winning verb ("beats", "improves", "real edge"), it
    states a gap in standard errors that is below 2 -- or states no gap and a
    sample below 2,000 -- and nowhere in the paragraph does it say the result
    is null, retracted, noise, a tie or not significant. Any gap of 2 SE or more
    in the paragraph clears it. It misses claims phrased without those words.
    """
    for doc in figure_docs():
        if not doc.exists():
            continue
        text = doc.read_text(encoding="utf-8")
        pos = 0
        for para in re.split(r"\n\s*\n", text):
            at = text.find(para, pos)
            pos = at + len(para)
            if (not WINNING.search(para) or LABELLED_NULL.search(para)
                    or HISTORICAL.search(para)):
                continue
            gaps = [float(g) for g in SE_GAP.findall(para)]
            if gaps and max(gaps) >= 2:
                continue
            ns = [int(n.replace(",", "")) for n in SMALL_N.findall(para)]
            small = [n for n in ns if n and n < MIN_CLAIM_N]
            if (gaps and max(gaps) < 2) or (not gaps and small):
                why = (f"a gap of {max(gaps)} standard errors" if gaps
                       else f"a sample of {min(small):,}")
                rep.problem(f"{doc}:{_line_of(text, at)}",
                            f"claims a win on {why}, and does not call it "
                            f"null, noise or a tie")


# --- 3. population claims ----------------------------------------------

def check_population(rep: Report) -> None:
    """Percentages about the dataset drift every time the crawler runs."""
    from valwr import config
    from valwr.store import schema
    try:
        s = config.load(require_key=False)
        if not s.database_path.exists():
            rep.note("database", "absent; skipping population checks")
            return
        # Read-only. `schema.connect` opens read-write and switches the file to
        # WAL, which an audit running beside the live crawler must never do.
        conn = sqlite3.connect(schema.uri(s.database_path), uri=True)
        conn.row_factory = sqlite3.Row
    except Exception as e:                       # noqa: BLE001
        rep.note("database", f"unreadable ({type(e).__name__}); skipped")
        return

    import collections
    total = conn.execute(
        "SELECT COUNT(DISTINCT puuid) FROM match_players").fetchone()[0]
    counts = collections.Counter(
        n for _, n in conn.execute(
            "SELECT puuid, COUNT(*) FROM match_players GROUP BY puuid"))
    matches = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
    conn.close()
    if not total:
        return
    one = counts[1] / total * 100
    five = sum(v for k, v in counts.items() if k >= 5) / total * 100
    rep.note("database", f"{matches:,} matches, {total:,} players, "
                         f"{one:.1f}% seen once, {five:.1f}% seen 5+ times")

    # Any doc quoting a player total well off the live one is stale.
    #
    # Within a tolerance, because this number grows every time the crawler
    # runs: demanding an exact match meant the check fired on ordinary growth
    # (213,925 -> 214,190 overnight) and would have been switched off inside a
    # week. 2% passes a day of crawling and still catches the figure this was
    # written for, 162,002, which was 24% low.
    for doc in DOCS:
        if not doc.exists():
            continue
        for i, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1):
            if HISTORICAL.search(line):
                continue
            for found in re.findall(r"\b(\d{2,3},\d{3})\s+players\b", line):
                got = int(found.replace(",", ""))
                if abs(got - total) / total > 0.02:
                    rep.problem(f"{doc}:{i}",
                                f"says '{found} players'; the database holds "
                                f"{total:,} ({(got - total) / total * 100:+.0f}%)")


# --- 4. constants named in two places ----------------------------------

def check_constants(rep: Report) -> None:
    """A number written down twice drifts the moment one copy is tuned."""
    from valwr.rating import potential as P
    from valwr.live import resolve as R

    watched = {
        "MIN_MAP_GAMES": P.MIN_MAP_GAMES,
        "MIN_DOMINANCE_GAMES": P.MIN_DOMINANCE_GAMES,
        "STALE_AFTER_SECONDS": R.STALE_AFTER_SECONDS,
        "THIN_HISTORY": R.THIN_HISTORY,
    }
    for doc in DOCS:
        if not doc.exists():
            continue
        text = doc.read_text(encoding="utf-8")
        for name, value in watched.items():
            for m in re.finditer(rf"`?{name}`?\s*(?:=|is|of)\s*(\d+)", text):
                if int(m.group(1)) != value:
                    line = text[:m.start()].count("\n") + 1
                    rep.problem(f"{doc}:{line}",
                                f"{name} documented as {m.group(1)}, code says "
                                f"{value}")


# --- 5. dead imports ----------------------------------------------------

def check_imports(rep: Report) -> None:
    for p in sorted(ROOT.glob("valwr/**/*.py")) + sorted(ROOT.glob("tools/*.py")):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError as e:
            rep.problem(str(p), f"does not parse: {e}")
            continue
        imported: dict[str, int] = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    imported[(a.asname or a.name).split(".")[0]] = n.lineno
            elif isinstance(n, ast.ImportFrom):
                for a in n.names:
                    if a.name != "*":
                        imported[a.asname or a.name] = n.lineno
        used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        used |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute):
                v = n
                while isinstance(v, ast.Attribute):
                    v = v.value
                if isinstance(v, ast.Name):
                    used.add(v.id)
        for name, line in sorted(imported.items(), key=lambda kv: kv[1]):
            if name not in used and name != "annotations":
                rep.problem(f"{p}:{line}", f"unused import '{name}'")


# --- 6. names used but never bound --------------------------------------

def check_undefined(rep: Report) -> None:
    """The mirror of the dead-import check, and it earns its place.

    `dash/server.py` called `threading.Thread` and `time.sleep` in `main()`
    with neither module imported. Starting the dashboard the ordinary way died
    with NameError before it bound a port; nothing imported `main`, so no test
    executed the line and the suite stayed green.

    The binding set is deliberately over-approximated -- every name bound
    *anywhere* in the file counts as bound everywhere in it -- so this cannot
    see a name used before assignment, or one bound only in a sibling scope.
    It flags names bound nowhere at all, which is the crash above and few false
    positives.
    """
    import builtins
    safe = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "self",
                                 "cls", "__spec__", "__package__"}

    for p in sorted(ROOT.glob("valwr/**/*.py")) + sorted(ROOT.glob("tools/*.py")):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError:
            continue                    # already reported by check_imports
        bound: set[str] = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
                bound.add(n.id)
            elif isinstance(n, ast.arg):
                bound.add(n.arg)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                                ast.ClassDef)):
                bound.add(n.name)
            elif isinstance(n, ast.Import):
                for a in n.names:
                    bound.add((a.asname or a.name).split(".")[0])
            elif isinstance(n, ast.ImportFrom):
                for a in n.names:
                    bound.add(a.asname or a.name)
            elif isinstance(n, ast.ExceptHandler) and n.name:
                bound.add(n.name)
            elif isinstance(n, (ast.Global, ast.Nonlocal)):
                bound.update(n.names)

        seen: dict[str, int] = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                seen.setdefault(n.id, n.lineno)
        for name, line in sorted(seen.items(), key=lambda kv: kv[1]):
            if name not in bound and name not in safe:
                rep.problem(f"{p}:{line}",
                            f"'{name}' is used but never imported or assigned "
                            f"-- NameError when this line runs")


# --- 7. the failure ledger -----------------------------------------------

def check_data_quality(rep: Report) -> None:
    """Child rows whose own started_at is missing or disagrees with their match.

    The development connection filters match_players by the parent match's
    start, so such a row is not silently hidden -- but anything that gates
    history on the child's own column would mis-time it. Read-only.
    """
    from valwr import config
    from valwr.model import holdout
    from valwr.store import schema
    s = config.load(require_key=False)
    if not s.database_path.exists():
        rep.note("data quality", "database absent; skipped")
        return
    conn = sqlite3.connect(schema.uri(s.database_path), uri=True)
    for problem in holdout.data_quality_problems(conn):
        rep.problem("data quality", problem)


def check_failure_ledger(rep: Report) -> None:
    """Every recorded failure names a guard that exists, and the doc is current.

    The checking lives in tools/failure_ledger.py, shared with
    test/test_failure_ledger.py, so CI and this audit fail on the same holes.
    """
    import importlib.util
    if not (ROOT / "reports" / "failure_ledger.json").exists():
        rep.note("reports/failure_ledger.json", "absent; skipping")
        return
    spec = importlib.util.spec_from_file_location(
        "failure_ledger", pathlib.Path(__file__).resolve().parent / "failure_ledger.py")
    fl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fl)
    for problem in fl.problems(ROOT.resolve()) + fl.firing_problems(
            rep.fired, ROOT.resolve()):
        where, _, msg = problem.partition(": ")
        rep.problem(where, msg)


CHECKS = (
    ("frozen artefacts", check_artefacts),
    ("figures in prose", check_figures),
    ("model manifest", check_manifest),
    ("empty reports cited", check_empty_reports),
    ("claim sizes", check_claim_size),
    ("population claims", check_population),
    ("duplicated constants", check_constants),
    ("dead imports", check_imports),
    ("undefined names", check_undefined),
    ("data quality", check_data_quality),
    ("failure ledger", check_failure_ledger),
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="audit")
    ap.add_argument("--quiet", action="store_true",
                    help="problems only; suppress the informational notes")
    args = ap.parse_args(argv)

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    rep = Report()
    for name, fn in CHECKS:
        before = len(rep.problems)
        try:
            fn(rep)
        except Exception as e:                   # noqa: BLE001
            rep.problem(name, f"the check itself failed: {type(e).__name__}: {e}")
        rep.fired[fn.__name__] = len(rep.problems) - before

    if rep.notes and not args.quiet:
        print("\n  Context")
        print("  " + "-" * 60)
        for n in rep.notes:
            print(f"    {n}")

    print("\n  Disagreements")
    print("  " + "-" * 60)
    if not rep.problems:
        print("    none -- every mechanically checkable claim matches")
    for p in rep.problems:
        print(f"    {p}")

    print(f"\n  {len(rep.problems)} problem(s) across {len(CHECKS)} checks.")
    print("  This cannot tell you whether a comment describes the code "
          "beneath it.\n  That still needs reading, and it is where the worst "
          "bugs in this project\n  have lived.")
    return 1 if rep.problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
