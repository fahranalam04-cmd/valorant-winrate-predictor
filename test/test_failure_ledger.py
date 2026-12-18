"""The failure ledger is honest: every entry names a guard that exists.

reports/failure_ledger.json records each failure this project has had and the
check that now stops it. These tests fail when an entry has no guard, names a
test that is not there, or docs/FAILURES.md has drifted from the JSON -- so a
known hole shows on every CI run instead of in a document nobody rereads.

The second half holds guards for failures that were recorded with none.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "failure_ledger", ROOT / "tools" / "failure_ledger.py")
fl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fl)


# --- the ledger itself -------------------------------------------------

def test_every_recorded_failure_names_a_guard_that_exists():
    holes = [p for p in fl.problems(ROOT) if "FAILURES.md" not in p]
    assert not holes, "\n".join(holes)


def test_failures_md_is_generated_from_the_ledger():
    assert (ROOT / fl.DOC).read_text(encoding="utf-8") == fl.render(fl.load(ROOT)), (
        "docs/FAILURES.md is out of step -- python tools/failure_ledger.py")


def _tiny(tmp_path, guard, **fields):
    (tmp_path / "reports").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "test").mkdir()
    (tmp_path / "test" / "test_x.py").write_text("def test_real():\n    pass\n",
                                                 encoding="utf-8")
    ledger = {"description": "d", "failures": [
        {"id": "F1", "what": "w", "evidence": "e", "guard": guard,
         "status": "guarded", "enforcement": fl.enforcement_of(guard), **fields}]}
    (tmp_path / fl.LEDGER).write_text(json.dumps(ledger), encoding="utf-8")
    (tmp_path / fl.DOC).write_text(fl.render(ledger), encoding="utf-8")
    return tmp_path


def test_the_checker_accepts_a_guard_that_exists(tmp_path):
    assert fl.problems(_tiny(tmp_path, "test/test_x.py::test_real")) == []


@pytest.mark.parametrize("guard", [None, "test/test_x.py::test_gone",
                                   "test/test_missing.py::test_real",
                                   "test/test_x.py::helper"])
def test_the_checker_catches_a_missing_or_invented_guard(tmp_path, guard):
    assert fl.problems(_tiny(tmp_path, guard))


@pytest.mark.parametrize("fields", [
    {"status": "partial"},                       # without saying what is uncovered
    {"status": "FIRING"},                        # without saying what fires
    {"status": "fixed"},                         # not a status
    {"enforcement": "manual audit"},             # a pytest guard
    {"mutation_verified": True},                 # without the mutation
])
def test_the_checker_catches_a_status_that_overstates(tmp_path, fields):
    assert fl.problems(_tiny(tmp_path, "test/test_x.py::test_real", **fields))


def test_the_audit_holds_firing_entries_to_their_checks(tmp_path):
    root = _tiny(tmp_path, "tools/audit.py::check_figures")
    (root / "tools").mkdir()
    (root / "tools" / "audit.py").write_text("def check_figures(rep):\n    pass\n",
                                             encoding="utf-8")
    assert fl.firing_problems({"check_figures": 3}, root), "guarded but firing"
    assert fl.firing_problems({"check_figures": 0}, root) == []
    ledger = fl.load(root)
    ledger["failures"][0].update(status="FIRING", firing="stale lines")
    (root / fl.LEDGER).write_text(json.dumps(ledger), encoding="utf-8")
    assert fl.firing_problems({"check_figures": 0}, root), "FIRING but quiet"
    assert fl.firing_problems({"check_figures": 2}, root) == []


def test_failures_md_puts_what_needs_attention_first():
    doc = (ROOT / fl.DOC).read_text(encoding="utf-8")
    attention, everything = doc.index("## Needs attention"), doc.index("## All entries")
    assert attention < everything
    for f in fl.load(ROOT)["failures"]:
        if f["status"] in fl.ATTENTION:
            assert f"| {f['id']} |" in doc[attention:everything]


def test_the_checker_catches_a_hand_edited_failures_md(tmp_path):
    root = _tiny(tmp_path, "test/test_x.py::test_real")
    (root / fl.DOC).write_text("# edited\n", encoding="utf-8")
    assert any("FAILURES.md" in p for p in fl.problems(root))


# --- guards for failures recorded without one --------------------------

def test_calibration_is_chosen_on_validation_not_assumed():
    """F16: isotonic fitted blindly made log loss worse. On a weak signal it
    always looks best on the rows it was fitted on, so the method must be
    chosen out of fold, with "no calibration" a candidate. A calibrate()
    hard-wired to isotonic -- or one that compares in-sample -- fails here."""
    from sklearn.metrics import log_loss
    from valwr.model import train
    rng = np.random.default_rng(0)
    p = rng.uniform(0.44, 0.56, 600)
    y = (rng.random(600) < p).astype(int)

    in_sample = {m: log_loss(y, train._calibrator(m)(p, y)(p), labels=[0, 1])
                 for m in train.CALIBRATION_METHODS}
    assert min(in_sample, key=in_sample.get) == "isotonic", "precondition: the trap is set"

    _, (method, _) = train.calibrate(p, y, p)
    oof = {m: log_loss(y, train.cross_fit(p, y, train._calibrator(m)), labels=[0, 1])
           for m in train.CALIBRATION_METHODS}
    assert method != "isotonic"
    assert method == min(train.CALIBRATION_METHODS, key=lambda m: oof[m])


def test_the_suite_never_sees_the_developers_settings():
    """F33: tests passed only because the real models and .env existed."""
    from valwr import config
    s = config.load(require_key=False)
    assert not s.database_path.exists(), "tests must not see a real database"
    assert ROOT not in s.models_path.parents and s.models_path != ROOT / "models"
    assert s.henrik_api_key == ""


def test_no_test_imports_helpers_through_the_test_package():
    """F56: on CI `test` resolves to the standard-library package, so
    `from test.test_leakage import ...` passed locally and failed there."""
    offenders = []
    for path in sorted((ROOT / "test").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "test":
                offenders.append(f"{path.name}:{node.lineno}")
            elif isinstance(node, ast.Import) and any(
                    a.name.split(".")[0] == "test" for a in node.names):
                offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, ", ".join(offenders)


@pytest.mark.parametrize("own_team,value,expected", [
    ("Blue", 0.2, "you "), ("Red", 0.2, "them"), ("Red", -0.2, "you ")])
def test_a_factor_reads_toward_the_right_side_on_red(capsys, own_team, value, expected):
    """F43: top_factors sign toward Blue, and both views read them as "toward
    you", so every match on Red showed the direction backwards."""
    from valwr.live import render
    render._prediction({
        "prediction": {"own_probability": 0.5,
                       "factors": [{"name": "d_acs_max", "value": value}]},
        "own_team": own_team, "coverage": 10, "fetched": 0,
        "confidence": "high", "model": "logistic regression"})
    line = [ln for ln in capsys.readouterr().out.splitlines() if "acs_max" in ln][0]
    assert line.strip().startswith(expected.strip())


def test_the_dashboard_page_is_never_cached(monkeypatch):
    """F44: a cached page outlived its server, so a stopped dashboard read as
    "disconnected - retrying" forever."""
    from fastapi.testclient import TestClient
    from valwr.dash import server as S

    def closed(**_):
        raise S.st.NotReady("VALORANT is not running")

    monkeypatch.setattr(S.st, "open_context", closed)
    with TestClient(S.build_app(no_fetch=True), base_url="http://127.0.0.1:8787") as c:
        assert "no-store" in c.get("/").headers.get("cache-control", "")


def test_no_live_output_hardcodes_a_measured_percentage():
    """F04: a hardcoded "30.5%" in the live output went stale at the next
    retrain. Measured rates are read from the artefacts they were measured
    into; comments and docstrings may quote them, output strings may not."""
    import re
    pct = re.compile(r"\d+\.\d+\s*%")
    offenders = []
    for base in ("valwr/live", "valwr/dash"):
        for path in sorted((ROOT / base).glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            docstrings = {id(n.value) for n in ast.walk(tree)
                          if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}
            for node in ast.walk(tree):
                if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                        and id(node) not in docstrings and pct.search(node.value)):
                    offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not offenders, ", ".join(offenders)


def test_the_role_score_comparison_ranks_by_the_percentile_the_page_uses():
    """F24: the per-role vs old-score comparison ranked teams by the raw
    composite, which the page never shows; each role has its own mapping, so
    raw composites are not comparable across a mixed team. The measured score
    must be the percentile."""
    tree = ast.parse((ROOT / "tools" / "compare_role_score.py").read_text(encoding="utf-8"))
    scored = [v for n in ast.walk(tree) if isinstance(n, ast.Dict)
              for k, v in zip(n.keys, n.values)
              if isinstance(k, ast.Constant) and k.value == "new"]
    assert scored, "compare_role_score.py no longer records a 'new' score"
    assert all(isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute)
               and v.func.attr == "percentile" for v in scored), (
        "the new score must be ranked by its percentile, not its raw composite")


# --- the mutation runner never touches the working tree -----------------

def _mutator():
    spec = importlib.util.spec_from_file_location(
        "mutate_ledger", ROOT / "tools" / "mutate_ledger.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("tree", [ROOT, ROOT / "valwr", ROOT / "test" / "nowhere"])
def test_the_mutation_runner_refuses_the_working_tree(tree, capsys):
    mutate = _mutator()
    before = (ROOT / "valwr" / "model" / "train.py").read_bytes()
    assert mutate.main(["B1", "--tree", str(tree)]) == 2
    assert "refused" in capsys.readouterr().out
    assert (ROOT / "valwr" / "model" / "train.py").read_bytes() == before


def test_the_mutation_runner_works_in_a_copy_outside_the_tree():
    import shutil
    mutate = _mutator()
    copy = mutate.make_copy()
    try:
        assert ROOT not in copy.parents and copy != ROOT
        assert (copy / "tools" / "mutate_ledger.py").is_file()
        assert not (copy / ".env").exists(), "ignored files are not copied"
        assert copy in mutate.imports_from(copy).parents
    finally:
        shutil.rmtree(copy, ignore_errors=True)


def test_every_status_agrees_with_this_runs_outcomes():
    """Run last (test/conftest.py moves it). For every pytest-enforced entry:
    guarded and partial must have passed, FIRING must have failed.

    On a full run (conftest.FULL_RUN: nothing deselected, every test file
    collected) every ledger guard must be a collected node id and must have
    run: never collected, no outcome, or skipped -- in any of its
    parametrized cases -- fails the check, unless its enforcement says it
    needs local files (fl.LOCAL_ONLY), in which case the skip is reported. A
    subset run judges the guards it ran, then skips with the reason.
    """
    import warnings

    import conftest
    entries = [f for f in fl.load(ROOT)["failures"]
               if f.get("enforcement") in ("pytest", fl.LOCAL_ONLY)]
    wrong, judged, skipped = [], 0, []
    for f in entries:
        got = conftest.OUTCOMES.get(f["guard"])
        if got is None:
            continue
        if got == "skipped":
            skipped.append(f)
            continue
        judged += 1
        if f["status"] in ("guarded", "partial") and got != "passed":
            wrong.append(f"{f['id']} is {f['status']} but {f['guard']} {got}")
        if f["status"] == "FIRING" and got == "passed":
            wrong.append(f"{f['id']} is FIRING but {f['guard']} passed")
    if conftest.FULL_RUN:
        wrong += [f"{f['id']} names {f['guard']}, which this full run never collected"
                  for f in entries if f["guard"] not in conftest.COLLECTED]
        wrong += [f"{f['id']} is {f['status']} but {f['guard']} skipped (a case or all)"
                  for f in skipped if f.get("enforcement") == "pytest"]
        wrong += [f"{f['id']} is {f['status']} but {f['guard']} recorded no outcome"
                  for f in entries if f["guard"] in conftest.COLLECTED
                  and conftest.OUTCOMES.get(f["guard"]) is None]
    assert not wrong, "\n".join(wrong)
    local = [f["id"] for f in skipped if f.get("enforcement") == fl.LOCAL_ONLY]
    if local:
        warnings.warn(f"not judged this run (guards skipped, {fl.LOCAL_ONLY}): "
                      + ", ".join(local), stacklevel=1)
    if not conftest.FULL_RUN:
        pytest.skip(f"subset run (judged {judged} of {len(entries)} ledger guards); "
                    f"a full run judges them all")
    assert judged, "a full run judged no ledger guard; the conftest hook is broken"


def test_a_skipped_case_is_not_masked_by_a_passing_one(monkeypatch):
    """conftest folds parametrized cases into one outcome per test: a skip in
    any case survives a pass in another, in either order; a failure wins."""
    import types

    import conftest

    def report(name, outcome, when="call"):
        return types.SimpleNamespace(nodeid=f"test/test_x.py::{name}", when=when,
                                     outcome=outcome, failed=outcome == "failed",
                                     skipped=outcome == "skipped",
                                     passed=outcome == "passed")

    with monkeypatch.context() as mp:
        got = {}
        mp.setattr(conftest, "OUTCOMES", got)
        for name, seq in {"a": ["passed", "skipped"], "b": ["skipped", "passed"],
                          "c": ["skipped", "failed", "passed"], "d": ["passed"]}.items():
            for i, outcome in enumerate(seq):
                r = report(f"{name}[{i}]", outcome,
                           when="setup" if outcome == "skipped" else "call")
                conftest.pytest_runtest_logreport(r)
        conftest.pytest_runtest_logreport(report("d[0]", "passed", when="teardown"))
    assert got == {"test/test_x.py::a": "skipped", "test/test_x.py::b": "skipped",
                   "test/test_x.py::c": "failed", "test/test_x.py::d": "passed"}


def test_the_status_check_catches_a_ledger_that_lies(monkeypatch):
    """Every fake is scoped to a monkeypatch.context() and undone before this
    test's own outcome is logged -- otherwise its "passed" would land in the
    fake OUTCOMES and the real run would never judge it."""
    import contextlib

    import conftest
    G = "test/test_x.py::test_y"
    check = test_every_status_agrees_with_this_runs_outcomes

    @contextlib.contextmanager
    def case(status, enforcement, got, collected=True, full=True):
        with monkeypatch.context() as mp:
            mp.setattr(fl, "load", lambda root=None: {"failures": [
                {"id": "Z", "guard": G, "status": status, "enforcement": enforcement}]})
            mp.setattr(conftest, "OUTCOMES", {} if got is None else {G: got})
            mp.setattr(conftest, "COLLECTED", {G} if collected else set())
            mp.setattr(conftest, "FULL_RUN", full)
            yield

    def expect(status, got, exc, match, enforcement="pytest", collected=True, full=True):
        with case(status, enforcement, got, collected, full):
            with pytest.raises(exc, match=match):
                check()

    expect("guarded", "failed", AssertionError, "Z is guarded")
    expect("FIRING", "passed", AssertionError, "Z is FIRING")
    # A full run where the guard only skipped, or recorded nothing: not guarded.
    expect("guarded", "skipped", AssertionError, r"skipped \(a case or all\)")
    # A guard the ledger names but the full run never collected.
    expect("guarded", None, AssertionError, "never collected", collected=False)
    expect("guarded", None, AssertionError, "recorded no outcome")
    # ... unless the entry says it needs local files; then it is reported.
    with case("partial", fl.LOCAL_ONLY, "skipped"):
        with pytest.warns(UserWarning, match="not judged this run"):
            with pytest.raises(AssertionError, match="judged no ledger guard"):
                check()
    # A subset run skips with the reason -- but still fails a lie it saw.
    expect("guarded", None, pytest.skip.Exception, "subset run", collected=False,
           full=False)
    expect("guarded", "failed", AssertionError, "Z is guarded", collected=False,
           full=False)
    with case("guarded", "pytest", "passed"):
        check()
    assert conftest.OUTCOMES is not None and "test/test_x.py::test_y" not in conftest.OUTCOMES


