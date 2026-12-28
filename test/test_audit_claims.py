"""The audit's prose checks, and the script that keeps the watchdog scheduled.

Every test builds its own repo under tmp_path and points the audit at it, so
nothing here reads the real reports, docs or database.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import sqlite3
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _audit():
    spec = importlib.util.spec_from_file_location("audit", ROOT / "tools" / "audit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(name, auc, acc, ll, ece, n=10_063):
    return {"name": name, "n": n, "auc": auc, "accuracy": acc, "log_loss": ll,
            "ece": ece}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repo with a results.json, a manifest and a docs/ to write into."""
    audit = _audit()
    (tmp_path / "reports").mkdir()
    (tmp_path / "docs").mkdir()
    rows = [_row("avg rank (fitted)", 0.5206, 0.5148, 0.69277, 0.00911),
            _row("logistic regression", 0.5465, 0.5319, 0.68980, 0.01206)]
    (tmp_path / "reports" / "results.json").write_text(json.dumps(
        {"n_train": 46_425, "n_val": 11_801, "n_test": 10_063,
         "shipped": "logistic regression", "results": rows}), "utf-8")
    (tmp_path / "reports" / "metrics.json").write_text(json.dumps(
        {"n_test": 10_063, "shipped": "logistic regression", "models": rows}), "utf-8")
    (tmp_path / "reports" / "model_manifest.json").write_text(json.dumps(
        {"artifacts": {"model.joblib": {"test": {"n": 10_063, "auc": 0.546463}}},
         "built": {"database": {"matches": 87_198}}}), "utf-8")
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    audit.write = lambda name, text: (tmp_path / name).write_text(text, "utf-8")
    return audit


def _problems(audit, check):
    rep = audit.Report()
    check(rep)
    return rep.problems


# --- D1: the database is opened read-only -------------------------------

def _database(path):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE matches (match_id TEXT)")
    conn.execute("CREATE TABLE match_players (puuid TEXT, match_id TEXT)")
    conn.executemany("INSERT INTO matches VALUES (?)", [("a",), ("b",)])
    conn.executemany("INSERT INTO match_players VALUES (?, ?)",
                     [("p1", "a"), ("p2", "a"), ("p1", "b")])
    conn.commit()
    conn.close()


def test_the_population_check_opens_the_database_read_only(
        tmp_path, monkeypatch, repo):
    db = tmp_path / "v.db"
    _database(db)
    before = db.read_bytes()
    from valwr import config
    monkeypatch.setattr(config, "load",
                        lambda **k: types.SimpleNamespace(database_path=db))
    monkeypatch.setattr(repo, "DOCS", [])

    opened = []
    real = sqlite3.connect

    def spy(target, *a, **k):
        opened.append((target, k))
        return real(target, *a, **k)

    monkeypatch.setattr(sqlite3, "connect", spy)
    rep = repo.Report()
    repo.check_population(rep)

    assert opened and all("mode=ro" in t and k.get("uri") for t, k in opened)
    assert any("2 matches" in n for n in rep.notes), rep.notes
    assert db.read_bytes() == before, "the audit must not touch the file"
    assert not (tmp_path / "v.db-wal").exists(), "and must not switch it to WAL"
    ro = real(opened[0][0], uri=True)         # the very URI the audit used
    with pytest.raises(sqlite3.OperationalError):
        ro.execute("INSERT INTO matches VALUES ('c')")
    ro.close()


# --- D2: headline figures, in every document ----------------------------

def _doc(repo, name, text):
    path = repo.ROOT / "docs" / name
    path.write_text(text, "utf-8")
    return path


@pytest.mark.parametrize("sentence", [
    "Measured on 10,316 held-out matches.",
    "Scored on the 10,316-match test set.",
    "Calibration on 10,316 matches is flat.",
    "The held-out test set of **10,316 matches** stays untouched.",
    "(n = 10,316)",
])
def test_the_audit_catches_a_stale_test_set_size_in_every_wording(repo, sentence):
    _doc(repo, "DASHBOARD.md", sentence + "\n")
    got = _problems(repo, repo.check_figures)
    assert any("10,316" in p and "DASHBOARD.md" in p for p in got), got


def test_the_audit_reads_every_doc_not_a_fixed_four(repo):
    (repo.ROOT / "README.md").write_text("10,316 held-out matches\n", "utf-8")
    _doc(repo, "ROADMAP.md", "10,316 held-out matches\n")
    _doc(repo, "DATA.md", "10,316 held-out matches\n")
    files = {p.split(": ")[0].rsplit(":", 1)[0].replace("\\", "/").split("/")[-1]
             for p in _problems(repo, repo.check_figures)}
    assert files == {"README.md", "ROADMAP.md", "DATA.md"}


def test_the_audit_accepts_the_current_size_and_subsets(repo):
    _doc(repo, "A.md", "On 10,063 held-out matches, 46,425 training matches.\n"
                       "On those 4,132 test matches the model holds.\n"
                       "Reduced train (n = 25,422) scored lower.\n"
                       "The 11,801-match validation period was used to tune.\n")
    assert _problems(repo, repo.check_figures) == []


def test_the_audit_leaves_a_historical_size_alone(repo):
    _doc(repo, "A.md", "An earlier bundle was scored on 10,316 held-out matches.\n")
    assert _problems(repo, repo.check_figures) == []


def test_the_audit_catches_a_stale_metric_named_beside_the_test_set(repo):
    _doc(repo, "MODELING.md",
         "**Measured on the held-out test set: 50.4% accuracy, AUC 0.508.** "
         "Log loss 0.6931 and ECE 0.031 there.\n")
    got = " ".join(_problems(repo, repo.check_figures))
    for figure in ("AUC 0.508", "accuracy 50.4", "log loss 0.6931", "ECE 0.031"):
        assert figure in got, got


def test_the_audit_catches_a_stale_rank_baseline(repo):
    _doc(repo, "DASHBOARD.md",
         "A real edge on the held-out matches over rank, which scores 50.4%.\n")
    assert any("rank baseline 50.4%" in p for p in _problems(repo, repo.check_figures))


def test_the_audit_passes_any_figure_the_reports_hold(repo):
    """The baseline's numbers are right to quote, and so is a 4-decimal form."""
    _doc(repo, "A.md", "On the held-out test set the shipped model has AUC 0.546, "
                       "53.2% accuracy, log loss 0.6898 and ECE 0.012; rank, "
                       "which scores 51.5%, is behind.\n")
    assert _problems(repo, repo.check_figures) == []


def test_the_audit_ignores_a_validation_or_subset_figure(repo):
    _doc(repo, "A.md", "On the validation period the test set was untouched; "
                       "AUC 0.560 there.\n\n"
                       "On 4,132 such test matches rank scores AUC 0.493.\n\n"
                       "More feature engineering will not yield 90% accuracy.\n")
    assert _problems(repo, repo.check_figures) == []


def test_the_audit_catches_a_stale_database_size(repo):
    _doc(repo, "A.md", "The model is built on 75,892 matches.\n")
    assert any("75,892" in p and "87,198" in p
               for p in _problems(repo, repo.check_figures))


# --- D3: a report with nothing in it, cited as evidence -----------------

def test_the_audit_catches_a_doc_citing_an_empty_report(repo):
    (repo.ROOT / "reports" / "live_review.json").write_text(
        json.dumps({"recorded": 0, "settled": 0, "pending": 0,
                    "competitive": {"n": 0}}), "utf-8")
    (repo.ROOT / "README.md").write_text(
        "intro\nSee `reports/live_review.json` for the live record.\n", "utf-8")
    got = _problems(repo, repo.check_empty_reports)
    assert len(got) == 1 and "README.md:2" in got[0] and "live_review.json" in got[0]


def test_the_audit_leaves_a_populated_or_uncited_report_alone(repo):
    reports = repo.ROOT / "reports"
    (reports / "live_review.json").write_text(
        json.dumps({"recorded": 12, "settled": 9}), "utf-8")
    (reports / "other.json").write_text(json.dumps({"n": 0, "n_test": 0}), "utf-8")
    (repo.ROOT / "README.md").write_text("see reports/live_review.json\n", "utf-8")
    assert _problems(repo, repo.check_empty_reports) == []


# --- E1: a win claimed on too little ------------------------------------

def test_the_audit_catches_a_win_claimed_under_two_standard_errors(repo):
    _doc(repo, "A.md", "The new feature beats the baseline by 1.2 standard errors.\n")
    got = _problems(repo, repo.check_claim_size)
    assert got and "1.2 standard errors" in got[0]


def test_the_audit_catches_a_win_claimed_on_a_small_sample(repo):
    _doc(repo, "A.md", "The score beats chance on 300 teams.\n")
    assert any("300" in p for p in _problems(repo, repo.check_claim_size))


@pytest.mark.parametrize("text", [
    "The feature beats the baseline by 1.2 standard errors: a null.",
    "The score beats chance on 300 teams, which is noise.",
    "It improves by 3.1 standard errors on 300 teams.",
    "It beats chance on 25,000 teams.",
    "It was beaten by 1.2 standard errors, a tie.",
])
def test_the_audit_lets_a_labelled_null_or_a_large_claim_stand(repo, text):
    _doc(repo, "A.md", text + "\n")
    assert _problems(repo, repo.check_claim_size) == []


# --- E2: the watchdog task is registered by a script, not by hand -------

SCRIPT = ROOT / "tools" / "register_watchdog.ps1"


def _script():
    return SCRIPT.read_text(encoding="utf-8")


def test_the_watchdog_script_keeps_the_task_alive_on_battery():
    text = _script()
    settings = re.search(r"New-ScheduledTaskSettingsSet(.*?)\n\n", text, re.S).group(1)
    assert "-AllowStartIfOnBatteries" in settings
    assert "-DontStopIfGoingOnBatteries" in settings
    assert "-StartWhenAvailable" in settings


def test_the_watchdog_script_removes_the_three_day_limit():
    assert "-ExecutionTimeLimit ([TimeSpan]::Zero)" in _script()


def test_the_watchdog_script_runs_watchdog_bat_every_ten_minutes():
    text = _script()
    assert re.search(r"New-ScheduledTaskAction\s+-Execute\s+\$bat", text)
    assert re.search(r"\$bat\s*=\s*Join-Path\s+\$repo\s+'watchdog\.bat'", text)
    assert (ROOT / "watchdog.bat").exists()
    assert "-RepetitionInterval (New-TimeSpan -Minutes 10)" in text
    assert "-Once -At (Get-Date)" in text
    assert re.search(r"Register-ScheduledTask[^\n]*\n?[^\n]*-Force", text)


def test_the_watchdog_script_finds_the_repo_from_its_own_location():
    assert "Split-Path -Parent $PSScriptRoot" in _script()


# --- the audit's offline checks run in the suite, on this tree ---------

OFFLINE = ("check_constants", "check_imports", "check_undefined",
           "check_claim_size", "check_empty_reports")


@pytest.mark.parametrize("name", OFFLINE)
def test_the_audits_offline_checks_pass_on_this_tree(name):
    """The checks that need neither the database nor trained artefacts, run
    on every suite run rather than only when someone remembers the audit.
    check_population and check_artefacts need the real data and stay manual
    (the ledger marks F51 and F52 partial for that reason); check_figures is
    FIRING (D1) until the next retrain regenerates the stale doc figures."""
    audit = _audit()
    rep = audit.Report()
    getattr(audit, name)(rep)
    assert rep.problems == [], "\n".join(rep.problems)
