"""Every test runs as a fresh clone would, whatever this machine holds.

CI runs the suite with no .env, no trained model and no database, and the
suite is built to pass that way. Nothing enforced it locally: `config.load`
read the developer's .env, so tests saw the real database path, the real
models directory and the real API key. Seven settler tests passed only because
trained models sat in models/ -- they failed the day the database moved to
another drive, and would have failed in CI on the next push.

So the .env is never read here, and every setting it could supply is pinned to
something harmless. A test that needs a setting sets it itself.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

_SANDBOX = Path(tempfile.mkdtemp(prefix="valwr-tests-"))

ISOLATED = {
    "HENRIK_API_KEY": "",
    "HENRIK_TIER": "basic",
    "REGION": "na",
    "PLATFORM": "pc",
    "RIOT_NAME": "",
    "RIOT_TAG": "",
    # Neither exists: anything that opens "the configured database" or looks
    # for "the trained model" finds nothing, exactly as on a fresh clone.
    "DATABASE_PATH": str(_SANDBOX / "valwr.db"),
    "MODELS_PATH": str(_SANDBOX / "models"),
}


def pytest_configure(config):
    # Before collection, so nothing -- not even a module imported while
    # collecting -- gets to read the developer's settings first.
    os.environ.update(ISOLATED)
    from valwr import config as settings
    settings.load_dotenv = lambda *a, **k: False


def pytest_unconfigure(config):
    # A test that failed can leave a SQLite connection reachable only from
    # its traceback, and Windows will not delete a file that is open. Closed
    # by collecting them first, or a failing run left its sandbox behind.
    import gc
    gc.collect()
    shutil.rmtree(_SANDBOX, ignore_errors=True)


# --- the failure ledger's statuses against what actually ran -------------
#
# Every pytest outcome of this session, keyed "test/file.py::test_name" (all
# parametrizations folded together: a guard passes only if every case does).
# test_failure_ledger.py::test_every_status_agrees_with_this_runs_outcomes is
# moved to the very end of the run and compares them with the ledger, so a
# "guarded" entry whose test failed, or a "FIRING" entry whose test passed, is
# a counted failure of the run rather than a document that quietly lies.

OUTCOMES: dict[str, str] = {}
# Every test this session will run, keyed the same way, fixed after `-k` and
# other deselection: the status check uses it to tell a full run (every
# ledger guard collected) from a subset run, which it skips rather than fails.
COLLECTED: set[str] = set()
LAST = "test_every_status_agrees_with_this_runs_outcomes"


def _key(nodeid: str) -> str:
    path, _, name = nodeid.partition("::")
    return f"{path.replace(os.sep, '/')}::{name.split('[', 1)[0]}"


def pytest_collection_finish(session):
    COLLECTED.update(_key(i.nodeid) for i in session.items)


def pytest_collection_modifyitems(session, config, items):
    last = [i for i in items if i.name == LAST]
    if last:
        items[:] = [i for i in items if i.name != LAST] + last


def pytest_runtest_logreport(report):
    if report.when == "call" or report.outcome != "passed":
        key = _key(report.nodeid)
        prior = OUTCOMES.get(key)
        if report.failed or prior == "failed":
            OUTCOMES[key] = "failed"
        elif report.skipped and prior is None:
            OUTCOMES[key] = "skipped"
        elif report.passed and prior in (None, "skipped"):
            OUTCOMES[key] = "passed"
