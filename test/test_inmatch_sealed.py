"""Who may read the in-match Parquet, and who may even name the sealed area.

The extraction writes development rows under `<base>/development/` and every
later row under a separate sealed directory. These tests scan every module
in valwr/, tools/ and test/ and fail if:

* a module that reads Parquet also points at the in-match extraction, unless
  it is valwr/inmatch/split.py (development rows only) or
  valwr/inmatch/extract.py (the writer);
* a module names the sealed directory, unless it is extract.py, a scorer in
  `holdout.READERS`, or an in-match test working on a synthetic extraction in
  a temporary directory (which may not point at the real one);
* split.py mentions the sealed directory at all.

Each rule is checked against planted offenders, so a scanner that stopped
firing would fail too.
"""

from __future__ import annotations

import ast
import pathlib
import re

import pytest

from valwr.model import holdout

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPLIT = "valwr/inmatch/split.py"
EXTRACT = "valwr/inmatch/extract.py"
PARQUET_READERS = {SPLIT, EXTRACT}
SEALED_NAMERS = {EXTRACT, *holdout.READERS}
# This file: its planted offenders are strings, never executed.
SELF = "test/test_inmatch_sealed.py"

PARQUET_MODULES = ("pyarrow.parquet", "pyarrow.dataset", "polars", "duckdb",
                   "fastparquet")
PARQUET_CALLS = {"read_parquet", "scan_parquet", "read_table", "ParquetFile",
                 "ParquetDataset", "read_pandas"}
# Names in valwr.inmatch that locate the extraction on disk.
LOCATION_NAMES = {"DEFAULT_DIR", "DEV_SUBDIR", "SEALED_SUBDIR", "AREAS", "_read"}
REAL_PATH = re.compile(r"data[/\\]+inmatch", re.I)
SEALED_STR = re.compile(r"(^|[/\\])sealed($|[/\\])", re.I)


def _modules():
    for top in ("valwr", "tools", "test"):
        for p in sorted((ROOT / top).rglob("*.py")):
            yield p.relative_to(ROOT).as_posix(), p.read_text(encoding="utf-8")


def _facts(source: str) -> dict:
    tree = ast.parse(source)
    inmatch_aliases: set[str] = set()
    f = {"parquet": False, "location": False, "real_path": False, "sealed": False}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith(PARQUET_MODULES):
                    f["parquet"] = True
                if a.name.startswith("valwr.inmatch"):
                    inmatch_aliases.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod.startswith(PARQUET_MODULES) or (
                    mod == "pyarrow" and {a.name for a in node.names} & {"parquet", "dataset"}):
                f["parquet"] = True
            if mod.startswith("valwr.inmatch") or mod == "valwr.inmatch":
                for a in node.names:
                    if a.name in LOCATION_NAMES:
                        f["location"] = True
                        f["sealed"] |= a.name == "SEALED_SUBDIR"
                    inmatch_aliases.add(a.asname or a.name)
        elif isinstance(node, ast.Attribute):
            if node.attr in PARQUET_CALLS:
                f["parquet"] = True
            if node.attr in LOCATION_NAMES and isinstance(node.value, ast.Name) \
                    and node.value.id in inmatch_aliases | {"split", "extract"}:
                f["location"] = True
                f["sealed"] |= node.attr == "SEALED_SUBDIR"
        elif isinstance(node, ast.Name) and node.id in PARQUET_CALLS:
            f["parquet"] = True
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if REAL_PATH.search(node.value):
                f["location"] = f["real_path"] = True
            if SEALED_STR.search(node.value.strip()):
                f["sealed"] = True
    return f


def violations(path: str, source: str) -> list[str]:
    f = _facts(source)
    out = []
    if f["parquet"] and f["location"] and path not in PARQUET_READERS:
        is_synthetic_test = path.startswith("test/test_inmatch_") and not f["real_path"]
        if not is_synthetic_test:
            out.append("reads Parquet and points at the in-match extraction")
    if f["sealed"] and path not in SEALED_NAMERS:
        is_synthetic_test = path.startswith("test/test_inmatch_") and not f["real_path"]
        if not is_synthetic_test:
            out.append("names the sealed in-match directory")
    if path == SPLIT and "sealed" in source.lower():
        out.append("split.py mentions the sealed directory")
    return out


def test_no_module_reads_the_in_match_parquet_or_names_the_sealed_area_without_leave():
    bad = {p: v for p, s in _modules() if p != SELF and (v := violations(p, s))}
    assert not bad, bad


def test_the_loader_does_not_know_the_sealed_directory_exists():
    src = (ROOT / SPLIT).read_text(encoding="utf-8")
    assert "sealed" not in src.lower()


@pytest.mark.parametrize("source", [
    "import pyarrow.parquet as pq\nfrom valwr.inmatch.split import DEFAULT_DIR\n"
    "pq.read_table(DEFAULT_DIR / 'development' / 'rounds')\n",
    "import pandas as pd\npd.read_parquet('D:/valwr/data/inmatch/development/rounds')\n",
    "import pyarrow.dataset as ds\nfrom valwr.inmatch import split\n"
    "ds.dataset(str(split.DEFAULT_DIR))\n",
])
def test_the_scanner_catches_a_planted_parquet_reader(source):
    assert violations("valwr/model/sneaky.py", source)
    assert violations("tools/sneaky.py", source)
    assert not violations(EXTRACT, source)


@pytest.mark.parametrize("source", [
    "from valwr.inmatch.extract import SEALED_SUBDIR\n",
    "from valwr.inmatch import extract\nx = extract.SEALED_SUBDIR\n",
    "p = 'D:/valwr/data/inmatch/sealed/rounds'\n",
    "p = base / 'sealed' / 'rounds'\n",
])
def test_the_scanner_catches_a_planted_mention_of_the_sealed_area(source):
    assert violations("valwr/model/sneaky.py", source)
    assert violations("tools/report.py", source)
    for reader in holdout.READERS:
        assert "names the sealed in-match directory" not in violations(reader, source)


def test_a_test_pointing_at_the_real_extraction_gets_no_synthetic_pass():
    src = ("import pyarrow.parquet as pq\n"
           "pq.read_table('D:/valwr/data/inmatch/sealed/match_index')\n")
    assert len(violations("test/test_inmatch_whatever.py", src)) == 2


def test_the_scanner_ignores_unrelated_parquet_and_the_word_sealed_in_prose():
    assert not violations("tools/other.py", "import pandas as pd\npd.read_parquet('x.parquet')\n")
    assert not violations("tools/other.py", "'''the envelope is sealed shut'''\n")
