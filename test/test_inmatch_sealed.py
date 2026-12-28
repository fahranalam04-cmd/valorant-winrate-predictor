"""Who may read the in-match Parquet, and who may even name the sealed area.

The extraction writes development rows to the development directory
(`split.DEFAULT_DIR`) and every later row to a sibling directory whose path
is built in one private place in extract.py. The rule is inverted: in-match
code and tests obtain rows only through `split.load` (or
`valwr.inmatch.features`, which calls it). These tests scan every module in
valwr/, tools/ and test/ and fail if:

* R1 -- a module that references the in-match data reads Parquet, unless
  it is valwr/inmatch/split.py or valwr/inmatch/extract.py. "References"
  means it names a location (`DEFAULT_DIR`, `DEV_SUBDIR`,
  `development_dir`, or an extract.py helper returning the sealed path),
  calls `extract.run` (so a test's own extraction in a temporary directory
  counts), or holds the in-match path as a string (constant-folded, so
  'in' + 'match' counts). "Reads Parquet" means
  importing or calling any Parquet reader (pandas/pyarrow/polars/duckdb/
  fastparquet, including `pyarrow.dataset` reached through a bare
  `import pyarrow`, or `importlib` by name) *or* calling a function, in any
  module, that does so -- resolved through imports across the whole tree, so
  a reader helper defined elsewhere and called with the in-match directory
  is caught. There is no synthetic-test exemption.
* R2 -- a module names the sealed directory: a string that folds to it, an
  identifier containing "sealed", or extract.py's private helpers that
  return its path. Only extract.py and `holdout.READERS` may, plus the
  ALLOWED test entries below, each with its reason.
* R3 -- a module climbs out of the development directory (`.parent`,
  `.parents`, `dirname` or a `..` component applied to the in-match
  location), which is how the extraction root holding the sealed area would
  be reached. Only extract.py may.
* R4 -- a test points at the real extraction on D:.
* R5 -- split.py mentions the sealed directory at all.

Every rule is checked against planted offenders, so a scanner that stopped
firing would fail too. Limits, documented rather than fixed: the scan is
static, so a path or reader reached through runtime values it cannot fold
(`getattr(pd, name)` with `name` computed at run time, `eval`, a path read
from a file or passed in from another module's variable) is not seen; a
test that reads an extraction made by a fixture in another file, without
itself naming a location or calling extract.run, is not seen either; and
nothing stops a person opening the files by hand.
"""

from __future__ import annotations

import ast
import functools
import pathlib
import re
from pathlib import Path

import pytest

from valwr.model import holdout

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPLIT = "valwr/inmatch/split.py"
EXTRACT = "valwr/inmatch/extract.py"
PARQUET_READERS = {SPLIT, EXTRACT}
SEALED_NAMERS = {EXTRACT, *holdout.READERS}
CLIMBERS = {EXTRACT}
# This file: its planted offenders are strings, never executed.
SELF = "test/test_inmatch_sealed.py"

R1 = "reads Parquet and references the in-match data"
R2 = "names the sealed in-match directory"
R3 = "climbs out of the development directory"
R4 = "points a test at the real extraction"
R5 = "split.py mentions the sealed directory"

# Test files that must reach the sealed area of a *synthetic* extraction in a
# temporary directory, and why. Counts and deletion only: no Parquet reader
# (R1 has no exemption), no real path (R4).
ALLOWED = {
    ("test/test_inmatch_extract.py", R2):
        "proves later matches are routed to the sealed directory and that "
        "their quality counters live there, not in the checkpoint, via "
        "extract._sealed_row_counts / _sealed_counters (Parquet metadata "
        "and JSON counts, no rows)",
    ("test/test_inmatch_split.py", R2):
        "deletes the synthetic extraction's sealed directory "
        "(extract._layout) to prove split.load never needs it, and counts "
        "its match_index rows (extract._sealed_row_counts, metadata only) to "
        "prove the later matches were routed there",
}

PARQUET_MODULES = ("pyarrow.parquet", "pyarrow.dataset", "polars", "duckdb",
                   "fastparquet")
PARQUET_CALLS = {"read_parquet", "scan_parquet", "read_table", "ParquetFile",
                 "ParquetDataset", "read_pandas"}
# Readers outside split.py/extract.py may call: they return development rows
# (or, for the sealed counters, counts) and nothing else. Every other function
# that reads Parquet -- in any module -- is a reader helper.
SANCTIONED = {("valwr.inmatch.split", "load"), ("valwr.inmatch.extract", "run"),
              ("valwr.inmatch.extract", "row_counts"),
              ("valwr.inmatch.extract", "_sealed_row_counts")}
# Identifiers that locate the extraction on disk, and extract.py helpers that
# hand back the sealed path.
LOCATION_NAMES = {"DEFAULT_DIR", "development_dir"}
SEALED_HELPERS = {"_layout", "_areas", "_load_seen", "_later_qc_path",
                  "_load_later_qc", "_sealed_row_counts", "_sealed_counters"}
LOCATION_REFS = LOCATION_NAMES | SEALED_HELPERS | {"DEV_SUBDIR"}
# Calling these makes an extraction, so the caller is working on in-match data.
EXTRACTORS = {("valwr.inmatch.extract", "run")}
INMATCH_STR = re.compile(r"(^|[/\\])inmatch($|[/\\])", re.I)
REAL_PATH = re.compile(r"data[/\\]+inmatch", re.I)
SEALED_STR = re.compile(r"(^|[/\\])sealed($|[/\\])", re.I)
DOTDOT = re.compile(r"(^|[/\\])\.\.($|[/\\])")


def _modules():
    for top in ("valwr", "tools", "test"):
        for p in sorted((ROOT / top).rglob("*.py")):
            yield p.relative_to(ROOT).as_posix(), p.read_text(encoding="utf-8")


def _modname(path: str) -> str:
    return path[:-3].replace("/", ".").removesuffix(".__init__")


def _fold(node) -> str | None:
    """The string an expression of constants evaluates to, if it is one."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a, b = _fold(node.left), _fold(node.right)
        return None if a is None or b is None else a + b
    if isinstance(node, ast.FormattedValue):
        return _fold(node.value)
    if isinstance(node, ast.JoinedStr):
        parts = [_fold(v) for v in node.values]
        return None if None in parts else "".join(parts)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "join" and len(node.args) == 1
            and isinstance(node.args[0], (ast.List, ast.Tuple))):
        sep = _fold(node.func.value)
        parts = [_fold(e) for e in node.args[0].elts]
        return None if sep is None or None in parts else sep.join(parts)
    return None


def _docstrings(tree) -> set[int]:
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            b = n.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant):
                out.add(id(b[0].value))
    return out


class _Module:
    """Facts about one module, and how it resolves the names it calls."""

    def __init__(self, path: str, source: str):
        self.path, self.name = path, _modname(path)
        self.tree = ast.parse(source)
        self.modules: dict[str, str] = {}               # alias -> module
        self.symbols: dict[str, tuple[str, str]] = {}   # alias -> (module, name)
        self.inmatch_import = False
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    if a.asname:
                        self.modules[a.asname] = a.name
                    else:
                        self.modules[a.name.split(".")[0]] = a.name.split(".")[0]
                    self.inmatch_import |= a.name.startswith("valwr.inmatch")
            elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
                for a in n.names:
                    self.symbols[a.asname or a.name] = (n.module, a.name)
                self.inmatch_import |= n.module.startswith("valwr.inmatch")
        self.functions: dict[str, list] = {}
        for n in ast.walk(self.tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.functions.setdefault(n.name, []).append(n)
        docs = _docstrings(self.tree)
        self.strings = [s for n in ast.walk(self.tree)
                        if id(n) not in docs and (s := _fold(n)) is not None]
        # Computed once per module; the cross-module fixed point uses these.
        self.direct_fns = {f for f, defs in self.functions.items()
                           if any(self.is_parquet(n) for d in defs for n in ast.walk(d))}
        self.fn_calls = {f: set(self.calls(defs)) for f, defs in self.functions.items()}
        self.reads = any(self.is_parquet(n) for n in ast.walk(self.tree))
        self.all_calls = set(self.calls([self.tree]))

    def is_parquet(self, node) -> bool:
        if isinstance(node, ast.Import):
            return any(a.name.startswith(PARQUET_MODULES) for a in node.names)
        if isinstance(node, ast.ImportFrom):
            mod, names = node.module or "", {a.name for a in node.names}
            return (mod.startswith(PARQUET_MODULES) or bool(names & PARQUET_CALLS)
                    or (mod == "pyarrow" and bool(names & {"parquet", "dataset"})))
        if isinstance(node, ast.Attribute):
            if node.attr in PARQUET_CALLS:
                return True
            return (node.attr in ("parquet", "dataset") and isinstance(node.value, ast.Name)
                    and self.modules.get(node.value.id) == "pyarrow")
        if isinstance(node, ast.Name):
            return node.id in PARQUET_CALLS
        if isinstance(node, (ast.Constant, ast.BinOp, ast.JoinedStr)):
            # importlib.import_module('pyarrow.parquet'), getattr(pd, 'read_parquet')
            v = _fold(node)
            return v in PARQUET_MODULES or v in PARQUET_CALLS
        return False

    def callee(self, call: ast.Call) -> tuple[str, str] | None:
        f = call.func
        if isinstance(f, ast.Name):
            if f.id in self.functions:
                return self.name, f.id
            return self.symbols.get(f.id)
        parts = []
        while isinstance(f, ast.Attribute):
            parts.append(f.attr)
            f = f.value
        if not isinstance(f, ast.Name) or not parts:
            return None
        parts.reverse()
        if f.id in self.symbols:                        # from pkg import mod
            mod, name = self.symbols[f.id]
            head = f"{mod}.{name}"
        elif f.id in self.modules:
            head = self.modules[f.id]
        else:
            return None
        dotted = ".".join([head, *parts])
        mod, _, name = dotted.rpartition(".")
        return mod, name

    def calls(self, nodes):
        for top in nodes:
            for n in ast.walk(top):
                if isinstance(n, ast.Call) and (c := self.callee(n)):
                    yield c


def _reader_helpers(mods: dict[str, _Module]) -> set[tuple[str, str]]:
    """Every (module, function) that reads Parquet, directly or through
    another reader helper, to a fixed point across the whole tree."""
    helpers: set[tuple[str, str]] = set()
    changed = True
    while changed:
        changed = False
        for m in mods.values():
            for fname, calls in m.fn_calls.items():
                key = (m.name, fname)
                if key in helpers:
                    continue
                if fname in m.direct_fns or any(
                        c in helpers and c not in SANCTIONED for c in calls):
                    helpers.add(key)
                    changed = True
    return helpers


def _climbs(m: _Module) -> bool:
    def locates(node) -> bool:
        return any((isinstance(n, ast.Name) and n.id in LOCATION_NAMES)
                   or (isinstance(n, ast.Attribute) and n.attr in LOCATION_NAMES)
                   for n in ast.walk(node))
    for n in ast.walk(m.tree):
        if isinstance(n, ast.Attribute) and n.attr in ("parent", "parents") \
                and locates(n.value):
            return True
        if isinstance(n, ast.Call) and isinstance(n.func, (ast.Attribute, ast.Name)) \
                and getattr(n.func, "attr", getattr(n.func, "id", "")) == "dirname" \
                and any(locates(a) for a in n.args):
            return True
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) \
                and n.func.id == "getattr" and len(n.args) >= 2 \
                and _fold(n.args[1]) in ("parent", "parents") and locates(n.args[0]):
            return True
    return any(DOTDOT.search(s) for s in m.strings) and _near_inmatch(m)


def _near_inmatch(m: _Module) -> bool:
    for n in ast.walk(m.tree):
        if (isinstance(n, ast.Name) and n.id in LOCATION_REFS) or \
                (isinstance(n, ast.Attribute) and n.attr in LOCATION_REFS):
            return True
        if isinstance(n, ast.ImportFrom) and any(a.name in LOCATION_REFS for a in n.names):
            return True
    if m.all_calls & EXTRACTORS:
        return True
    # getattr(split, 'DEFAULT_DIR') and friends
    return any(INMATCH_STR.search(s.strip()) or s in LOCATION_REFS for s in m.strings)


def _names_sealed(m: _Module) -> bool:
    if any(SEALED_STR.search(s.strip()) for s in m.strings):
        return True
    for n in ast.walk(m.tree):
        ids = []
        if isinstance(n, ast.Name):
            ids = [n.id]
        elif isinstance(n, ast.Attribute):
            ids = [n.attr]
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            ids = [x for a in n.names for x in (a.name, a.asname) if x]
        for i in ids:
            if "sealed" in i.lower() or i in SEALED_HELPERS:
                return True
    return False


@functools.lru_cache(maxsize=None)
def _module(path: str, source: str) -> _Module:
    return _Module(path, source)


def scan(sources: dict[str, str]) -> dict[str, list[str]]:
    """path -> the rules it breaks, for a whole tree of modules at once."""
    mods = {p: _module(p, s) for p, s in sources.items()}
    helpers = _reader_helpers(mods)
    out: dict[str, list[str]] = {}
    for p, m in mods.items():
        v = []
        if p not in PARQUET_READERS and _near_inmatch(m):
            via = any(c in helpers and c not in SANCTIONED and c[0] != m.name
                      for c in m.all_calls)
            if m.reads or via:
                v.append(R1)
        if p not in SEALED_NAMERS and _names_sealed(m):
            v.append(R2)
        if p not in CLIMBERS and _climbs(m):
            v.append(R3)
        if p.startswith("test/") and any(REAL_PATH.search(s) for s in m.strings):
            v.append(R4)
        if p == SPLIT and "sealed" in sources[p].lower():
            v.append(R5)
        v = [r for r in v if (p, r) not in ALLOWED]
        if v:
            out[p] = v
    return out


@functools.lru_cache(maxsize=1)
def _repo_items() -> tuple:
    return tuple((p, s) for p, s in _modules() if p != SELF)


def _repo() -> dict[str, str]:
    return dict(_repo_items())


def _with(**planted) -> dict[str, list[str]]:
    """Scan the repository plus planted modules (keyword: path with / as __)."""
    tree = _repo()
    tree.update({k.replace("__", "/") + ".py": v for k, v in planted.items()})
    return scan(tree)


# --------------------------------------------------------------------------
# The repository


def test_no_module_reads_the_in_match_parquet_or_names_the_sealed_area_without_leave():
    bad = scan(_repo())
    assert not bad, bad


def test_every_allow_list_entry_is_still_needed():
    tree = _repo()
    for (path, rule), reason in list(ALLOWED.items()):
        assert reason and rule == R2      # nothing may be excused from R1/R3/R4
        del ALLOWED[(path, rule)]
        try:
            assert rule in scan({path: tree[path]}).get(path, []), (path, rule)
        finally:
            ALLOWED[(path, rule)] = reason


def test_the_loader_does_not_know_the_sealed_directory_exists():
    src = (ROOT / SPLIT).read_text(encoding="utf-8")
    assert "sealed" not in src.lower()


def test_the_default_directory_is_the_development_directory():
    from valwr.inmatch import extract, split
    assert split.DEFAULT_DIR.name == extract.DEV_SUBDIR == "development"
    root, dev, _ = extract._layout(split.DEFAULT_DIR)
    assert dev == split.DEFAULT_DIR and extract.development_dir(root) == dev


def test_no_public_constant_names_the_extraction_root_or_the_sealed_area():
    import importlib
    from valwr.inmatch import extract, split
    root, _, sealed = extract._layout(split.DEFAULT_DIR)
    for f in sorted((ROOT / "valwr" / "inmatch").glob("*.py")):
        mod = importlib.import_module(_modname(f.relative_to(ROOT).as_posix()))
        for name, value in vars(mod).items():
            if name.startswith("_") or not isinstance(value, (str, Path)):
                continue
            if isinstance(value, str) and not re.search(r"[/\\]", value):
                assert value.lower() != "sealed", (f.name, name)
                continue
            assert Path(value) not in (root, sealed), (f.name, name, value)


def test_the_sealed_path_is_built_in_exactly_one_place_in_extract():
    tree = ast.parse((ROOT / EXTRACT).read_text(encoding="utf-8"))
    docs = _docstrings(tree)
    homes = []
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for n in ast.walk(fn):
                if id(n) not in docs and isinstance(n, ast.Constant) \
                        and isinstance(n.value, str) and SEALED_STR.search(n.value.strip()):
                    homes.append(fn.name)
    module_level = [n for n in tree.body if not isinstance(
        n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Expr))
        and any(isinstance(c, ast.Constant) and isinstance(c.value, str)
                and SEALED_STR.search(c.value.strip()) for c in ast.walk(n))]
    assert homes == ["_layout"] and not module_level


# --------------------------------------------------------------------------
# Planted offenders: each evasion form the review named


@pytest.mark.parametrize("source", [
    # pandas on the extraction root: reads the sealed rows recursively
    "import pandas as pd\nfrom valwr.inmatch import split\n"
    "pd.read_parquet(split.DEFAULT_DIR.parent)\n",
    # ...or on whatever directory it is handed
    "import pandas as pd\nfrom valwr.inmatch import split\n"
    "def f(base=split.DEFAULT_DIR):\n    return pd.read_parquet(base)\n",
    # ...or on the path spelled out, even in pieces
    "import pandas as pd\npd.read_parquet('D:/valwr/data/in' + 'match')\n",
    "from pandas import read_parquet as rp\nfrom valwr.inmatch import split\n"
    "rp(split.DEFAULT_DIR)\n",
    # names reached by literal getattr
    "import pandas as pd\nfrom valwr.inmatch import split\n"
    "getattr(pd, 'read_' + 'parquet')(getattr(split, 'DEFAULT_DIR'))\n",
    "import pandas as pd\nfrom valwr.inmatch import split\n"
    "pd.read_parquet(getattr(split, 'DEFAULT' + '_DIR'))\n",
])
def test_read_parquet_on_the_root_is_caught(source):
    assert R1 in _with(tools__sneaky=source)["tools/sneaky.py"]
    assert R1 in _with(valwr__model__sneaky=source)["valwr/model/sneaky.py"]


@pytest.mark.parametrize("source", [
    "import pyarrow as pa\nfrom valwr.inmatch.split import DEFAULT_DIR\n"
    "pa.dataset.dataset(DEFAULT_DIR.parent)\n",
    "import pyarrow\nfrom valwr.inmatch import split\n"
    "pyarrow.dataset.dataset(str(split.DEFAULT_DIR))\n",
    "import pyarrow.dataset as ds\nfrom valwr.inmatch import split\n"
    "ds.dataset(split.DEFAULT_DIR)\n",
    "from pyarrow import dataset\nfrom valwr.inmatch import split\n"
    "dataset.dataset(split.DEFAULT_DIR)\n",
    "import importlib\nfrom valwr.inmatch import split\n"
    "importlib.import_module('pyarrow.' + 'dataset').dataset(split.DEFAULT_DIR)\n",
])
def test_pyarrow_dataset_on_the_root_is_caught(source):
    assert R1 in _with(tools__sneaky=source)["tools/sneaky.py"]


def test_a_reader_helper_in_another_module_called_with_the_root_is_caught():
    found = _with(
        valwr__util__pio="import pandas as pd\ndef rd(p):\n    return pd.read_parquet(p)\n",
        valwr__util__pio2="from valwr.util.pio import rd\ndef rd2(p):\n    return rd(p)\n",
        tools__a="from valwr.util import pio\nfrom valwr.inmatch import split\n"
                 "pio.rd(split.DEFAULT_DIR)\n",
        tools__b="from valwr.util.pio2 import rd2 as r\nfrom valwr.inmatch import split\n"
                 "r(split.DEFAULT_DIR)\n",
        tools__c="import valwr.util.pio\nfrom valwr.inmatch import split\n"
                 "valwr.util.pio.rd(split.DEFAULT_DIR)\n",
        tools__d="from valwr.inmatch import split\nsplit._read(split.DEFAULT_DIR, 'rounds', None)\n",
        tools__e="from valwr.inmatch import extract\nextract._load_seen(extract.DEFAULT_DIR)\n",
    )
    for t in "abcde":
        assert R1 in found[f"tools/{t}.py"], t
    # The helpers alone point at nothing in-match, so they pass.
    assert "valwr/util/pio.py" not in found and "valwr/util/pio2.py" not in found


@pytest.mark.parametrize("source", [
    "p = base / ('seal' + 'ed')\n",
    "p = base / f\"{'seal'}ed\"\n",
    "p = base / ''.join(['se', 'aled'])\n",
    "p = 'D:/valwr/data/inmatch/sealed/rounds'\n",
    "from valwr.inmatch import extract\np = extract._layout(d)[2]\n",
    "from valwr.inmatch.extract import _sealed_row_counts\n",
])
def test_naming_the_sealed_area_is_caught_however_spelled(source):
    assert R2 in _with(tools__report=source)["tools/report.py"]
    for reader in holdout.READERS:
        assert R2 not in scan({reader: source}).get(reader, [])


@pytest.mark.parametrize("source", [
    "from valwr.inmatch import split\nroot = split.DEFAULT_DIR.parent\n",
    "from valwr.inmatch.split import DEFAULT_DIR\nroot = DEFAULT_DIR.parents[0]\n",
    "import os\nfrom valwr.inmatch import split\nroot = os.path.dirname(split.DEFAULT_DIR)\n",
    "from valwr.inmatch import split\nroot = split.DEFAULT_DIR / '..'\n",
    "from valwr.inmatch import split\nroot = getattr(split.DEFAULT_DIR, 'par' + 'ent')\n",
])
def test_climbing_out_of_the_development_directory_is_caught(source):
    assert R3 in _with(tools__sneaky=source)["tools/sneaky.py"]


@pytest.mark.parametrize("source", [
    "import pandas as pd\nfrom valwr.inmatch import extract\n"
    "def test_x(tmp_path):\n    extract.run('u', extract.development_dir(tmp_path))\n"
    "    pd.read_parquet(tmp_path)\n",
    "import pyarrow.parquet as pq\nfrom valwr.inmatch import extract\n"
    "def test_x(tmp_path):\n    pq.read_table(extract.development_dir(tmp_path) / 'rounds')\n",
])
def test_a_test_reading_its_own_extraction_gets_no_synthetic_pass(source):
    assert R1 in _with(test__test_inmatch_whatever=source)["test/test_inmatch_whatever.py"]


def test_a_test_pointing_at_the_real_extraction_is_caught():
    src = "from valwr.inmatch import split\nsplit.load('rounds', base='D:/valwr/data/inmatch/development')\n"
    assert R4 in _with(test__test_whatever=src)["test/test_whatever.py"]


def test_the_sanctioned_readers_and_unrelated_parquet_pass():
    found = _with(
        tools__ok1="from valwr.inmatch import split\nsplit.load('rounds')\n",
        tools__ok2="from valwr.inmatch import features\nfeatures.load(['map'])\n",
        tools__ok3="import pandas as pd\npd.read_parquet('x.parquet')\n",
        tools__ok4="'''the envelope is sealed shut'''\n",
    )
    assert not {k: v for k, v in found.items() if k.startswith("tools/ok")}
