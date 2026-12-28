"""The plain-accuracy table: counted per state, clustered per match, and
only ever for a model the gate passed."""

import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture(scope="module")
def tool():
    path = Path(__file__).resolve().parent.parent / "tools" / "inmatch_accuracy.py"
    spec = importlib.util.spec_from_file_location("inmatch_accuracy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_accuracy_by_round_and_by_confidence(tool):
    s = pd.DataFrame({"match_id": ["a", "a", "b", "b"], "round_no": [0, 1, 0, 1],
                      "y": [1, 1, 0, 0], "p": [.6, .95, .6, .15], "b1": [.4, .9, .6, .8]})
    t = tool.table(s)
    assert t["all_rounds"]["accuracy"] == 0.75 and t["all_rounds"]["score_only"] == 0.25
    assert t["all_rounds"]["matches"] == 2 and t["all_rounds"]["states"] == 4
    # Two matches at 2/2 and 1/2, centred on 3/4: sqrt(.5**2 + .5**2) / 4.
    assert t["all_rounds"]["se"] == pytest.approx(0.1768, abs=1e-4)
    assert t["by_round"]["0"]["accuracy"] == 0.5 and t["by_round"]["1"]["accuracy"] == 1
    assert t["confident"]["0.8"]["states"] == 2 and t["confident"]["0.8"]["share"] == 0.5
    assert t["confident"]["0.9"]["states"] == 1


def test_a_model_the_gate_did_not_pass_is_refused(tool, monkeypatch, tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("")
    monkeypatch.setattr(tool.gate, "LEDGER", ledger)
    monkeypatch.setattr(tool.gate, "load_candidate", lambda p: (
        type("C", (), {"name": "match_X"}), b""))
    monkeypatch.setattr(tool.gate, "candidate_digest", lambda c, s: "x")
    monkeypatch.setattr(tool.gate, "prior_manifest_path", tool.gate.prior_manifest_path)
    monkeypatch.setattr(tool.split, "load", lambda *a, **k: pytest.fail("read data"))
    with pytest.raises(RuntimeError, match="no verdict"):
        tool.main(["x.py"])


def test_the_readme_table_is_the_report():
    root = Path(__file__).resolve().parent.parent
    text = (root / "README.md").read_text(encoding="utf-8")
    rep = json.loads((root / "reports" / "inmatch_accuracy.json").read_text(encoding="utf-8"))
    section = text[text.index("### During the match"):text.index("### It beats rank")]
    rows = re.findall(r"^\| \**(\d+)\** \| \**([\d.]+)%\** \| ([\d.]+)% \| ([\d,]+) \|", section, re.M)
    assert len(rows) == 5
    for rnd, model, score, n in rows:
        r = rep["by_round"][rnd]
        assert n == f"{r['matches']:,}"
        for shown, k in ((model, "accuracy"), (score, "score_only")):
            assert abs(float(shown) - 100 * r[k]) < 0.0501      # the report is itself rounded
    top = text[:text.index("## The problem")]
    sure = rep["confident"]["0.9"]
    for want in (f"{rep['by_round']['18']['accuracy']:.1%}", f"{rep['all_rounds']['accuracy']:.1%}",
                 f"{sure['accuracy']:.1%}", f"{sure['share']:.0%} of rounds"):
        assert want in top


def test_judged_code_keeps_the_bytes_the_ledger_recorded():
    """The gate's digest is over raw bytes, so a checkout with other line endings
    would void a PASS. Content edited since is another matter, and not checked."""
    root = Path(__file__).resolve().parent.parent
    sha = lambda b: hashlib.sha256(b).hexdigest()
    checked = 0
    for line in (root / "reports" / "inmatch_gate_ledger.jsonl").read_text("utf-8").splitlines():
        e = json.loads(line)
        for name, want in (e.get("candidate_modules") or {}).items() if e.get("verdict") == "PASS" else ():
            raw = (root / name).read_bytes()
            lf = raw.replace(b"\r\n", b"\n")
            if want in (sha(lf), sha(lf.replace(b"\n", b"\r\n"))):
                assert sha(raw) == want, f"{name}: line endings differ from the judged file; see .gitattributes"
                checked += 1
    assert checked
