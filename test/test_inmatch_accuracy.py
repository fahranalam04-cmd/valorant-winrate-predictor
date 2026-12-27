"""The plain-accuracy table: counted per state, clustered per match, and
only ever for a model the gate passed."""

import importlib.util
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
