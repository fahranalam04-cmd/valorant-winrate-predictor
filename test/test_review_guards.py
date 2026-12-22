"""Guards for review findings that the main test files do not pin down.

Each test here is the ledger guard of one entry in reports/failure_ledger.json
(P6, IG2a, IG5, IG8, ..., PR3, PR6) and is mutation-checked by
tools/mutate_ledger.py. They live in their own file so the gate's and the
features' test files stay with the agents that own them. Synthetic data, or
committed docs and reports; never the database.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re

import numpy as np
import pandas as pd

from valwr.inmatch import gate as G

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _main_tests():
    # By file path: `from test... import` is refused elsewhere in the suite.
    spec = importlib.util.spec_from_file_location(
        "inmatch_gate_tests", pathlib.Path(__file__).with_name("test_inmatch_gate.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _small():
    return _main_tests().synth(seed=1, per_day={"train": 6, "val": 6, "test": 2})


# --- P6: the stored tier is the rank entering the match ---------------------

def test_the_pre_match_tier_assumption_is_recorded_with_its_measurement():
    """v1 reads match_players.tier on the target row as the rank the player
    brought INTO the match. That is a property of the crawled data, so no
    fixture can test it; what can be held in place is the measurement that
    justifies it -- the query and both correlations -- next to the claim.
    Deleting or hedging the evidence turns this red."""
    doc = (ROOT / "docs" / "MODELING.md").read_text(encoding="utf-8")
    flat = re.sub(r"\s+", " ", doc)
    assert "Is the stored tier the rank entering the match" in flat
    assert "LAG(mp.tier) OVER (PARTITION BY mp.puuid ORDER BY mp.started_at)" in flat
    assert "r = 0.158 with the previous match's result" in flat
    assert "r = -0.007 with the current one's" in flat
    assert "is the rank *entering* the match" in flat


# --- IG2a: the started line is on disk before anything can go wrong ---------

def test_a_started_line_is_written_first_and_an_unfinished_run_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "LEDGER", tmp_path / "ledger.jsonl")
    tok = G.start_run(["--kind", "match"], "match")
    lines = [json.loads(x) for x in G.LEDGER.read_text(encoding="utf-8").splitlines()]
    assert [(e["event"], e["run_id"]) for e in lines] == [("started", tok.run_id)]
    assert [u["run_id"] for u in G.unfinished_runs("match")] == [tok.run_id]
    assert G.start_run(["--kind", "match"], "match").attempt == 2


# --- IG5: the round bucket floor is -2 SE, not -1 ---------------------------

def test_the_round_bucket_floor_is_two_standard_errors(monkeypatch):
    """A late-round bucket losing 1.5 SE passes the floor; 2.5 SE fails it.
    Drives judge's own comparison: the SE is stubbed so the bucket's gain sits
    at exactly the stated multiple. At -1 SE honest models failed 16-29%."""
    d = _small()
    prep = G.prepare("round", d)
    preds = pd.concat([prep.states[sp][["match_id", "round_no", "t_ms"]]
                       .assign(p=prep.base[sp]) for sp in ("val", "test")])
    preds.loc[(preds["t_ms"] > 90_000).to_numpy(), "p"] = 0.5
    cand = G.Candidate("round", "worse late", preds, train_match_ids=["x"], train_end=0)
    for ratio, want in ((1.5, True), (2.5, False)):
        def se(v, t, draws=0, seed=0, r=ratio):
            s = abs(float(np.mean(v))) / r
            return {"se": s, "se_day": s, "se_block": s, "n_days": 24, "span_days": 24}
        monkeypatch.setattr(G.mev, "cluster_mean_se", se)
        res = G.judge(cand, d, prepared=prep, report_draws=5)
        b = {r.name: r for r in res.requirements}["primary"].numbers["buckets"]["90s+"]
        assert b["gain"] < 0 and b["ok"] is want, (ratio, b)


# --- IG8: no np.isin on object arrays (7,600 s on real data) ----------------

def _forbid_object_isin(monkeypatch):
    real = np.isin

    def obj(x) -> bool:
        if isinstance(x, (set, frozenset)):
            x = list(x)
        return np.asarray(x).dtype.hasobject

    def guarded(element, test_elements, *a, **k):
        if obj(element) or obj(test_elements):
            raise AssertionError("np.isin called on an object array")
        return real(element, test_elements, *a, **k)

    monkeypatch.setattr(np, "isin", guarded)


def test_the_prepare_step_never_uses_np_isin_on_object_arrays(monkeypatch):
    """np.isin on object arrays compares every pair. A timing test would be
    slow and flaky; this one makes the slow path an error instead."""
    data = _small()
    _forbid_object_isin(monkeypatch)
    vals = np.array([f"m{i}" for i in range(0, 100, 3)], dtype=object)
    assert G._isin(vals, {f"m{i}" for i in range(50)}).tolist() == \
        [int(v[1:]) < 50 for v in vals]
    for kind in G.KINDS:
        assert len(G.prepare(kind, data).states["val"])


def test_a_whole_judgement_never_uses_np_isin_on_object_arrays(monkeypatch):
    """IG8b: the first real-data gate run hung for 80+ minutes in the same
    pairwise np.isin, past the prepare step. This runs a whole judgement --
    refit inputs, disguised re-runs, cuts, scoring -- with that path an
    error: a hit either raises or, where the gate catches it, shows in a
    requirement's detail."""
    data = _small()
    prep = G.prepare("round", data)
    preds = pd.concat([prep.states[sp][["match_id", "round_no", "t_ms"]]
                       .assign(p=prep.base[sp]) for sp in ("val", "test")])
    ids = sorted(set(G.bl._obj(prep.states["train"]["match_id"])))
    cand = G.Candidate("round", "baseline", preds, fit=lambda x, labels: None,
                       train_match_ids=ids, train_end=0)
    _forbid_object_isin(monkeypatch)
    res = G.judge(cand, data, prepared=prep, report_draws=5)
    assert res.requirements
    hit = [r.name for r in res.requirements if "np.isin" in str(r.detail)]
    assert not hit, f"np.isin on an object array inside {hit}"
    x, lab = G.training_inputs(data, "match", ids[:20])
    G.disguise(x, lab, seed=1)


# --- IG19: the round model's opening AUC is reported, not judged ------------

def test_a_round_models_opening_auc_is_reported_not_judged():
    """At the start of round 0 a round model's label is the pistol round's
    winner, not a pre-match quantity, so the match model's pre-match ceiling
    does not apply: rule 7's opening check is INFO for the round kind."""
    d = _small()
    prep = G.prepare("round", d)
    preds = pd.concat([prep.states[sp][["match_id", "round_no", "t_ms"]]
                       .assign(p=prep.base[sp]) for sp in ("val", "test")])
    cand = G.Candidate("round", "baseline", preds, train_match_ids=["x"], train_end=0)
    out = {r.name: r for r in G.judge(cand, d, prepared=prep, report_draws=5).requirements}
    assert out["opening"].status == "INFO", out["opening"].detail
    assert "pistol round" in out["opening"].detail


# --- L4: a mutation whose anchor has moved fails loudly ---------------------

def test_every_registered_mutation_anchor_occurs_exactly_once():
    """tools/mutate_ledger.py proves a guard by removing its fix. An anchor
    that no longer matches proves nothing, and used to surface only when
    someone next ran the tool. Every anchor must occur exactly once in its
    file, and every mutation must name a ledger entry (itself, or the entry
    it is grouped under in MEMBERS, whose guard must exist)."""
    spec = importlib.util.spec_from_file_location("mutate_ledger",
                                                  ROOT / "tools" / "mutate_ledger.py")
    mut = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mut)
    ids = {f["id"] for f in json.loads((ROOT / "reports" / "failure_ledger.json")
                                       .read_text(encoding="utf-8"))["failures"]}
    bad = []
    for fid, (entry, guard) in mut.MEMBERS.items():
        if fid not in mut.MUTATIONS:
            bad.append(f"{fid}: grouped under {entry} but not a registered mutation")
        if entry not in ids:
            bad.append(f"{fid}: grouped under {entry}, which is not a ledger entry")
        path, _, name = guard.partition("::")
        if not (ROOT / path).is_file() or f"def {name}(" not in (ROOT / path).read_text(
                encoding="utf-8"):
            bad.append(f"{fid}: guard {guard} does not exist")
    for fid, (rel, old, _new, _what) in mut.MUTATIONS.items():
        path = ROOT / rel
        if not path.is_file():
            bad.append(f"{fid}: {rel} does not exist")
            continue
        n = path.read_text(encoding="utf-8").count(old)   # newlines normalised
        if n != 1:
            bad.append(f"{fid}: anchor found {n} times in {rel}")
        if fid not in ids and fid not in mut.MEMBERS:
            bad.append(f"{fid}: no ledger entry")
    assert not bad, "\n".join(bad)


# --- LV3: the live replay assesses the model it is told to ------------------

def test_the_live_replay_has_no_default_model(capsys):
    """tools/backtest_live.py used to load the shipped model whatever was
    being assessed. --model is required: with no arguments it stops at the
    parser, naming --model, before reading any model or database."""
    import pytest
    spec = importlib.util.spec_from_file_location(
        "backtest_live_review", ROOT / "tools" / "backtest_live.py")
    bt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bt)
    with pytest.raises(SystemExit) as e:
        bt.main([])
    assert e.value.code == 2
    assert "--model" in capsys.readouterr().err


# --- LV2: the retracted live-cost claim stays corrected ---------------------

def test_the_retracted_live_cost_figure_is_kept_corrected():
    """The claim that the live path costs 0.005 log loss, "five times the rank
    model's edge", came from 2,000 matches (block SE 0.0053) and an
    unfaithful replay. docs/LIVE-SKEW.md keeps the correction."""
    doc = re.sub(r"\s+", " ", (ROOT / "docs" / "LIVE-SKEW.md").read_text(encoding="utf-8"))
    assert 'The earlier "0.005" was large partly by chance.' in doc
    assert "block-bootstrap SE is 0.0053" in doc
    assert "On all 32,649 coverage-≥5 matches the same path costs +0.0020." in doc


# --- LV1: the lobby fallback ships on --------------------------------------

def test_the_live_path_fills_never_seen_players_by_default(tmp_path):
    """The live call passes no fallback argument, so what ships is
    LOBBY_FALLBACK's default. It was switched on after the validation replay
    (docs/LIVE-SKEW.md); the other tests set it explicitly either way."""
    spec = importlib.util.spec_from_file_location(
        "live_fallback_tests", pathlib.Path(__file__).with_name("test_live_fallback.py"))
    lf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lf)
    conn, ts, ids = lf._target_lobby(tmp_path)
    rows = {x["puuid"]: x for x in lf.LP._roster_rows(lf._live(ids), conn, ts)}
    assert rows["b3"]["tier"] == 12 and rows["r2"]["tier"] == 21


# --- PR3: a stale test-set size is caught after the test set is swapped -----

def test_an_explicit_stale_size_is_caught_after_the_test_set_grows(tmp_path, monkeypatch):
    """The audit's 10% window around the current test-set size applies only
    to the loose wordings. The ones that cannot mean a subset are flagged
    whatever the new size, so a test set that grew from about 10,000 to 38,256
    matches does not hide an old "10,316-match test set"."""
    spec = importlib.util.spec_from_file_location("audit_review", ROOT / "tools" / "audit.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    (tmp_path / "reports").mkdir()
    (tmp_path / "docs").mkdir()
    row = {"name": "logistic regression", "n": 38_256, "auc": 0.5590,
           "accuracy": 0.5419, "log_loss": 0.68779, "ece": 0.00845}
    (tmp_path / "reports" / "results.json").write_text(json.dumps(
        {"n_train": 66_999, "n_val": 32_587, "n_test": 38_256,
         "shipped": "logistic regression", "results": [row]}), "utf-8")
    sentences = ["Scored on the 10,316-match test set.",
                 "The held-out test set of **10,316 matches** stays untouched.",
                 "Calibration on 10,316 matches is flat.",
                 "Held-out test set: 10,316 matches."]
    (tmp_path / "docs" / "A.md").write_text("\n\n".join(sentences) + "\n", "utf-8")
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    rep = audit.Report()
    audit.check_figures(rep)
    flagged = {int(p.split(": ")[0].rsplit(":", 1)[1]) for p in rep.problems
               if "10,316" in p}
    assert flagged == {1, 3, 5, 7}, rep.problems


# --- PR6: the retracted pre-match accuracy expectation stays corrected ------

def test_the_retracted_accuracy_expectation_is_kept_corrected():
    """Early on the owner was told 55-60% pre-match accuracy was plausible.
    The measured ceiling is 54-55%, and the rank model CONFIRMED on the locked
    confirmation set (holdout look 2) scored 53.8%. The ledger keeps that
    result, and no doc claims a 55-60% accuracy."""
    rows = [json.loads(x) for x in (ROOT / "reports" / "holdout_ledger.jsonl")
            .read_text(encoding="utf-8").splitlines() if x.strip()]
    look = [r for r in rows if r.get("kind") == "look" and r.get("look") == 2][-1]
    result = [r for r in rows if r.get("kind") == "result" and r.get("look") == 2][-1]
    assert look["candidate"]["sha256"].startswith("93bbf320")
    assert result["verdict"] == "CONFIRMED"
    acc = result["candidate"]["accuracy"]
    assert f"{acc * 100:.1f}" == "53.8" and acc < 0.55
    claim = re.compile(r"\b5[5-9](?:\.\d)?\s*%?\s*(?:-|–|to)\s*60\s*%")
    for doc in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        text = doc.read_text(encoding="utf-8")
        if doc.name == "FAILURES.md":
            # The ledger's own entry must quote the claim to retract it. Only
            # that entry's rows are exempt; the rest of the file is not.
            text = "\n".join(x for x in text.splitlines()
                             if not x.startswith("| PR6 | retracted-claim |"))
        hits = claim.findall(text)
        assert not hits, f"{doc.name} claims {hits}"
