"""tools/promote_model.py: the one sanctioned way to replace the shipped model.

Every test runs on temporary directories with explicit paths; nothing here can
reach models/ or reports/.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib

import joblib
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _tool():
    spec = importlib.util.spec_from_file_location(
        "promote_model", ROOT / "tools" / "promote_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _tool()


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _bundle(columns=None) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from valwr.features import build as fb

    cols = columns or fb.feature_set_columns("v1")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, len(cols)))
    y = (X[:, 0] > 0).astype(int)
    est = make_pipeline(StandardScaler(with_mean=False),
                        LogisticRegression(fit_intercept=False)).fit(X, y)
    return {"best": "logistic regression", "estimators": {"logistic": est},
            "columns": list(cols), "norms": {},
            "prior_rate": 0.5, "roles": {}, "feature_set": "v1",
            "norms_as_of": 1_000, "epoch": 1,
            "boundaries": {"train_end": 1_000, "val_end": 2_000},
            "metrics": {"logistic regression": {"n": 7, "auc": 0.55,
                                                "log_loss": 0.69}}}


@pytest.fixture
def env(tmp_path):
    src_dir = tmp_path / "trial"
    src_dir.mkdir()
    source = src_dir / "model.joblib"
    joblib.dump(_bundle(), source)
    sha = _sha(source.read_bytes())

    models = tmp_path / "models"
    models.mkdir()
    (models / "model.joblib").write_bytes(b"the old shipped bytes")
    (models / "role_index.json").write_text('{"as_of": 1, "n": 2}')
    reports = tmp_path / "reports"
    reports.mkdir()
    man = reports / "model_manifest.json"
    man.write_text(json.dumps({
        "artifacts": {"model.joblib": {"sha256": _sha(b"the old shipped bytes")},
                      "role_index.json": {"sha256": "abc", "as_of": 1}},
        "built": {"by": "tools/rebuild.py", "commit": "deadbeef"}}))
    holdout = reports / "holdout_ledger.jsonl"
    gate = reports / "gate_ledger.jsonl"
    holdout.write_text("\n".join(json.dumps(r) for r in [
        {"kind": "look", "look": 2, "look_id": "L2", "candidate": {"sha256": sha},
         "incumbent": {"sha256": _sha(b"the old shipped bytes")}},
        {"kind": "result", "look": 2, "verdict": "CONFIRMED", "set": "confirmation",
         "confirm_rule": "gain-over-2se",
         "candidate": {"n": 9, "auc": 0.553, "log_loss": 0.689, "accuracy": 0.538},
         "incumbent": {"n": 9, "auc": 0.546, "log_loss": 0.690, "accuracy": 0.530}},
    ]) + "\n")
    gate.write_text(json.dumps({"candidate_sha256": sha, "verdict": "PASS",
                                "incumbent_sha256": _sha(b"the old shipped bytes"),
                                "timestamp": "t"}) + "\n")
    return {"tmp": tmp_path, "source": source, "sha": sha, "models": models,
            "manifest": man, "holdout": holdout, "gate": gate,
            "backup": tmp_path / "backup"}


def _run(env, **over):
    kw = dict(source=env["source"], want_sha=env["sha"], confirmed_by=2,
              models=env["models"], manifest_path=env["manifest"],
              backup_dir=env["backup"], holdout_ledger=env["holdout"],
              gate_ledger=env["gate"], today="2026-12-19", log=lambda *a: None)
    kw.update(over)
    return P.promote(**kw)


def _untouched(env):
    assert (env["models"] / "model.joblib").read_bytes() == b"the old shipped bytes"
    assert json.loads(env["manifest"].read_text())["built"]["by"] == "tools/rebuild.py"


def test_promotes_the_confirmed_bytes_backs_up_and_rewrites_the_manifest(env):
    old_manifest = env["manifest"].read_bytes()
    _run(env)
    installed = env["models"] / "model.joblib"
    assert _sha(installed.read_bytes()) == env["sha"]
    assert installed.read_bytes() == env["source"].read_bytes()
    assert (env["backup"] / "model.joblib").read_bytes() == b"the old shipped bytes"
    assert (env["backup"] / "model_manifest.json").read_bytes() == old_manifest
    assert not list(env["models"].glob("*.promoting"))

    m = json.loads(env["manifest"].read_text())
    entry = m["artifacts"]["model.joblib"]
    assert entry["sha256"] == env["sha"]
    assert entry["feature_set"] == "v1" and entry["norms_as_of"] == 1_000
    assert entry["confirmation"]["verdict"] == "CONFIRMED"
    assert entry["confirmation"]["look"] == 2
    assert m["artifacts"]["role_index.json"] == {"sha256": "abc", "as_of": 1}
    built = m["built"]
    assert built["by"] == "tools/promote_model.py"
    assert built["promoted_on"] == "2026-12-19"
    assert built["confirmed_by"]["look_id"] == "L2"
    assert built["replaced_sha256"] == _sha(b"the old shipped bytes")
    # the previous build is kept, labelled as the build of the indexes only
    assert built["indexes_built"] == {"by": "tools/rebuild.py", "commit": "deadbeef"}


def test_refuses_bytes_other_than_the_confirmed_sha(env):
    with pytest.raises(P.Refused, match="not the confirmed"):
        _run(env, want_sha="0" * 64)
    _untouched(env)
    assert not env["backup"].exists()


def test_refuses_without_a_confirmed_holdout_result(env):
    rows = [json.loads(x) for x in env["holdout"].read_text().splitlines()]
    rows[1]["verdict"] = "NOT CONFIRMED"
    env["holdout"].write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    with pytest.raises(P.Refused, match="no CONFIRMED"):
        _run(env)
    _untouched(env)


def test_refuses_a_look_that_scored_other_bytes(env):
    with pytest.raises(P.Refused, match="no look 3"):
        _run(env, confirmed_by=3)
    rows = [json.loads(x) for x in env["holdout"].read_text().splitlines()]
    rows[0]["candidate"]["sha256"] = "f" * 64
    env["holdout"].write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    with pytest.raises(P.Refused, match="scored"):
        _run(env)
    _untouched(env)


def test_refuses_without_a_gate_pass(env):
    env["gate"].write_text(json.dumps({"candidate_sha256": env["sha"],
                                       "verdict": "FAIL"}) + "\n")
    with pytest.raises(P.Refused, match="not a PASS"):
        _run(env)
    _untouched(env)


def test_refuses_a_bundle_with_a_column_the_live_path_never_builds(env):
    from valwr.features import build as fb
    cols = fb.feature_set_columns("v1")
    joblib.dump(_bundle(cols[:-1] + ["d_not_a_feature"]), env["source"])
    sha = _sha(env["source"].read_bytes())
    for led in (env["holdout"], env["gate"]):
        led.write_text(led.read_text().replace(env["sha"], sha))
    with pytest.raises(P.Refused, match="not emitted"):
        _run(env, want_sha=sha)
    _untouched(env)


def test_never_overwrites_a_backup_holding_other_bytes(env):
    env["backup"].mkdir()
    (env["backup"] / "model.joblib").write_bytes(b"an older backup")
    with pytest.raises(P.Refused, match="different bytes"):
        _run(env)
    _untouched(env)
    assert (env["backup"] / "model.joblib").read_bytes() == b"an older backup"


def test_refuses_results_that_are_not_this_bundles(env):
    other = env["tmp"] / "results.json"
    other.write_text(json.dumps({"shipped": "logistic regression", "n_test": 99}))
    dest = env["tmp"] / "reports" / "results.json"
    with pytest.raises(P.Refused, match="not this bundle's results"):
        _run(env, results=other, results_dest=dest)
    _untouched(env)
    cols = len(_bundle()["columns"])

    def results(auc, n_features=cols):
        other.write_text(json.dumps({
            "shipped": "logistic regression", "n_test": 7, "n_features": n_features,
            "results": [{"name": "logistic regression", "auc": auc, "log_loss": 0.69}]}))
    for wrong in ({"auc": 0.99}, {"auc": 0.55, "n_features": 999}):   # another candidate's
        results(**wrong)
        with pytest.raises(P.Refused, match="not this bundle's results"):
            _run(env, results=other, results_dest=dest)
        _untouched(env)
    results(0.55)
    _run(env, results=other, results_dest=dest)
    assert json.loads(dest.read_text())["n_test"] == 7


def test_dry_run_changes_nothing(env):
    _run(env, dry_run=True)
    _untouched(env)
    assert not env["backup"].exists()


# --- `python -m valwr.model.manifest` on a promotion's manifest --------------

def _manifest_main(env, monkeypatch, argv):
    from valwr.model import manifest as M
    monkeypatch.setattr(M, "PATH", env["manifest"])
    monkeypatch.setenv("MODELS_PATH", str(env["models"]))
    return M.main(argv)


def test_manifest_cli_keeps_the_promotion_record(env, monkeypatch):
    _run(env)
    before = json.loads(env["manifest"].read_text())
    assert _manifest_main(env, monkeypatch, []) == 0
    after = json.loads(env["manifest"].read_text())
    assert after["artifacts"]["model.joblib"]["confirmation"] == \
        before["artifacts"]["model.joblib"]["confirmation"]
    assert after["artifacts"]["model.joblib"]["feature_set"] == "v1"
    assert after["built"]["by"] == "tools/promote_model.py"
    assert after["built"]["confirmed_by"] == before["built"]["confirmed_by"]


def test_manifest_cli_records_a_refitted_index_and_keeps_the_rest(env, monkeypatch):
    _run(env)
    (env["models"] / "role_index.json").write_text('{"as_of": 1000, "n": 5}')
    assert _manifest_main(env, monkeypatch, ["--note", "refit by hand"]) == 0
    m = json.loads(env["manifest"].read_text())
    assert m["artifacts"]["role_index.json"]["as_of"] == 1000
    assert "confirmation" in m["artifacts"]["model.joblib"]
    ib = m["built"]["indexes_built"]
    assert ib["artifacts"] == ["role_index.json"] and ib["note"] == "refit by hand"
    assert ib["previous"]["by"] == "tools/rebuild.py"      # the build it replaced
    assert m["built"]["promoted_on"] == "2026-12-19"


def test_manifest_cli_refuses_when_the_promoted_model_was_replaced(env, monkeypatch):
    _run(env)
    joblib.dump(_bundle(), env["models"] / "model.joblib", compress=3)  # other bytes
    before = env["manifest"].read_bytes()
    assert _manifest_main(env, monkeypatch, []) == 2
    assert env["manifest"].read_bytes() == before
    # --force is the explicit way to drop the record
    assert _manifest_main(env, monkeypatch, ["--force"]) == 0
    assert not (json.loads(env["manifest"].read_text())["built"].get("by"))


# --- --status: which model the dashboard will load ------------------------

def test_status_reports_the_installed_model_and_agreement(env):
    _run(env)
    (env["models"] / "role_index.json").write_text('{"as_of": 1000, "n": 5}')
    (env["models"] / "perf_index.json").write_text(
        '{"as_of": 1000, "n": 5, "top1_rate": 0.29}')
    from valwr.model import manifest as M
    M.dump(P_redescribe(env), env["manifest"])
    s = P.status(env["models"], env["manifest"], log=lambda *a: None)
    assert s["ok"], s["problems"]
    assert s["sha256"] == env["sha"] and s["feature_set"] == "v1"
    assert s["features"] == len(joblib.load(env["source"])["columns"])
    assert s["norms_as_of"] == 1_000
    assert s["indexes"]["perf_index.json"] == {"as_of": 1000, "matches_norms": True,
                                               "top1_rate": 0.29}


def P_redescribe(env):
    from valwr.model import manifest as M
    return M.redescribe(env["models"], json.loads(env["manifest"].read_text()))


def test_status_flags_an_index_older_than_the_norms_and_a_foreign_model(env):
    _run(env)
    (env["models"] / "role_index.json").write_text('{"as_of": 999, "n": 5}')
    s = P.status(env["models"], env["manifest"], log=lambda *a: None)
    assert not s["ok"]
    assert any("before the model's norms" in p for p in s["problems"])
    (env["models"] / "model.joblib").write_bytes(b"not the promoted model")
    with pytest.raises((KeyError, IndexError, ValueError, EOFError)):  # not a bundle
        P.status(env["models"], env["manifest"], log=lambda *a: None)
    joblib.dump(_bundle(), env["models"] / "model.joblib", compress=3)
    s = P.status(env["models"], env["manifest"], log=lambda *a: None)
    assert any("not the one the manifest describes" in p for p in s["problems"])


def test_status_cli_needs_no_promotion_arguments_and_changes_nothing(env):
    _run(env)
    before = {p.name: p.read_bytes() for p in env["models"].iterdir()}
    code = P.main(["--status", "--models-dir", str(env["models"]),
                   "--manifest", str(env["manifest"])])
    assert code == 1            # role_index as_of 1 predates the norms
    assert {p.name: p.read_bytes() for p in env["models"].iterdir()} == before
    with pytest.raises(SystemExit):
        P.main(["--models-dir", str(env["models"])])      # a promotion, half-asked


def test_refuses_evidence_about_a_model_that_is_not_the_installed_one(env):
    (env["models"] / "model.joblib").write_bytes(b"promoted since")
    with pytest.raises(P.Refused, match="--replaces"):
        _run(env)
    _run(env, replaces=_sha(b"promoted since"))
    built = json.loads(env["manifest"].read_text())["built"]
    assert built["replaces_on_purpose"] == built["replaced_sha256"] == _sha(b"promoted since")


def test_a_later_gate_fail_outranks_an_earlier_pass(env):
    with open(env["gate"], "a") as f:
        f.write(json.dumps({"candidate_sha256": env["sha"], "verdict": "FAIL"}) + "\n")
    with pytest.raises(P.Refused, match="not a PASS"):
        _run(env)
    _untouched(env)


def test_a_promotion_stopped_after_the_install_can_be_finished(env, monkeypatch):
    def stop(*a):
        raise KeyboardInterrupt
    with monkeypatch.context() as m:
        m.setattr(P, "manifest_entry", stop)
        with pytest.raises(KeyboardInterrupt):
            _run(env)
    assert _sha((env["models"] / "model.joblib").read_bytes()) == env["sha"]
    _run(env)
    built = json.loads(env["manifest"].read_text())["built"]
    assert built["by"] == "tools/promote_model.py"
    assert built["replaced_sha256"] == _sha(b"the old shipped bytes")
    assert (env["backup"] / "model.joblib").read_bytes() == b"the old shipped bytes"


def test_a_plain_retrain_may_not_replace_a_promoted_model(env, monkeypatch, capsys):
    from valwr.model import manifest as M, train
    assert M.replacing_promoted(env["models"], env["manifest"]) is None    # not promoted
    _run(env)
    before = (env["models"] / "model.joblib").read_bytes()
    monkeypatch.setattr(M, "PATH", env["manifest"])
    monkeypatch.setenv("MODELS_PATH", str(env["models"]))
    monkeypatch.setenv("DATABASE_PATH", str(env["tmp"] / "none.db"))
    assert train.main(["--rebuild"]) == 2
    spec = importlib.util.spec_from_file_location("rebuild", ROOT / "tools" / "rebuild.py")
    rebuild = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rebuild)
    ran = []
    assert rebuild.run(env["models"], env["tmp"] / "none.db", manifest_path=env["manifest"],
                       runner=lambda cmd, cwd=None: ran.append(cmd)) == 2
    assert not ran and "REFUSED" in capsys.readouterr().out
    assert (env["models"] / "model.joblib").read_bytes() == before


def test_repeating_a_finished_promotion_changes_nothing(env):
    _run(env)
    before = env["manifest"].read_bytes()
    with pytest.raises(P.Refused, match="already this promoted model"):
        _run(env, today="2027-01-01")
    assert env["manifest"].read_bytes() == before


def test_a_first_promotion_stopped_half_way_blocks_a_retrain_and_can_be_finished(
        env, monkeypatch):
    from valwr.model import manifest as M
    (env["models"] / "model.joblib").unlink()
    env["manifest"].unlink()

    def stop(*a):
        raise KeyboardInterrupt
    with monkeypatch.context() as m:
        m.setattr(P, "manifest_entry", stop)
        with pytest.raises(KeyboardInterrupt):
            _run(env)
    assert "interrupted" in M.replacing_promoted(env["models"], env["manifest"])
    _run(env)
    built = json.loads(env["manifest"].read_text())["built"]
    assert built["replaced_sha256"] is None
    assert not (env["models"] / M.PROMOTING).exists()
