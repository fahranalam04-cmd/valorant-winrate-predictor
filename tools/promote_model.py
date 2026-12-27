"""Promote a confirmed model bundle to the live model. Nothing is trained.

    python tools/promote_model.py \
        --source D:/valwr/models-epoch1/cand-rank/model.joblib \
        --sha256 93bbf320... --confirmed-by 2 \
        --backup-dir D:/valwr/models-backup/2026-12-19-pre-rank \
        [--results D:/valwr/models-epoch1/cand-rank/reports/results.json] \
        [--dry-run]

    python tools/promote_model.py --status    # which model the dashboard loads

The guards on models/model.joblib (train.py's trial_models_refusal and the
tests beside it) exist so that a TRIAL run cannot replace the shipped model.
This is the other side of that: the one sanctioned way to replace it on
purpose, and only with the exact bytes that were confirmed. It refuses unless

- the source file's sha256 is the one given on the command line;
- the holdout ledger has look `--confirmed-by` scoring a candidate with that
  sha256, and a CONFIRMED result for that look;
- the gate ledger's newest verdict for that sha256 is a PASS;
- both compared it with the model now installed (or --replaces names that model);
- the live path can serve the bundle: `serving.servable`, the inputs
  `predict.predict` reads, every column one `build_match` emits for its
  feature set (both the live path and serving read a missing column as 0.0
  without a word), and a finite probability.

Then it backs up the current model and manifest (and results.json when
`--results` is given), refusing to overwrite a backup with other bytes;
installs the bundle through a temporary file and an atomic replace, checking
the installed sha256; and rewrites reports/model_manifest.json to say what was
promoted, from where, and on what evidence. Every path can be given, so tests
run on temporary directories and never reach the real ones.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REPORTS = ROOT / "reports"
BUNDLE_KEYS = ("best", "estimators", "columns", "norms", "prior_rate", "roles",
               "feature_set", "norms_as_of")


class Refused(Exception):
    """A promotion that may not go ahead, and why."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise Refused(f"{path} does not exist")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def holdout_evidence(ledger: Path, look: int, want_sha: str) -> dict:
    """The look and its CONFIRMED result, or Refused."""
    rows = _jsonl(ledger)
    looks = [r for r in rows if r.get("kind") == "look" and r.get("look") == look]
    if not looks:
        raise Refused(f"the holdout ledger has no look {look}")
    rec = looks[-1]
    got = (rec.get("candidate") or {}).get("sha256") or rec.get("model_sha256")
    if got != want_sha:
        raise Refused(f"holdout look {look} scored {got}, not {want_sha}")
    results = [r for r in rows if r.get("kind") == "result" and r.get("look") == look]
    if not results or results[-1].get("verdict") != "CONFIRMED":
        raise Refused(f"holdout look {look} has no CONFIRMED result "
                      f"({results[-1].get('verdict') if results else 'none recorded'})")
    return {"look": rec, "result": results[-1]}


def gate_evidence(ledger: Path, want_sha: str) -> dict:
    passed = [r for r in _jsonl(ledger)
              if r.get("candidate_sha256") == want_sha
              and r.get("verdict") in ("PASS", "FAIL")]
    if not passed or passed[-1]["verdict"] != "PASS":
        raise Refused(f"the gate ledger's newest verdict for {want_sha} is not a PASS")
    return passed[-1]


def check_replaces(installed: str | None, evidence: dict, replaces: str | None) -> None:
    """Refused unless the gate and the holdout compared the candidate with the
    model being replaced, or `replaces` names that model on purpose."""
    judged = {(evidence["holdout"]["look"].get("incumbent") or {}).get("sha256"),
              evidence["gate"].get("incumbent_sha256")}
    if installed is None or judged == {installed} or replaces == installed:
        return
    raise Refused(f"the evidence compared this candidate with {sorted(map(str, judged))}, but "
                  f"the installed model is {installed}. If that is intended, pass "
                  f"--replaces {installed}; the manifest records it")


def check_servable(bundle: dict) -> None:
    """Refused unless the live path would serve this bundle as trained."""
    import numpy as np
    import pandas as pd

    from valwr.features import build as fb
    from valwr.model import serving

    missing = [k for k in BUNDLE_KEYS if k not in bundle]
    if missing:
        raise Refused(f"bundle lacks {missing}, which the live path reads")
    if not serving.servable(bundle["best"], bundle["estimators"]):
        raise Refused(f"bundle ships {bundle['best']!r} but cannot serve it")
    emitted = set(fb.feature_set_columns(bundle["feature_set"]))
    unknown = [c for c in bundle["columns"] if c not in emitted]
    if unknown:
        raise Refused(f"{len(unknown)} bundle columns are not emitted for feature "
                      f"set {bundle['feature_set']!r} (the live path would send "
                      f"0.0): {unknown[:5]}")
    p = serving.probabilities(
        bundle, pd.DataFrame([[0.0] * len(bundle["columns"])],
                             columns=bundle["columns"]))
    if not np.all(np.isfinite(p)):
        raise Refused("bundle returns a non-finite probability")


def back_up(src: Path, dest_dir: Path) -> dict | None:
    """Copy `src` into `dest_dir`, verified; never overwrite other bytes."""
    if not src.exists():
        return None
    dest = dest_dir / src.name
    want = sha256(src)
    if dest.exists():
        if sha256(dest) != want:
            raise Refused(f"{dest} already holds different bytes; not overwritten")
    else:
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        if sha256(dest) != want:
            raise Refused(f"backup {dest} does not match {src}")
    return {"path": str(dest), "sha256": want}


def install(src: Path, dest: Path, want_sha: str) -> None:
    """Copy through a temporary file in the target directory, then replace."""
    tmp = dest.with_name(dest.name + ".promoting")
    shutil.copyfile(src, tmp)
    if sha256(tmp) != want_sha:
        tmp.unlink()
        raise Refused(f"copy of {src} does not match {want_sha}; nothing installed")
    os.replace(tmp, dest)
    if sha256(dest) != want_sha:
        raise Refused(f"installed {dest} does not match {want_sha}")


def manifest_entry(models: Path, bundle: dict, evidence: dict) -> dict:
    from valwr.model import manifest
    path = models / "model.joblib"
    res = evidence["holdout"]["result"]
    cand, inc = res.get("candidate") or {}, res.get("incumbent") or {}
    keep = ("n", "n_days", "log_loss", "auc", "accuracy", "ece")
    return {
        **manifest.fingerprint(path), **manifest.facts(path),
        "feature_set": bundle.get("feature_set"),
        "epoch": bundle.get("epoch"),
        "train_end": (bundle.get("boundaries") or {}).get("train_end"),
        "confirmation": {
            "set": res.get("set"), "look": res.get("look"),
            "rule": res.get("confirm_rule"), "verdict": res.get("verdict"),
            "reason": res.get("verdict_reason"),
            "candidate": {k: manifest._number(cand[k]) for k in keep if k in cand},
            "incumbent": {k: manifest._number(inc[k]) for k in keep if k in inc},
            "incumbent_sha256": (evidence["holdout"]["look"].get("incumbent")
                                 or {}).get("sha256"),
        },
    }


def promote(*, source: Path, want_sha: str, confirmed_by: int, models: Path,
            manifest_path: Path, backup_dir: Path, holdout_ledger: Path,
            gate_ledger: Path, results: Path | None = None,
            results_dest: Path | None = None, today: str | None = None,
            replaces: str | None = None, dry_run: bool = False, log=print) -> dict:
    import joblib

    from valwr.model import manifest

    want_sha = want_sha.lower()
    if not source.exists():
        raise Refused(f"{source} does not exist")
    got = sha256(source)
    if got != want_sha:
        raise Refused(f"{source} has sha256 {got}, not the confirmed {want_sha}")
    log(f"  source sha256 verified: {got}")
    evidence = {"holdout": holdout_evidence(holdout_ledger, confirmed_by, want_sha),
                "gate": gate_evidence(gate_ledger, want_sha)}
    log(f"  holdout look {confirmed_by}: CONFIRMED; gate: PASS "
        f"({evidence['gate'].get('timestamp')})")
    bundle = joblib.load(source)
    check_servable(bundle)
    log(f"  servable: {bundle['best']}, {len(bundle['columns'])} columns, "
        f"feature set {bundle['feature_set']}, norms {bundle['norms_as_of']}")

    if results is not None:
        r = json.loads(results.read_text(encoding="utf-8"))
        tested = ((bundle.get("metrics") or {}).get(bundle["best"]) or {}).get("n")
        row = next((x for x in r.get("results") or [] if x.get("name") == bundle["best"]), {})
        own = (bundle.get("metrics") or {}).get(bundle["best"]) or {}
        same = all(row.get(k) is not None and own.get(k) is not None
                   and abs(row[k] - own[k]) < 1e-9 for k in ("log_loss", "auc"))
        if (r.get("shipped") != bundle["best"] or r.get("n_test") != tested
                or r.get("n_features") != len(bundle["columns"]) or not same):
            raise Refused(f"{results} is not this bundle's results "
                          f"(ships {r.get('shipped')!r} on {r.get('n_test')}; "
                          f"bundle {bundle['best']!r} on {tested})")
        if results_dest is None:
            raise Refused("--results needs a destination")

    target = models / "model.joblib"
    held = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    described = ((held.get("artifacts") or {}).get("model.joblib") or {}).get("sha256")
    # Installed under a manifest that says otherwise: a promotion stopped
    # between the install and the manifest. Finish it from its own backup.
    resumed = target.exists() and sha256(target) == want_sha
    if resumed and described == want_sha:
        raise Refused(f"{target} is already this promoted model; nothing to do")
    if resumed:
        log(f"  {target} already holds these bytes; finishing that promotion")
        kept = backup_dir / target.name
        before = sha256(kept) if kept.exists() else None
    else:
        before = sha256(target) if target.exists() else None
    if resumed and before is None and described is not None:
        raise Refused(f"{target} already holds these bytes, the manifest describes another "
                      f"model, and {backup_dir} has no backup of it; give the first try's "
                      f"--backup-dir")
    check_replaces(before, evidence, replaces)
    if dry_run:
        log("  dry run: nothing backed up, installed or written")
        return {"dry_run": True, "evidence": evidence}

    def keep(src):
        kept = backup_dir / src.name
        if resumed and kept.exists():           # the first try's copy is the old one
            return {"path": str(kept), "sha256": sha256(kept)}
        if resumed and src == target:           # there was no model before
            return None
        return back_up(src, backup_dir)
    backups = {"model.joblib": keep(target), "model_manifest.json": keep(manifest_path)}
    if results is not None:
        backups["results.json"] = keep(results_dest)
    log(f"  backed up to {backup_dir}")

    models.mkdir(parents=True, exist_ok=True)
    marker = models / manifest.PROMOTING        # until the manifest agrees
    marker.write_text(want_sha)
    install(source, target, want_sha)
    log(f"  installed {target} (sha256 {want_sha})")
    if results is not None:
        tmp = results_dest.with_name(results_dest.name + ".promoting")
        shutil.copyfile(results, tmp)
        os.replace(tmp, results_dest)
        log(f"  installed {results_dest}")

    old = {}
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
    arts = dict(old.get("artifacts") or {})
    arts["model.joblib"] = manifest_entry(models, bundle, evidence)
    look, gate = evidence["holdout"]["look"], evidence["gate"]
    previous = old.get("built")
    built = {
        "by": "tools/promote_model.py",
        "at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "promoted_on": today or dt.date.today().isoformat(),
        "note": (f"model.joblib promoted, not retrained: the exact bytes of "
                 f"{source.as_posix()}, trained through TRAIN_END "
                 f"{(bundle.get('boundaries') or {}).get('train_end')} on feature "
                 f"set {bundle.get('feature_set')}. role_index.json and "
                 f"perf_index.json were not touched; 'indexes_built' is the "
                 f"build that made them."),
        "source": source.as_posix(),
        "confirmed_by": {"ledger": holdout_ledger.name, "look": confirmed_by,
                         "look_id": look.get("look_id"),
                         "timestamp": look.get("timestamp"),
                         "git_commit": look.get("git_commit")},
        "gate": {"ledger": gate_ledger.name, "verdict": gate.get("verdict"),
                 "timestamp": gate.get("timestamp"),
                 "commit": gate.get("commit"),
                 "incumbent_sha256": gate.get("incumbent_sha256")},
        "backup": {k: v for k, v in backups.items() if v},
        **({"replaces_on_purpose": replaces} if replaces else {}),
        "replaced_sha256": (backups["model.joblib"] or {}).get("sha256"),
        "indexes_built": previous,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_name(manifest_path.name + ".promoting")
    tmp.write_text(
        json.dumps({"artifacts": arts, "built": built}, indent=2, sort_keys=True)
        + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, manifest_path)
    marker.unlink()
    log(f"  wrote {manifest_path}")
    return {"dry_run": False, "evidence": evidence, "backups": backups}


def _date(ts) -> str:
    if not ts:
        return "?"
    return dt.datetime.fromtimestamp(int(ts), dt.timezone.utc).strftime("%Y-%m-%d")


def status(models: Path, manifest_path: Path, log=print) -> dict:
    """Which model the dashboard will load, without starting it.

    Reads the files only: the bundle the live path loads
    (`<models>/model.joblib`), the manifest, and the two index files. Opens no
    database and talks to nothing. `ok` is False when the installed bundle is
    not the one the manifest describes, any described file differs on disk, or
    an index was fitted before the model's norms."""
    import joblib

    from valwr.model import manifest

    out = {"ok": True, "problems": []}

    def problem(text):
        out["ok"] = False
        out["problems"].append(text)

    target = models / "model.joblib"
    log(f"  model the dashboard loads: {target}")
    if not target.exists():
        problem(f"no model at {target}")
        for p in out["problems"]:
            log(f"  PROBLEM: {p}")
        return out
    sha = sha256(target)
    b = joblib.load(target)
    norms = b.get("norms_as_of")
    out.update(sha256=sha, model=b.get("best"), features=len(b.get("columns") or ()),
               feature_set=b.get("feature_set", "v1"), norms_as_of=norms)
    log(f"    sha256       {sha}")
    log(f"    model        {out['model']}, {out['features']} features, feature set "
        f"{out['feature_set']}")
    log(f"    norms as of  {norms} ({_date(norms)})")

    held = manifest.load(manifest_path) if manifest_path.exists() else None
    if held is None:
        problem(f"no manifest at {manifest_path}")
    else:
        want = ((held.get("artifacts") or {}).get("model.joblib") or {}).get("sha256")
        log(f"  manifest     {'agrees' if want == sha else 'DISAGREES'} "
            f"({manifest_path.name} records {str(want)[:12]})")
        if want != sha:
            problem("the installed model is not the one the manifest describes")
        off = [n for n in manifest.mismatches(models, held) if n != "model.joblib"]
        if off:
            problem(f"{', '.join(off)} differ from the manifest")
        built = held.get("built") or {}
        if built.get("by") == manifest.PROMOTED_BY:
            c = built.get("confirmed_by") or {}
            log(f"  promoted     {built.get('promoted_on')} from {built.get('source')}; "
                f"confirmed by holdout look {c.get('look')}")
        else:
            log(f"  built by     {built.get('by')}")

    out["indexes"] = {}
    for name in ("role_index.json", "perf_index.json"):
        path = models / name
        if not path.exists():
            log(f"  {name:<16} absent")
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        as_of, rate = d.get("as_of"), d.get("top1_rate")
        fits = bool(norms and as_of and as_of >= norms)
        out["indexes"][name] = {"as_of": as_of, "matches_norms": fits,
                                "top1_rate": rate}
        log(f"  {name:<16} fitted as of {as_of} ({_date(as_of)}): "
            f"{'matches the model' if fits else 'BEFORE the model norms'}; "
            f"top1_rate {rate if rate is not None else 'unmeasured'}")
        if not fits:
            problem(f"{name} fitted at {as_of}, before the model's norms at {norms}")
    for p in out["problems"]:
        log(f"  PROBLEM: {p}")
    log(f"  status: {'OK' if out['ok'] else 'NOT OK'}")
    return out


def main(argv=None) -> int:
    from valwr import config
    from valwr.model import manifest

    ap = argparse.ArgumentParser(prog="promote_model")
    ap.add_argument("--status", action="store_true",
                    help="say which model the dashboard will load, and whether "
                         "the manifest and indexes agree; changes nothing")
    ap.add_argument("--source", type=Path)
    ap.add_argument("--sha256", help="the confirmed bundle's sha256")
    ap.add_argument("--confirmed-by", type=int,
                    help="the holdout ledger look number that CONFIRMED it")
    ap.add_argument("--backup-dir", type=Path)
    ap.add_argument("--models-dir", type=Path,
                    help="default: the configured models directory")
    ap.add_argument("--manifest", type=Path, default=manifest.PATH)
    ap.add_argument("--holdout-ledger", type=Path,
                    default=REPORTS / "holdout_ledger.jsonl")
    ap.add_argument("--gate-ledger", type=Path, default=REPORTS / "gate_ledger.jsonl")
    ap.add_argument("--results", type=Path,
                    help="this bundle's results.json, installed so the page's "
                         "track record describes the model it loads")
    ap.add_argument("--results-dest", type=Path, default=REPORTS / "results.json")
    ap.add_argument("--replaces", help="sha256 of the installed model, when it is not "
                                       "the one the gate and holdout compared against")
    ap.add_argument("--date", help="promotion date (default today)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    models = args.models_dir or config.load(require_key=False).models_path
    if args.status:
        return 0 if status(models, args.manifest)["ok"] else 1
    missing = [f"--{k.replace('_', '-')}" for k in
               ("source", "sha256", "confirmed_by", "backup_dir")
               if getattr(args, k) is None]
    if missing:
        ap.error(f"a promotion needs {', '.join(missing)} (or use --status)")
    try:
        promote(source=args.source, want_sha=args.sha256,
                confirmed_by=args.confirmed_by, models=models,
                manifest_path=args.manifest, backup_dir=args.backup_dir,
                holdout_ledger=args.holdout_ledger, gate_ledger=args.gate_ledger,
                results=args.results,
                results_dest=args.results_dest if args.results else None,
                today=args.date, replaces=args.replaces, dry_run=args.dry_run)
    except Refused as e:
        print(f"  REFUSED: {e}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
