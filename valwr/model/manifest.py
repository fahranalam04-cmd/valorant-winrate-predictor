"""Which models these are, written down where git can see it.

    python -m valwr.model.manifest      # describe the models on disk

`models/` is not committed -- it is built from a database nobody else has -- so
nothing in the repository said which model the documented numbers came from,
or noticed when the files on disk stopped being that model. A retrain that
refitted one index and not the other left the dashboard scoring players
against a reference older than its model, and every check passed.

reports/model_manifest.json holds a fingerprint of each file the dashboard
loads, the facts each one carries (when it was fitted, on how much, how well
it measured), and -- when tools/rebuild.py wrote it -- the commit, database
and library versions it was built from. tools/preflight.py warns when the
files on disk are not the ones it describes; tools/audit.py checks the
reports and the docs against it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PATH = ROOT / "reports" / "model_manifest.json"
# Everything the dashboard loads from models/, in the order it matters.
ARTIFACTS = ("model.joblib", "role_index.json", "perf_index.json")
TEST_METRICS = ("n", "log_loss", "auc", "accuracy", "brier", "ece")
NOT_RECORDED = {"by": None,
                "note": "described after the fact: how these files were "
                        "built was not recorded"}


def _number(v):
    if hasattr(v, "item"):                  # a numpy scalar, int or float
        v = v.item()
    return round(v, 6) if isinstance(v, float) else v


def fingerprint(path: Path) -> dict:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return {"sha256": h.hexdigest(), "bytes": path.stat().st_size}


def facts(path: Path) -> dict:
    """What a model file says about itself, in the terms the docs use."""
    if path.suffix == ".joblib":
        import joblib
        b = joblib.load(path)
        test = (b.get("metrics") or {}).get(b.get("best")) or {}
        return {"model": b.get("best"), "features": len(b.get("columns") or ()),
                "norms_as_of": b.get("norms_as_of"),
                "test": {k: _number(test[k]) for k in TEST_METRICS if k in test}}
    d = json.loads(path.read_text(encoding="utf-8"))
    return {k: _number(d.get(k)) for k in ("as_of", "n", "top1_rate")}


def describe(models: Path, built: dict | None = None) -> dict:
    artifacts = {}
    for name in ARTIFACTS:
        path = models / name
        if path.exists():
            artifacts[name] = {**fingerprint(path), **facts(path)}
    return {"artifacts": artifacts, "built": built or NOT_RECORDED}


def write(models: Path, built: dict | None = None,
          path: Path | None = None) -> dict:
    return dump(describe(models, built), path)


def dump(manifest: dict, path: Path | None = None) -> dict:
    path = path or PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8", newline="\n")
    return manifest


# --- manifests written by tools/promote_model.py ---------------------------
#
# A promotion records what no file on disk can say about itself: which
# holdout look confirmed the model, the gate verdict, where the bytes came
# from. describe() rebuilds every entry from fingerprint and facts alone, so
# rewriting such a manifest the ordinary way silently threw that record away.

PROMOTED_BY = "tools/promote_model.py"


class PromotionRecordAtRisk(Exception):
    """Rewriting would drop a promotion record that still describes the model."""


PROMOTING = "model.joblib.promotion-unfinished"      # left by tools/promote_model.py


def promoted(manifest: dict | None) -> bool:
    if not manifest:
        return False
    return ((manifest.get("built") or {}).get("by") == PROMOTED_BY
            or any("confirmation" in (a or {})
                   for a in (manifest.get("artifacts") or {}).values()))


def replacing_promoted(models: Path, path: Path | None = None) -> str | None:
    """Why a plain retrain may not overwrite `models`/model.joblib, or None.

    A promoted model got there through the gate and a holdout look; a retrain
    has neither, and would drop the record of both."""
    held, model = load(path), models / "model.joblib"
    if (models / PROMOTING).exists():
        return (f"a promotion into {models} was interrupted; finish it by running "
                f"tools/promote_model.py again with the same arguments")
    if not promoted(held) or not model.exists():
        return None
    entry = (held.get("artifacts") or {}).get("model.joblib") or {}
    if entry.get("sha256") != fingerprint(model)["sha256"]:
        return None
    return (f"{model} is a promoted model ({entry.get('feature_set')}, holdout look "
            f"{(entry.get('confirmation') or {}).get('look')}). A retrain would replace "
            f"it without the gate. Train a trial (--models-dir elsewhere) and promote it "
            f"with tools/promote_model.py, or pass --replace-promoted")


def redescribe(models: Path, held: dict, note: str | None = None) -> dict:
    """`held`, a promotion's manifest, brought up to date with the files on disk.

    An unchanged file keeps everything recorded about it (the confirmation
    included); a changed one is described afresh. A changed or missing
    model.joblib raises PromotionRecordAtRisk: the record describes bytes that
    are no longer there, and dropping it is a decision, not a refresh.
    Changed indexes are listed under built["indexes_built"], with `note`
    saying how they were made (None: not recorded)."""
    old = held.get("artifacts") or {}
    want = (old.get("model.joblib") or {}).get("sha256")
    path = models / "model.joblib"
    got = fingerprint(path)["sha256"] if path.exists() else None
    if want != got:
        raise PromotionRecordAtRisk(
            f"model.joblib on disk is {got or 'missing'}, not the promoted "
            f"{want}; rewriting would drop its confirmation record")
    fresh = describe(models)["artifacts"]
    arts, changed = {}, []
    for name, entry in fresh.items():
        prev = old.get(name) or {}
        if prev.get("sha256") == entry["sha256"]:
            arts[name] = {**prev, **entry}
        else:
            arts[name] = entry
            changed.append(name)
    changed += [n for n in old if n not in fresh]
    built = dict(held.get("built") or {})
    if changed:
        from datetime import datetime, timezone
        built["indexes_built"] = {
            "by": None, "note": note or NOT_RECORDED["note"],
            "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "artifacts": sorted(changed),
            "previous": built.get("indexes_built")}
    return {"artifacts": arts, "built": built}


def load(path: Path | None = None) -> dict | None:
    try:
        return json.loads((path or PATH).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def mismatches(models: Path, manifest: dict) -> list[str]:
    """The described files that are missing from disk or are not those files."""
    out = []
    for name, want in (manifest.get("artifacts") or {}).items():
        path = models / name
        if not path.exists() or fingerprint(path)["sha256"] != want.get("sha256"):
            out.append(name)
    return out


def main(argv=None) -> int:
    import argparse

    from valwr import config
    ap = argparse.ArgumentParser(prog="valwr.model.manifest")
    ap.add_argument("--note", help="how changed index files were made, recorded "
                                   "in a promotion's manifest")
    ap.add_argument("--force", action="store_true",
                    help="rewrite from the files alone even if that drops a "
                         "promotion's confirmation record")
    args = ap.parse_args(argv)
    models = config.load(require_key=False).models_path
    held = load()
    if promoted(held) and not args.force:
        try:
            got = dump(redescribe(models, held, args.note))
        except PromotionRecordAtRisk as e:
            print(f"  REFUSED: {e}. Re-promote with tools/promote_model.py, "
                  f"or pass --force to drop the record.")
            return 2
    else:
        # The files a rebuild described are still those files: keep what it
        # recorded about how they were built, which this cannot know.
        kept = (held or {}).get("built") if held and not mismatches(models, held) \
            else None
        got = write(models, kept)
    for name, a in got["artifacts"].items():
        print(f"  {name:<16} {a['sha256'][:12]}  {a['bytes']:>9,} bytes")
    shown = PATH.relative_to(ROOT) if PATH.is_relative_to(ROOT) else PATH
    print(f"  wrote {shown}")
    if not got["artifacts"]:
        print("  no models found -- nothing described")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
