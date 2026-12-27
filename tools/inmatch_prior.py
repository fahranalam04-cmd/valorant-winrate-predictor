"""Build the time-forward pre-match prior table for the in-match match model.

    tools/inmatch_prior.py build    # v1 features of train matches, norms as of C1 (heavy)
    tools/inmatch_prior.py table    # fit the folds, write the prior table + manifest
    tools/inmatch_prior.py manifest # (re)write the manifest beside an existing table
    --arm A|B                       # the fold schemes of PREREGISTRATION addendum 1

Run heavy steps through D:/tools/bin/with-bench-lock.sh. See valwr/inmatch/prior.py.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from valwr.inmatch import prior, split  # noqa: E402

OUT = Path("D:/valwr/inmatch-candidates/prior.parquet")


def _log(msg: str) -> None:
    print(msg, flush=True)


ARMS = {"A": {"cutoffs": prior.CUTOFFS, "min_fit": 0, "gap": prior.GAP},
        "B": {"cutoffs": prior.DAILY_CUTOFFS, "min_fit": prior.MIN_FIT, "gap": prior.GAP}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="inmatch_prior")
    ap.add_argument("step", choices=["build", "table", "manifest"])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--arm", choices=sorted(ARMS), default=None,
                    help="fold scheme of PREREGISTRATION addendum 1 (default: prior.SCHEME)")
    ap.add_argument("--parts", type=Path, default=prior.WORK_DIR / "c1-parts",
                    help="the build step's folder, which the table step reads")
    args = ap.parse_args(argv)
    scheme = ARMS[args.arm] if args.arm else prior.SCHEME
    t0 = time.time()
    if args.step == "build":
        prior.build_train_features(args.parts, log=_log)
    elif args.step == "manifest":
        cmd = "tools/inmatch_prior.py table" + (f" --arm {args.arm}" if args.arm else "")
        _log(f"wrote {prior.write_manifest(args.out, cmd, scheme, rebuilt=False)}")
    else:
        mi = split.load("match_index", columns=["started_at"])
        table = prior.prior_table(mi, args.parts, cutoffs=scheme["cutoffs"], min_fit=scheme["min_fit"],
                                  gap=scheme["gap"], log=_log)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(args.out, index=False)
        _log(f"wrote {args.out}: {len(table):,} rows; by source "
             f"{table['source'].value_counts().to_dict()}")
        cmd = " ".join(["tools/inmatch_prior.py", *(argv or sys.argv[1:])])
        _log(f"wrote {prior.write_manifest(args.out, cmd, scheme)}")
    import psutil
    mem = psutil.Process().memory_info()            # peak_wset is Windows only
    _log(f"done in {(time.time() - t0) / 60:.1f} min; peak working set "
         f"{getattr(mem, 'peak_wset', mem.rss) / 2**30:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
