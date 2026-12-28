"""Split by match and by time, and the only sanctioned way to read the data.

Every round of a match shares the match's `started_at`, so splitting on it
can never put one match in two slices: rows are never split, matches are.

The holdout windows are owned by `valwr.model.holdout`; this module asks it
only "is this development data?" (`DEVELOPMENT_END`, `is_development`,
`assert_development`) and never names or labels a holdout set. Nothing
fitted, tuned or tabulated may see a match that started at or after
`DEVELOPMENT_END`. Extraction stores those rows with nothing but a
`development` flag, in a separate directory this module never names.

`DEFAULT_DIR` is the development directory itself, not the extraction root
above it: no public constant names the directory that holds the later rows.
`load` reads only `<base>/<dataset>`, filters by time again at read time,
asserts none slipped through, and raises if asked for anything but a
development split. In-match code and tests obtain rows only through `load`
(or `valwr.inmatch.features`, which calls it); a static scan in the test
suite fails any other Parquet reader of the in-match data (docs/INMATCH.md).

The development split is the project's fixed calendar epoch, shared with the
pre-match model (`EPOCH`, `TRAIN_END`, `VAL_END` in valwr/model/holdout.py):
train is started_at < TRAIN_END, validation [TRAIN_END, VAL_END), development
test [VAL_END, DEVELOPMENT_END). Constants rather than quantiles, so a slice
does not move as the crawl grows and both models are judged on the same days.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from valwr.model.holdout import (DEVELOPMENT_END, EPOCH, TRAIN_END, VAL_END,
                                 HoldoutViolation, assert_development,
                                 is_development)

DEV_SPLITS = ("train", "val", "test")
DATASETS = ("rounds", "events", "match_index")

# The development directory of the extraction: the only area this module
# reads. Rows of later matches live in a separate directory this module does
# not know the name of.
DEFAULT_DIR = Path("D:/valwr/data/inmatch/development")
# Joined onto match_index from <base>/dedup.parquet.
DEDUP_COLS = ("kept_raw_id", "n_copies", "last_raw_id", "later_copy_differs")


class HoldoutError(HoldoutViolation):
    """Something asked for rows that only a holdout evaluation may read."""


@dataclass(frozen=True)
class Boundaries:
    """Timestamps cutting development data into train / val / test."""
    train_end: int = TRAIN_END
    val_end: int = VAL_END
    epoch: int = EPOCH

    def slice_of(self, started_at: int) -> str:
        if not is_development(started_at):
            raise HoldoutError(f"started_at {started_at} is not development data")
        if started_at < self.train_end:
            return "train"
        if started_at < self.val_end:
            return "val"
        return "test"

    def span(self, splits) -> tuple[int | None, int]:
        """[lo, hi) covering the given splits; lo None means unbounded."""
        ranges = {"train": (None, self.train_end), "val": (self.train_end, self.val_end),
                  "test": (self.val_end, DEVELOPMENT_END)}
        los = [ranges[s][0] for s in splits]
        lo = None if None in los else min(los)
        return lo, max(ranges[s][1] for s in splits)

    def slices(self, started_at):
        """Vectorised `slice_of` for an array of start times."""
        import numpy as np
        t = np.asarray(started_at, dtype="int64")
        if len(t) and not is_development(int(t.max())):
            raise HoldoutError("start times at or after DEVELOPMENT_END are not "
                               "development data")
        return np.where(t < self.train_end, "train",
                        np.where(t < self.val_end, "val", "test"))


def _read(base: Path, dataset: str, columns: list[str] | None,
          lo: int | None = None, hi: int = DEVELOPMENT_END):
    import pyarrow as pa
    import pyarrow.dataset as ds

    path = base / dataset
    if dataset == "dedup":
        files = [str(path.with_suffix(".parquet"))] \
            if path.with_suffix(".parquet").exists() else []
    else:
        files = sorted(str(f) for f in path.glob("*.parquet")) if path.exists() else []
    if not files:
        raise FileNotFoundError(f"no {dataset} parquet under {path}")
    # Listed explicitly so a part still being written (*.parquet.tmp) is
    # never read.
    d = ds.dataset(files, format="parquet")
    cols = None if columns is None else sorted(set(columns) | {"started_at"})
    # The development end is always in the filter; a narrower [lo, hi) only
    # saves memory by reading one split's days.
    flt = ds.field("started_at") < min(hi, DEVELOPMENT_END)
    if lo is not None:
        flt = flt & (ds.field("started_at") >= lo)
    table = d.to_table(columns=cols, filter=flt)
    # Categoricals: millions of repeated match ids as Python strings would
    # cost several hundred MB on a machine with little to spare.
    df = table.to_pandas(strings_to_categorical=True, self_destruct=True,
                         split_blocks=True)
    del table
    pa.default_memory_pool().release_unused()
    # Belt and braces: the filter above is the guard, this is the proof.
    try:
        assert_development(df["started_at"].to_numpy(), dataset + " row")
    except HoldoutViolation as e:
        raise HoldoutError(f"holdout rows survived the read filter: {e}") from e
    return df


def boundaries() -> Boundaries:
    """The current epoch's fixed development boundaries."""
    return Boundaries()


def load(dataset: str, splits: Iterable[str] = DEV_SPLITS, *,
         base: Path = DEFAULT_DIR, columns: list[str] | None = None,
         eligible_only: bool = True, bounds: Boundaries | None = None):
    """Development rows of one dataset, tagged with a `split` column.

    Asking for anything but train/val/test raises: there is no argument that
    makes this return a holdout row.
    """
    splits = tuple(splits)
    bad = [s for s in splits if s not in DEV_SPLITS]
    if bad:
        raise HoldoutError(
            f"refusing to load {bad}: only {DEV_SPLITS} are readable here. "
            f"Holdout outcomes (started_at >= {DEVELOPMENT_END}) are off limits to "
            f"anything that fits, tunes or tabulates.")
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}")
    base = Path(base)
    if (base / "development").is_dir():
        raise ValueError(f"{base} is the extraction root; pass its development "
                         f"directory ({base / 'development'}) as base")
    bounds = bounds or boundaries()
    want = None if columns is None else list(columns) + ["match_id"]
    if want is not None and eligible_only and dataset == "match_index":
        want.append("eligible")
    lo, hi = bounds.span(splits)
    dedup_want = []
    if dataset == "match_index":
        dedup_want = list(DEDUP_COLS) if want is None else \
            [c for c in want if c in DEDUP_COLS]
        if want is not None:
            want = [c for c in want if c not in DEDUP_COLS]
    df = _read(base, dataset, want, lo, hi)
    if dedup_want:
        dd = _read(base, "dedup", ["match_id", *dedup_want], lo, hi)
        dd["match_id"] = dd["match_id"].astype(str)
        df["match_id"] = df["match_id"].astype(str)
        df = df.merge(dd.drop(columns="started_at"), on="match_id", how="left")
        df["match_id"] = df["match_id"].astype("category")
    if eligible_only:
        if dataset == "match_index":
            df = df[df["eligible"]]
        else:
            ok = _read(base, "match_index", ["match_id", "eligible"], lo, hi)
            ok = set(ok.loc[ok["eligible"], "match_id"])
            df = df[df["match_id"].isin(ok)]
    df = df.assign(split=bounds.slices(df["started_at"].to_numpy()))
    df = df[df["split"].isin(splits)].reset_index(drop=True)
    for c in df.select_dtypes("category"):
        df[c] = df[c].cat.remove_unused_categories()
    return df
