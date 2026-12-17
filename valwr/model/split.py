"""Time-ordered train / validation / test splits.

Match data is a time series. Shuffling it trains on the future and tests on
the past, and the inflation that produces is large -- so there is no k-fold
here and there should never be one.

The boundary has to be computed *before* the feature matrix is built, because
population norms and the shrinkage prior are fitted at that cutoff. Building
first and splitting afterwards would fit preprocessing on held-out rows.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from valwr.model.holdout import DEVELOPMENT_END, TRAIN_END, VAL_END

# Which matches may be a *target* -- a row the model is trained or scored on.
#
# History has always been competitive-only (store/temporal.py), but targets
# were `winner IN ('Blue','Red')` and nothing else, so the 18 swiftplay,
# unrated and unknown-mode matches with a winner, and the six flagged
# `roster_N` by the normaliser, were trained and scored on as if they were
# ranked 5v5s. A target must be competitive, carry no data-quality flag, and
# have exactly five players a side. Written against the alias `m`; shared by
# split.compute, features.build_all and tools/experiments.py so the three
# cannot disagree about what a match is.
TARGET_SQL = (
    "m.winner IN ('Blue','Red') AND m.mode = 'competitive' "
    "AND m.data_quality IS NULL "
    "AND (SELECT COUNT(*) FROM match_players p "
    "     WHERE p.match_id = m.match_id AND p.team = 'Blue') = 5 "
    "AND (SELECT COUNT(*) FROM match_players p "
    "     WHERE p.match_id = m.match_id AND p.team = 'Red') = 5")

# Recorded in the feature matrix's metadata. Bump it when TARGET_SQL changes,
# so a matrix built under the old definition is refused rather than reused.
TARGET_VERSION = 2



@dataclass(frozen=True)
class Boundaries:
    """Unix timestamps separating the three slices."""
    train_end: int          # also the norms cutoff
    val_end: int
    n_matches: int
    # Nothing at or after this is development data; see model/holdout.py.
    development_end: int = DEVELOPMENT_END

    def slice_of(self, started_at: int) -> str:
        # Checked first. "Everything after val_end is test" used to sweep the
        # holdout windows into the test slice of whatever matrix held them.
        if started_at >= self.development_end:
            return "holdout"
        if started_at < self.train_end:
            return "train"
        if started_at < self.val_end:
            return "val"
        return "test"


def compute(conn: sqlite3.Connection) -> Boundaries:
    """The epoch's fixed boundaries, and how many eligible development matches
    the database holds under them.

    The boundaries are calendar constants (holdout.TRAIN_END, VAL_END,
    DEVELOPMENT_END for holdout.EPOCH), not quantiles of the data, so they do
    not move as the crawl grows. The slices themselves can still gain matches
    when the crawler backfills older history; bundles and matrices record
    each slice's count and id hash (see slice_digests) so two runs can be
    compared on the same matches. Raises if there are too few to split at all.
    """
    n = conn.execute(
        f"SELECT COUNT(*) FROM matches m WHERE {TARGET_SQL} "
        "AND m.started_at < ?", (DEVELOPMENT_END,)).fetchone()[0]
    if n < 10:
        raise ValueError(f"only {n} resolved matches; too few to split")
    return Boundaries(train_end=TRAIN_END, val_end=VAL_END, n_matches=n,
                      development_end=DEVELOPMENT_END)


def slice_digests(df, boundaries: Boundaries) -> dict:
    """{slice: {"n", "sha256", "first", "last"}} over the distinct match ids
    in each slice; first/last are the earliest and latest start times (None
    for an empty slice), so a reader can check where a slice really ended."""
    import hashlib
    out = {}
    sliced = apply(df[["match_id", "started_at"]].drop_duplicates("match_id"),
                   boundaries)
    for name in ("train", "val", "test"):
        part = sliced.loc[sliced["slice"] == name]
        ids = sorted(part["match_id"].astype(str))
        t = part["started_at"]
        out[name] = {"n": len(ids), "sha256": hashlib.sha256(
            "\n".join(ids).encode("utf-8")).hexdigest(),
            "first": int(t.min()) if len(t) else None,
            "last": int(t.max()) if len(t) else None}
    return out


def from_matrix(meta: dict) -> Boundaries:
    """The boundaries a feature matrix was built at, from its own metadata.

    Readers slice a matrix with these rather than re-deriving a split from the
    database, which may have changed since the build (see
    features.build.read_matrix).
    """
    return Boundaries(train_end=meta["train_end"], val_end=meta["val_end"],
                      n_matches=meta["n_matches"],
                      development_end=meta["development_end"])


def apply(df, boundaries: Boundaries):
    """Add a `slice` column to a built feature matrix."""
    df = df.copy()
    df["slice"] = df["started_at"].map(boundaries.slice_of)
    return df


def describe(df) -> str:
    lines = []
    for name in ("train", "val", "test"):
        part = df[df["slice"] == name]
        if part.empty:
            lines.append(f"  {name:<6} EMPTY")
            continue
        lines.append(
            f"  {name:<6} {len(part):>6,} rows  "
            f"({len(part)/len(df)*100:>4.1f}%)  "
            f"target {part['target'].mean():.3f}")
    return "\n".join(lines)
