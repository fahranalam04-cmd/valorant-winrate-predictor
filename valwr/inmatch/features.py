"""What a model may know at the start of a round, and nothing else.

A `rounds` row holds two kinds of column. Round-START columns -- the map,
who attacks, the score before the round, the economy after the buy phase --
are known when the round begins. Everything else on the row happened *during*
that round (winner, result, plant, first blood, kills, who went AFK) and is
prefixed `post_`. Putting a same-round `post_` column into a model predicting
that round is a leak.

**This module owns the frame.** Callers pass feature *names*, never a frame:

* `load(features, splits, labels=...)` reads the canonical `rounds` rows
  itself through `valwr.inmatch.split.load` (development data only);
* `from_matches(matches, features, labels=...)` builds the same rows from raw
  match objects through the extractor (synthetic tests, a live match).

Either way the result is a `RoundFrame`: keys, the requested features `X`,
and the requested same-round `labels`, kept apart. A feature name must be a
key, in `ROUND_START_FEATURES`, or `lag{k}_post_<col>` (k >= 1) -- the value
of a `post_` column k rounds earlier in the same match, computed here.
Anything else raises `LeakError`. A column a caller assigns or renames onto
the rounds cannot get into a `RoundFrame`, because no function here accepts
a caller's frame and a `RoundFrame` cannot be constructed elsewhere. (Its
DataFrames are still mutable once handed back; editing them in place is
deliberate, not an accident this guards against.)
(match_id, round_no) must be unique, or a lag could return the same round's
value: a duplicate raises `DuplicateRoundError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

KEYS = ("match_id", "round_no", "started_at")

ECON = ("loadout", "remaining", "rifles", "ops", "heavy_armor", "armor", "econ_n")

ROUND_START_FEATURES = (
    "map", "attacker", "score_blue_before", "score_red_before",
    *(f"{t}_{k}" for t in ("blue", "red") for k in ECON),
)

POST_PREFIX = "post_"
_LAGGED = re.compile(r"^lag([1-9][0-9]*)_(post_[a-z0-9_]+)$")


class LeakError(ValueError):
    """A column from the round being predicted (or later) was asked for."""


class DuplicateRoundError(ValueError):
    """A (match_id, round_no) pair appears more than once."""


def check_features(columns) -> None:
    """Raise unless every column is a key, a round-start feature, or a lag of
    a `post_` column by at least one round."""
    bad = []
    for c in columns:
        if c in KEYS or c in ROUND_START_FEATURES:
            continue
        if _LAGGED.match(c):
            continue
        bad.append(c)
    if bad:
        raise LeakError(
            f"not known at round start: {bad}. Use ROUND_START_FEATURES, or "
            f"lag{{k}}_post_<col> for earlier rounds' post_ columns.")


def _post_columns() -> set[str]:
    from valwr.inmatch import extract           # extract imports this module
    return {f.name for f in extract._schemas()["rounds"]
            if f.name.startswith(POST_PREFIX)}


def _plan(features, labels) -> tuple[list[str], list[str], list[str]]:
    """(features, labels, raw rounds columns to read), validated."""
    feats, labs = list(features), list(labels)
    check_features(feats)
    post = _post_columns()
    bad_lag = [c for c in feats if (m := _LAGGED.match(c)) and m.group(2) not in post]
    if bad_lag:
        raise ValueError(f"lag of an unknown post_ column: {bad_lag}")
    bad_lab = [c for c in labs if c not in post]
    if bad_lab:
        raise ValueError(f"labels are same-round post_ columns; unknown: {bad_lab}")
    raw = ["round_no"]
    for c in feats:
        m = _LAGGED.match(c)
        raw.append(m.group(2) if m else c)
    raw += labs
    raw = [c for c in dict.fromkeys(raw) if c not in ("match_id", "started_at")]
    return feats, labs, raw


_BUILT_HERE = object()


@dataclass(frozen=True)
class RoundFrame:
    """Row-aligned: `keys` (match_id, round_no, started_at, and split when
    loaded from disk), `X` (the requested features, in order) and `labels`
    (the requested same-round post_ columns, never features). Constructed
    only by this module's `load` and `from_matches`."""
    keys: object
    X: object
    labels: object
    _origin: object = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self._origin is not _BUILT_HERE:
            raise TypeError("a RoundFrame is built by valwr.inmatch.features."
                            "load or from_matches, from feature names")

    def __len__(self) -> int:
        return len(self.keys)


def _build(rounds, feats: list[str], labs: list[str]) -> RoundFrame:
    dup = rounds.duplicated(["match_id", "round_no"], keep=False)
    if dup.any():
        ex = rounds.loc[dup, ["match_id", "round_no"]].head(3).to_dict("records")
        raise DuplicateRoundError(
            f"{int(dup.sum())} rows share a (match_id, round_no), e.g. {ex}: a "
            f"lag over them would return the same round's value")
    df = rounds.sort_values(["match_id", "round_no"], kind="stable").reset_index(drop=True)
    keys = df[[*KEYS, *(["split"] if "split" in df.columns else [])]]
    lags = {c: _LAGGED.match(c) for c in feats if _LAGGED.match(c)}
    X = df[[c for c in feats if c not in lags]].copy()
    if lags:
        g = df.groupby("match_id", observed=True, sort=False)
        for c, m in lags.items():
            X[c] = g[m.group(2)].shift(int(m.group(1)))
    return RoundFrame(keys=keys, X=X[feats], labels=df[labs].copy(),
                      _origin=_BUILT_HERE)


def load(features: Iterable[str], splits=None, *, labels: Iterable[str] = (),
         base=None, bounds=None) -> RoundFrame:
    """Round-start features and labels of development rounds, read through
    `split.load("rounds", ...)` (eligible matches only), pruned to the
    columns asked for."""
    from valwr.inmatch import split
    feats, labs, raw = _plan(features, labels)
    rounds = split.load("rounds", split.DEV_SPLITS if splits is None else splits,
                        base=split.DEFAULT_DIR if base is None else base,
                        columns=raw, bounds=bounds)
    return _build(rounds, feats, labs)


def from_matches(matches, features: Iterable[str], *,
                 labels: Iterable[str] = ()) -> RoundFrame:
    """The same frame built from raw match objects by the extractor."""
    import pandas as pd

    from valwr.inmatch import extract
    feats, labs, _ = _plan(features, labels)
    rows: list[dict] = []
    for m in matches:
        if not isinstance(m, dict):
            raise TypeError(f"from_matches takes raw match objects, got {type(m).__name__}")
        rows += extract.extract_match(m)[1]
    cols = [f.name for f in extract._schemas()["rounds"]]
    return _build(pd.DataFrame(rows, columns=cols), feats, labs)
