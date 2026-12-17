"""What a model may know at the start of a round, and nothing else.

A `rounds` row holds two kinds of column. Round-START columns -- the map,
who attacks, the score before the round, the economy after the buy phase --
are known when the round begins. Everything else on the row happened *during*
that round (winner, result, plant, first blood, kills, who went AFK) and is
prefixed `post_`. Putting a same-round `post_` column into a model predicting
that round is a leak.

So model code selects columns through `round_start_frame`, which accepts
only the keys, the `ROUND_START_FEATURES` allow-list, and lagged copies of
`post_` columns from earlier rounds of the same match (`lag_post`), and
raises `LeakError` on anything else.
"""

from __future__ import annotations

import re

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
            f"lag_post() for earlier rounds' post_ columns.")


def lag_post(rounds, columns, k: int = 1):
    """`lag{k}_<col>`: the value of a `post_` column k rounds earlier in the
    same match (missing for the first k rounds)."""
    if k < 1:
        raise LeakError("a lag must reach back at least one round")
    cols = list(columns)
    bad = [c for c in cols if not c.startswith(POST_PREFIX)]
    if bad:
        raise ValueError(f"lag_post takes post_ columns only, got {bad}")
    df = rounds.sort_values(["match_id", "round_no"])
    g = df.groupby("match_id", observed=True, sort=False)
    out = df.copy()
    for c in cols:
        out[f"lag{k}_{c}"] = g[c].shift(k)
    return out


def round_start_frame(rounds, columns):
    """Keys plus the requested columns, after `check_features`."""
    cols = list(columns)
    check_features(cols)
    return rounds[[c for c in KEYS if c in rounds.columns]
                  + [c for c in cols if c not in KEYS]]
