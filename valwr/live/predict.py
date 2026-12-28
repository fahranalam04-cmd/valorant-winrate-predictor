"""Live roster -> win probability.

The important rule here is that this does **not** build features. It assembles
a match dict and hands it to `features.build.build_match` with
`require_outcome=False`, so training and inference run the identical code.

Writing a second feature builder for the live path is the quiet way to feed a
model inputs it never saw: every column would still be present, every number
would still look plausible, and nothing would raise. The shared path is why
`build_match` grew that flag rather than a sibling function.
"""

from __future__ import annotations

import math
import sqlite3
import time
from dataclasses import dataclass

import pandas as pd

from valwr.features import build as fb
from valwr.live.roster import LiveMatch
from valwr.model import serving
from valwr.live.resolve import Resolution

TEAM_A = fb.TEAM_A          # "Blue" -- the perspective the target is defined from

# --- the never-seen-player fallback ----------------------------------------
#
# A player with no stored row before the match used to reach the model as
# tier 0 and account level 0. Training never sends that for a ranked player:
# it reads the target row's real values. On the validation replay
# (docs/LIVE-SKEW.md) those zeros were the whole live skew: +0.0020 log loss
# when no fetch lands, about +0.009 on matches with four or five unknown slots.
#
# With LOBBY_FALLBACK on, such a player is sent the rounded mean of the
# *known* values of the other players in this same roster, which the live
# path has already read from the store before the match. Nothing else is
# requested from anyone. Validated on the replay before it was switched on:
# see "What was changed" in docs/LIVE-SKEW.md, which holds the table this
# default rests on.
LOBBY_FALLBACK = True

# Same team first, when at least this many of the player's teammates have a
# usable value (matchmaking balances within a few tiers, but a team's own
# known players are the closer guess); otherwise the whole lobby.
FALLBACK_MIN_SAME_TEAM = 2


def _round_half_up(x: float) -> int:
    """Deterministic rounding. Python's round() is banker's (2.5 -> 2)."""
    return int(math.floor(x + 0.5))


def lobby_fallback(rows: list[dict]) -> list[dict]:
    """Fill a missing tier or account level from the rest of the roster.

    `rows` are roster rows as `_roster_rows` returns them (keys `team`,
    `tier`, `account_level`). Returns new dicts; the input is not modified.

    - **Unknown**: a value that is None -- no stored row before the match (or a
      stored NULL). A stored tier of 0 is a real value (unranked) and is kept.
    - **Donors**: the other players in the same roster whose value is known and
      above 0. Unranked players (tier 0) say nothing about the lobby's rank, so
      they are not donors; donors are never themselves filled values.
    - **Which donors**: the player's own team if it has at least
      FALLBACK_MIN_SAME_TEAM donors, otherwise the whole lobby.
    - **Value**: the donors' mean, rounded half up to an integer (both fields
      are integers in training).
    - **Nobody known**: the value stays None, which `build_match` turns into 0
      -- the behaviour without the fallback.

    Tier and account level are filled independently, by the same rule. Pure and
    deterministic: it reads nothing but `rows`.
    """
    out = [dict(r) for r in rows]
    for key in ("tier", "account_level"):
        donors = [(r["team"], float(r[key])) for r in rows
                  if r.get(key) is not None and r[key] > 0]
        for r in out:
            if r.get(key) is not None:
                continue
            same = [v for t, v in donors if t == r["team"]]
            pool = same if len(same) >= FALLBACK_MIN_SAME_TEAM else [
                v for _, v in donors]
            if pool:
                r[key] = _round_half_up(sum(pool) / len(pool))
    return out


@dataclass(frozen=True)
class Prediction:
    win_probability: float          # for TEAM_A
    own_team: str
    own_probability: float
    coverage: int
    confidence: str
    model: str
    factors: list[tuple[str, float]]

    def summary(self) -> str:
        return (f"{self.own_team} {self.own_probability * 100:.1f}%  "
                f"({self.confidence} confidence, {self.coverage}/10 known)")


def _roster_rows(match: LiveMatch, conn: sqlite3.Connection,
                 as_of: int, fallback: bool | None = None) -> list[dict]:
    """Roster in the shape build_match expects.

    Tier and account level come from the most recent row the store held
    *before* `as_of`. Live, the client does not hand them over, and fetching
    them would cost requests the deadline cannot spare. A player we have never
    seen gets `lobby_fallback`'s value when `fallback` is on (None means the
    module's LOBBY_FALLBACK), and otherwise None, which build_match sends as 0.

    The `as_of` filter is a no-op live, where nothing later than now exists.
    It exists for replay: without it a backtest reads each player's *future*
    rank and quietly flatters itself. Every other read in this project goes
    through the temporal layer for exactly this reason; this one did not,
    which is the kind of gap an end-to-end replay is meant to expose.
    """
    rows = []
    for p in match.players:
        seen = conn.execute(
            "SELECT tier, account_level FROM match_players WHERE puuid = ? "
            "AND started_at < ? ORDER BY started_at DESC LIMIT 1",
            (p.puuid, as_of)).fetchone()
        rows.append({
            "match_id": match.match_id,
            "puuid": p.puuid,
            "team": p.team,
            "agent": p.agent,
            "party_id": None,       # not exposed pre-match
            "tier": seen["tier"] if seen else None,
            "account_level": seen["account_level"] if seen else None,
        })
    if LOBBY_FALLBACK if fallback is None else fallback:
        rows = lobby_fallback(rows)
    return rows


def predict(conn: sqlite3.Connection, match: LiveMatch, bundle: dict,
            resolution: Resolution, own_puuid: str,
            as_of: int | None = None,
            fallback: bool | None = None) -> Prediction | None:
    """Predict a live match. None when the roster is too thin to say anything.

    `fallback` overrides LOBBY_FALLBACK for this call (the replay uses it)."""
    if len(match.players) < 2:
        return None

    as_of = as_of or int(time.time())
    live_match = {
        "match_id": match.match_id,
        "started_at": as_of,
        "map": match.map_name or "?",
        "season": None,
        "region": "na",
        "winner": None,             # it has not happened yet
        "rounds_blue": None,
        "rounds_red": None,
    }

    mf = fb.build_match(conn, live_match,
                        _roster_rows(match, conn, as_of, fallback),
                        bundle["norms"], bundle["prior_rate"], bundle["roles"],
                        require_outcome=False)
    if mf is None:
        return None

    name = bundle["best"]
    frame = pd.DataFrame([{c: mf.values.get(c, 0.0) for c in bundle["columns"]}])
    p_a = float(serving.probabilities(bundle, frame)[0])

    own_team = match.team_of(own_puuid) or TEAM_A
    own_p = p_a if own_team == TEAM_A else 1.0 - p_a

    return Prediction(
        win_probability=p_a,
        own_team=own_team,
        own_probability=own_p,
        coverage=resolution.coverage,
        confidence=resolution.confidence,
        model=name,
        factors=top_factors(mf, bundle),
    )


def top_factors(mf, bundle, n: int = 5) -> list[tuple[str, float]]:
    """The features pushing the prediction hardest, signed toward TEAM_A.

    Contribution is weight x standardised value, which for a linear model with
    no intercept sums to the logit exactly -- a real advantage of shipping the
    simple model.

    The scaler is *called*, never reimplemented. An earlier version inlined
    `(raw - mean_) / scale_`, which silently became wrong when `fit_logistic`
    switched to `with_mean=False`: the model stopped subtracting a mean while
    this kept subtracting one, so the live "strongest factors" would have
    explained a model that was not running. Nothing raised.
    """
    cols = bundle["columns"]
    est = bundle["estimators"].get("logistic")
    if est is None or not hasattr(est, "named_steps"):
        return []
    try:
        scaler = est.named_steps["standardscaler"]
        clf = est.named_steps["logisticregression"]
    except (AttributeError, KeyError):
        return []

    scaled = scaler.transform([[mf.values.get(c, 0.0) for c in cols]])[0]
    contributions = [(c, float(clf.coef_[0][i] * scaled[i]))
                     for i, c in enumerate(cols)]
    contributions.sort(key=lambda kv: abs(kv[1]), reverse=True)
    return contributions[:n]
