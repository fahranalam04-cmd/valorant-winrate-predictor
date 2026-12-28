"""Candidate feature families, each judged against v1 by tools/gate.py.

Every value here is computed from a player's PAST matches only -- the history
rows player.build already read through store/temporal.py with `as_of`, plus
the lobbies of those same past matches (temporal.lobby_summaries, gated by the
same `as_of`). Nothing here reads the target match's own roster row beyond
which player is on which team: not its tier, account level or party id. The
live path cannot supply those (live/predict._roster_rows sends party_id None
and substitutes the last stored tier; docs/MODEL-CHOICE.md), so a candidate
built from them would be trained on inputs it is never served.
test/test_candidate_features.py builds one match through the training roster
and through the live roster shape and requires every candidate value equal.

Every feature is a team quantity, and the matrix holds team A minus team B,
so swapping the teams negates it exactly (test/test_candidate_features.py).
All constants below were fixed before any candidate was scored and are not
tuned on validation (D:/valwr/models-epoch1/PREREGISTRATION.txt).

Families, named in a feature set as "v1+<family>" (features.build):

lobby  Lobby-relative past performance, weighted by history depth. For each
       player, the raw (unshrunk) recency-weighted mean of their past ACS,
       K-D per round and ADR, minus the mean of the same quantity over the
       players in this lobby who have history; summed per team within depth
       bins (number of past matches 1-2, 3-5, 6-10, 11-20, 21+), so the model
       learns one weight per bin -- shrinkage by history depth, learned on
       train rather than assumed. Centring on the lobby matters only because
       the bins differ between teams: (x - L) summed over one team minus the
       other is the raw difference minus L times the difference in counts.
       Also, per bin, each player's past-LOBBY-relative performance: in every
       past match, their value minus that match's ten-player mean, so a player
       who farmed weak lobbies is not read as strong.
rank   Rank trajectory from past matches only: newest past tier minus the
       tier 5 and 20 stored matches back, and peak past tier minus newest
       past tier. The tier in the match being predicted is not used.
depth  Depth-binned raw prior rating / ACS / ADR minus the population prior
       (no lobby centring), the same bins: isolates depth weighting from
       lobby centring.
raw    Unused fields of past rows: share of past matches played in a party
       of two or more, mean past party size, and a near-AFK proxy (share of
       past matches under ACS 60). The current party is not used: it is not
       exposed pre-match (an earlier version had a current-minus-past party
       size feature; removed as train/serve skew). AFK
       rounds and quits are not stored in match_players at all, and the raw
       response layer is closed to development code, so they are absent.
"""

from __future__ import annotations

from valwr.store import temporal

FAMILIES = ("lobby", "rank", "depth", "raw")

# (low, high) inclusive counts of usable past matches; None = no upper bound.
DEPTH_BINS = ((1, 2), (3, 5), (6, 10), (11, 20), (21, None))
BIN_NAMES = ("1_2", "3_5", "6_10", "11_20", "21p")

# Same half-life as the v1 performance averages (player.RECENCY_HALFLIFE_DAYS).
HALFLIFE_DAYS = 30.0
RANK_BACK = (5, 20)
MIN_TIER = 3                # 0-2 are unranked / unused ids
NEAR_AFK_ACS = 60.0
LOBBY_STATS = ("acs", "kd", "adr")
DEPTH_STATS = ("rating", "acs", "adr")
RATING_PRIOR = 1.0          # player.RATING_PRIOR
# Lobby summaries are cached across target matches in one build; cleared
# past this many to bound memory on a shared machine.
CACHE_CAP = 400_000


def feature_names(families=FAMILIES) -> list[str]:
    """Team-level names (the matrix prefixes d_), in a fixed order."""
    out: list[str] = []
    for fam in FAMILIES:
        if fam not in families:
            continue
        if fam == "lobby":
            out += [f"lobby_{s}_{b}" for s in LOBBY_STATS for b in BIN_NAMES]
            out += [f"plrel_{s}_{b}" for s in LOBBY_STATS for b in BIN_NAMES]
        elif fam == "rank":
            out += ["rank_d5_mean", "rank_d20_mean", "rank_peak_gap_mean"]
        elif fam == "depth":
            out += [f"depth_{s}_{b}" for s in DEPTH_STATS for b in BIN_NAMES]
        elif fam == "raw":
            out += ["raw_party_rate_mean", "raw_party_size_mean",
                    "raw_near_afk_mean"]
    return out


def depth_bin(n: int) -> str | None:
    for (lo, hi), name in zip(DEPTH_BINS, BIN_NAMES):
        if n >= lo and (hi is None or n <= hi):
            return name
    return None


def _wmean(pairs):
    tot = sum(w for _, w in pairs)
    return sum(x * w for x, w in pairs) / tot if pairs and tot else None


def _own(row) -> dict | None:
    rounds = row["rounds_played"] or 0
    if rounds <= 0:
        return None
    return {"acs": (row["score"] or 0) / rounds,
            "kd": ((row["kills"] or 0) - (row["deaths"] or 0)) / rounds,
            "adr": (row["damage_dealt"] or 0) / rounds}


def _lobbies(conn, as_of: int, players, cache: dict) -> dict:
    want = {h["match_id"] for side in players.values() for p in side
            for h in p.history}
    missing = [m for m in want if m not in cache]
    if missing:
        if len(cache) + len(missing) > CACHE_CAP:
            # Cleared, so everything this match wants is now missing -- not
            # just what was missing before the clear.
            cache.clear()
            missing = list(want)
        cache.update(temporal.lobby_summaries(conn, missing, as_of))
    return cache


def player_values(p, as_of: int, lobbies: dict, norms) -> dict:
    """Per-player inputs to the team sums (unaggregated)."""
    usable, rel, parties, afk, tiers = [], {s: [] for s in LOBBY_STATS}, [], [], []
    for h in p.history:                                   # newest first
        if h["tier"] is not None and h["tier"] >= MIN_TIER:
            tiers.append(int(h["tier"]))
        own = _own(h)
        lob = lobbies.get(h["match_id"])
        if lob is not None:
            parties.append(lob.party_sizes.get(h["party_id"], 1)
                           if h["party_id"] else 1)
        if own is None:
            continue
        age = max(0.0, (as_of - (h["started_at"] or as_of)) / 86400.0)
        w = 0.5 ** (age / HALFLIFE_DAYS)
        usable.append((own, w))
        afk.append(own["acs"] < NEAR_AFK_ACS)
        if lob is not None:
            for s in LOBBY_STATS:
                ref = getattr(lob, s)
                if ref is not None:
                    rel[s].append((own[s] - ref, w))

    v = {"n": len(usable), "bin": depth_bin(len(usable))}
    for s in LOBBY_STATS:
        v[f"x_{s}"] = _wmean([(o[s], w) for o, w in usable])
        v[f"rel_{s}"] = _wmean(rel[s])
    for s in DEPTH_STATS:
        x = p.raw.get(s)
        if s == "rating":
            prior = RATING_PRIOR
        else:
            cell = norms.glob.get(s)
            prior = cell.mean if cell is not None and cell.n else 0.0
        v[f"dev_{s}"] = (x - prior) if x is not None else None

    if len(tiers) >= 2:
        for k in RANK_BACK:
            v[f"rank_d{k}"] = float(tiers[0] - tiers[min(k - 1, len(tiers) - 1)])
    else:
        for k in RANK_BACK:
            v[f"rank_d{k}"] = 0.0
    v["rank_peak_gap"] = float(max(tiers) - tiers[0]) if tiers else 0.0

    if parties:
        v["party_rate"] = sum(1 for x in parties if x > 1) / len(parties)
        v["party_size"] = sum(parties) / len(parties)
    else:
        v["party_rate"], v["party_size"] = 0.0, 1.0
    v["near_afk"] = sum(afk) / len(afk) if afk else 0.0
    return v


def match_values(conn, as_of: int, players: dict, norms, cache: dict) -> dict:
    """{team: {feature: value}} for every family, both teams.

    `players` maps team -> list of PlayerFeatures (history attached). Takes
    nothing else from the target's roster, deliberately (module docstring)."""
    lobbies = _lobbies(conn, as_of, players, cache)
    per = {team: [player_values(p, as_of, lobbies, norms) for p in side]
           for team, side in players.items()}

    # This lobby's reference: the mean over its players with a past value.
    centre = {}
    for s in LOBBY_STATS:
        xs = [v[f"x_{s}"] for side in per.values() for v in side
              if v[f"x_{s}"] is not None]
        centre[s] = sum(xs) / len(xs) if xs else 0.0

    out = {}
    for team, side in per.items():
        f = {name: 0.0 for name in feature_names()}
        for v in side:
            b = v["bin"]
            if b is not None:
                for s in LOBBY_STATS:
                    if v[f"x_{s}"] is not None:
                        f[f"lobby_{s}_{b}"] += v[f"x_{s}"] - centre[s]
                    if v[f"rel_{s}"] is not None:
                        f[f"plrel_{s}_{b}"] += v[f"rel_{s}"]
                for s in DEPTH_STATS:
                    if v[f"dev_{s}"] is not None:
                        f[f"depth_{s}_{b}"] += v[f"dev_{s}"]
        n = max(len(side), 1)
        f["rank_d5_mean"] = sum(v["rank_d5"] for v in side) / n
        f["rank_d20_mean"] = sum(v["rank_d20"] for v in side) / n
        f["rank_peak_gap_mean"] = sum(v["rank_peak_gap"] for v in side) / n
        f["raw_party_rate_mean"] = sum(v["party_rate"] for v in side) / n
        f["raw_party_size_mean"] = sum(v["party_size"] for v in side) / n
        f["raw_near_afk_mean"] = sum(v["near_afk"] for v in side) / n
        out[team] = f
    return out
