"""The acceptance gate for in-match models: the logic.

`tools/inmatch_gate.py` is the command line, and docs/INMATCH.md, "How in-match
models are judged", is the prose. This gate exists so that the people who build
a model are not the people who judge it:

* the gate fits its own baselines, on train only;
* it loads its own labels from the development extraction;
* it recomputes every metric from the candidate's predictions;
* it re-runs the candidate's own code, and refits its learner, on inputs it
  has cut and disguised itself: truncated, team-swapped, with labels shuffled,
  and always with fresh match ids and shifted start times.

No metric, label or feature column the candidate supplies is read. What its
declarations are used for, and how each is checked, is listed in
docs/INMATCH.md.

Threat model: carelessness and honest mistakes, not a determined adversary.
Candidate code runs in this process with full access to it.

Two kinds of model are judged:

* **match** (kind A): P(Blue wins the match), at the start of every round.
  Scored against B1, the smoothed score table.
* **round** (kind B): P(the attackers win this round), at fixed moments inside
  a round. Scored against a table of (alive attackers, alive defenders, spike
  planted, time bucket), and at the round start against R1, the economy
  logistic.

The pass rules are the named constants below. They were fixed before any
candidate existed. `judge` applies them; `primary_decision` is the deciding
statistical test, kept pure so the false-PASS simulation exercises exactly it.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from valwr.inmatch import baselines as bl
from valwr.inmatch import split as dsplit
from valwr.inmatch.features import POST_PREFIX, ROUND_START_FEATURES
from valwr.model import evaluate as mev
from valwr.model.holdout import (DEVELOPMENT_END, MIN_VALIDATION_DAYS,
                                 assert_development)

ROOT = Path(__file__).resolve().parent.parent.parent
# Every run is appended here: the repository this module lives in, whatever
# the working directory. Deliberately not configurable from the command line:
# a run on real data that could be sent to a throwaway file would let repeated
# attempts go uncounted.
LEDGER = ROOT / "reports" / "inmatch_gate_ledger.jsonl"
CLI_PATH = ROOT / "tools" / "inmatch_gate.py"
# Candidate files must live here, where test/test_inmatch_sealed.py scans
# them like any other module.
CANDIDATE_DIRS = (ROOT / "tools" / "candidates",
                  Path(__file__).resolve().parent / "candidates")
# A candidate's prediction file, training-id file and prior table must sit
# in the repository or under DATA_HOME, but never under DATA_HOME/data, which
# holds the database and the extraction.
DATA_HOME = Path("D:/valwr")
ARTIFACT_ROOTS = (ROOT, DATA_HOME)
ARTIFACT_EXCLUDED = (DATA_HOME / "data",)

KINDS = ("match", "round")
SMOKE = "smoke"                # ledger kind of a --baseline-only run
DAY = 86_400

# --- Rule 1: the primary test --------------------------------------------
MIN_SE_MULTIPLE = 2.0          # gain must exceed this many SEs
CLOSE_MAX_DIFF = 2             # A: close states have |score difference| <= this
# B: no time bucket's gain below -this many SEs (one-sided). Was 1.0, which
# failed a model with zero true gain in one bucket 17.1% (independent days) to
# 29.5% (AR(0.7)) of the time in the simulation below;
# see BUCKET_WRONG_FAIL_COUNTS for the rate at 2.0.
BUCKET_SE_FLOOR = 2.0
# An addition to the written rules, borrowed from the pre-match gate. With
# fewer calendar days than this the day bootstrap has too few clusters to be
# trusted, and the primary test fails. Validation has 24 days, so it does not
# bind on real data.
MIN_DAYS = MIN_VALIDATION_DAYS
SE_DRAWS = 2000                # bootstrap draws behind every deciding SE
REPORT_DRAWS = 500             # draws behind the reported (non-deciding) SEs

# --- Rule 2: calibration ----------------------------------------------------
ECE_BINS = 10                  # equal-count bins
ECE_MARGIN = 0.005             # candidate ECE may exceed the baseline's by this
# ...and fails only when the excess over the margin is more than this many
# match-clustered bootstrap SEs of (candidate ECE - baseline ECE).
ECE_SE_MULTIPLE = 2.0
ECE_DRAWS = 200

# --- Rules 3, 4 and 6: re-running the candidate ----------------------------
TOLERANCE = 1e-9
NUMERIC_NOISE = 1e-12          # per-row log-loss differences below this are zero
# Consistency and the refit are checked on EVERY validation match, in calls of
# CHUNK_MATCHES matches. Truncation and team swaps are costlier (one call per
# cut), so they use a random sample of validation matches.
CHUNK_MATCHES = 4000
CHECK_MATCHES = {"match": 12, "round": 8}   # matches cut at every round / swapped
CHECK_ROUNDS_B = 3             # B: rounds per sampled match cut at every state
# Every re-run and refit hands the candidate DISGUISED inputs: each match gets
# a fresh random id, and every start time moves earlier by the same whole
# number of weeks (1 to DISGUISE_MAX_WEEKS, drawn per check). Order, gaps, day
# of week and time of day are kept. A model that looks anything up by match id
# or by calendar time gives different predictions, and fails.
DISGUISE_MAX_WEEKS = 52

# --- Rule 5: shuffled labels -----------------------------------------------
# The learner is refitted on train with outcomes permuted within day, and
# again on the complement of each permutation (1 - label). Each refit is
# scored on TRUE validation outcomes by its log-loss gain over a constant (its
# own training base rate). The gate also refits on the true labels (rule 3's
# refit). Every shuffled refit's gain must be at most SHUFFLE_GAIN_SHARE of
# the true refit's gain, plus SHUFFLE_GAIN_FLOOR.
# * An honest learner fitted to shuffled outcomes fits noise: its gain on the
#   true outcomes is small, of either sign, and shrinks as training grows.
#   Measured on the synthetic test data with only 360 training matches, the
#   largest share over 12 refits of each of six honest learners was 0.33;
#   on real data see docs/INMATCH.md (--baseline-only --null-study).
# * A learner that takes outcomes from anywhere but the labels it is handed
#   keeps its full gain: share 1.00 in both halves if it ignores the labels,
#   and 1.00 in one half of every pair if it uses them only for a sign.
# The written rule, "validation AUC 0.5 +/- 0.02", is not used to decide: an
# honest refit's AUC sits anywhere between the best honest feature's AUC and
# 1 minus it (0.23 to 0.77 measured on the synthetic data, up to 0.644 for R1
# on real data), and a pair-mean version is exactly 0.5 for every
# label-symmetric learner, leak or not. AUCs are reported. Rule 5 does NOT
# catch a leaked feature under a label-symmetric learner; rules 3 (no-future,
# consistency, refit) do.
SHUFFLE_PAIRS = 2
SHUFFLE_GAIN_SHARE = 0.5
SHUFFLE_GAIN_FLOOR = 0.002
NULL_STUDY_PAIRS = 5           # pairs per reference learner in --null-study
# The null study trains on a random subset of this many training matches: a
# smaller training set fits noise harder, so the shares it measures are, if
# anything, larger than a full-size learner's. It also bounds memory.
NULL_STUDY_MAX_TRAIN = 20_000

# --- Rule 7: sanity ----------------------------------------------------------
FLAG_AUC = {"match": 0.90, "round": 0.88}   # flagged, not failed
OPENING_AUC_MAX = 0.60         # AUC at 0-0 above this fails (pre-match ceiling)

# --- Rule 6: what may be fitted on validation ---------------------------------
OOF_SCHEMES = ("time-forward", "grouped-k-fold")
PRIOR_SCHEME = "time-forward"

# --- Round states (kind B) ---------------------------------------------------
# The gate defines the states a round model is scored at. The builder supplies
# predictions for exactly these states and may not choose them. The grid
# starts at t = 0 and steps every STATE_STEP_MS of round time, while the round
# is not visibly over by what has happened up to t:
# * one side has lost every player;
# * the spike has been defused;
# * the spike was planted SPIKE_MS or more ago;
# * no plant by t and t is past TIME_LIMIT_MS.
# Each test uses only events at or before t. That makes the grid stable under
# truncation: cutting a round after t never changes which states at or before
# t exist. In development validation, plants fall at or before 100.7 s in
# 99.9% of rounds and kills run to about 147 s.
STATE_STEP_MS = 10_000
STATE_MAX_MS = 150_000
TIME_LIMIT_MS = 100_000
SPIKE_MS = 45_000
ROSTER = 5
TIME_BUCKETS = [(0, 0, "0"), (1, 30_000, "0-30s"), (30_001, 60_000, "30-60s"),
                (60_001, 90_000, "60-90s"), (90_001, 10**9, "90s+")]
K_SITUATION = 50.0             # pseudo-count of each table level toward its parent
_SCALE = 10**7                 # composite (round, time) key; round time < 10^7 ms

# --- The false-PASS self-check ------------------------------------------------
# Eligible development validation matches per calendar day, in order: the 24
# days of [TRAIN_END, VAL_END), read through split.load. The primary test is
# simulated at exactly this shape.
VAL_MATCHES_PER_DAY = (210, 259, 311, 289, 288, 319, 385, 390, 428, 675, 943,
                       1081, 1450, 2237, 1975, 1475, 2112, 2397, 2338, 2511,
                       2915, 2885, 3660, 5307)
SIM_MATCH_SD = 0.03            # per-match noise of the paired gain
SIM_DAY_SD = 0.002             # day effect (stationary sd)
FALSE_PASS_SIMS = 1000
# Simulated, not measured on data: test/test_inmatch_gate.py::test_the_simulated_
# rates_are_the_constants_the_gate_prints re-runs the simulation (zero true
# gain, the real per-day shape, the noise model above, FALSE_PASS_SIMS
# simulations per row) and requires these exact counts. FALSE_PASS_COUNTS:
# how many simulations the primary test PASSed. BUCKET_WRONG_FAIL_COUNTS: on
# the same draws, how many the B bucket floor would FAIL (gain below
# -BUCKET_SE_FLOOR SEs) -- the rate at which a bucket with zero true gain
# fails a model whose other buckets gain. docs/INMATCH.md quotes both, and the
# test checks it does.
FALSE_PASS_COUNTS = {"independent days": 38, "AR(0.7) day effects": 160}
BUCKET_WRONG_FAIL_COUNTS = {"independent days": 32, "AR(0.7) day effects": 136}
FALSE_PASS_RHO = {"independent days": 0.0, "AR(0.7) day effects": 0.7}


def false_pass_text() -> dict[str, str]:
    """The simulated rates as printed: one decimal place of a percent."""
    return {k: f"{n / FALSE_PASS_SIMS:.1%}" for k, n in FALSE_PASS_COUNTS.items()}


def bucket_wrong_fail_text() -> dict[str, str]:
    return {k: f"{n / FALSE_PASS_SIMS:.1%}" for k, n in BUCKET_WRONG_FAIL_COUNTS.items()}


# ---------------------------------------------------------------------------
# The contract


class CandidateError(Exception):
    """The candidate's code could not be run, or returned something unusable."""


@dataclass
class Inputs:
    """What the candidate's code is handed. Always cut by the gate.

    rounds   rows of the `rounds` dataset: keys, round-start columns, and the
             same-round `post_` columns. In a truncated input, the last round's
             `post_` columns are null.
    events   rows of the `events` dataset for the same rounds. In a truncated
             input, the last round holds only events at or before the cut.
    matches  match_id, started_at, map, plus prior_blue when the candidate
             declared a prior. Never the winner or the final score.
    states   the keys to predict: (match_id, round_no) for a match model,
             (match_id, round_no, t_ms) for a round model.

    In every re-run match ids are fresh random strings and start times are
    shifted by whole weeks: use them to join and to order, never to look up.
    """
    rounds: pd.DataFrame
    events: pd.DataFrame
    matches: pd.DataFrame
    states: pd.DataFrame


@dataclass
class Candidate:
    """A model submitted for judgement. See docs/INMATCH.md for the contract.

    predictions        path (.csv or .parquet) or DataFrame. Columns:
                       match_id, round_no, [t_ms for round models], p. Every
                       other column is ignored.
    predict(inputs)    a DataFrame with the state keys and p. Must be the
                       trained model that wrote `predictions`.
    fit(inputs, labels)  returns a new predict-like callable trained on
                       `inputs` with targets taken ONLY from `labels`. The gate
                       calls it on the declared training matches and requires
                       the result to reproduce `predictions`. With components
                       declared in `validation_fitted` it is called as
                       fit(inputs, labels, val_inputs, val_labels).
    stochastic, seed   a learner that draws random numbers must say so and
                       fix its seed: its refit must still reproduce the file.
    train_match_ids    every match id the model was trained on: a list, or a
                       text file with one id per line.
    train_end          the training cutoff the builder used (Unix seconds).
    validation_fitted  [{"name": ..., "scheme": one of OOF_SCHEMES}] for every
                       component fitted on validation data.
    prior              match models only: {"table": path or DataFrame with
                       match_id, p (P(Blue wins)), fitted_through,
                       "scheme": "time-forward"}.
    columns            {"rounds": [...], "events": [...]}: columns the code
                       needs, so the command line can load less.
    notes              free-form. Never read by the gate.
    """
    kind: str
    name: str
    predictions: Any
    predict: Callable | None = None
    fit: Callable | None = None
    train_match_ids: Any = None
    train_end: int | None = None
    validation_fitted: list = field(default_factory=list)
    prior: dict | None = None
    columns: dict | None = None
    notes: dict = field(default_factory=dict)
    stochastic: bool = False
    seed: int | None = None


@dataclass
class DevData:
    """Development data as the gate loads it. Never anything later.

    index   every development match: match_id, started_at, map, winner,
            eligible. Used for labels and to resolve training ids; never
            handed to the candidate.
    rounds  rounds of eligible development matches, every column loaded:
            what the candidate's code is handed (cut by the gate).
    events  events of eligible development matches.
    frames  split -> `features.RoundFrame` holding BASELINE_FEATURES and
            BASELINE_LABELS. The baselines read only these, built by
            valwr.inmatch.features from feature names (features.load from
            disk, features.from_matches in tests).
    """
    index: pd.DataFrame
    rounds: pd.DataFrame
    events: pd.DataFrame
    frames: dict = field(default_factory=dict)
    # "development" only when built by load_development, which needs a run
    # token from start_run (a ledger line). Anything else is synthetic.
    origin: str = "synthetic"
    token: Any = None


@dataclass
class Requirement:
    name: str
    rule: str
    status: str                # PASS, FAIL, FLAG (reported, passes), NOT RUN
    detail: str
    numbers: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status in ("PASS", "FLAG")


@dataclass
class Result:
    kind: str
    candidate: str
    requirements: list
    baseline: dict
    report: list
    check_seed: int
    ignored: list = field(default_factory=list)

    @property
    def verdict(self) -> str:
        return "PASS" if self.requirements and all(r.ok for r in self.requirements) \
            else "FAIL"


KEYS = {"match": ["match_id", "round_no"], "round": ["match_id", "round_no", "t_ms"]}


# ---------------------------------------------------------------------------
# Metrics


def log_loss_rows(p, y) -> np.ndarray:
    return bl._row_terms(np.asarray(p, np.float64), np.asarray(y, np.float64))["log_loss"]


def ece_equal_count(y, p, bins: int = ECE_BINS) -> float:
    """Expected calibration error over `bins` equal-count bins of p."""
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    if not len(p):
        return float("nan")
    order = np.argsort(p, kind="stable")
    return float(sum(len(c) / len(p) * abs(y[c].mean() - p[c].mean())
                     for c in np.array_split(order, min(bins, len(p))) if len(c)))


def primary_decision(d, started_at, *, boot: int = SE_DRAWS,
                     seed: int = 0) -> tuple[bool, dict]:
    """Rule 1 on per-row gains `d` (baseline loss minus candidate loss, so
    positive means the candidate is better).

    PASS when the mean gain exceeds MIN_SE_MULTIPLE times the larger of the
    day and 7-day moving-block bootstrap SEs, over at least MIN_DAYS days.
    Every row of a match shares the match's start time, so resampling days
    keeps each match whole.
    """
    d = np.asarray(d, np.float64)
    t = np.asarray(started_at, np.int64)
    if not len(d):
        return False, {"gain": float("nan"), "se": float("nan"), "se_day": float("nan"),
                       "se_block": float("nan"), "n_days": 0, "span_days": 0, "n": 0}
    c = mev.cluster_mean_se(d, t, draws=boot, seed=seed)
    gain = float(d.mean())
    ok = bool(c["n_days"] >= MIN_DAYS and np.isfinite(c["se"])
              and gain > MIN_SE_MULTIPLE * c["se"])
    return ok, {"gain": gain, **c, "n": int(len(d))}


def _ar_day_effects(rng, days: int, rho: float, sd: float) -> np.ndarray:
    e = np.empty(days)
    e[0] = rng.normal(0, sd)
    for i in range(1, days):
        e[i] = rho * e[i - 1] + rng.normal(0, sd * np.sqrt(1 - rho ** 2))
    return e


def simulate_zero_gain(rho: float, sims: int = FALSE_PASS_SIMS, *,
                       per_day=VAL_MATCHES_PER_DAY, boot: int = SE_DRAWS) -> tuple[int, int]:
    """On `sims` zero-gain validation slices: how many the primary test
    PASSes, and how many the bucket floor FAILs (gain below -BUCKET_SE_FLOOR
    SEs, the same SE).

    Each slice has the real validation shape: per_day[i] matches on day i, one
    paired gain per match. The gain is an AR(rho) day effect (stationary sd
    SIM_DAY_SD) plus per-match noise (sd SIM_MATCH_SD), mean zero. A
    simulation under these assumptions, not a measurement on data.
    """
    counts = np.asarray(per_day, np.int64)
    t0 = dsplit.boundaries().train_end
    t = t0 + np.repeat(np.arange(len(counts)), counts) * DAY + 3600
    passes = floor_fails = 0
    for i in range(sims):
        rng = np.random.default_rng(i)
        e = _ar_day_effects(rng, len(counts), rho, SIM_DAY_SD)
        d = np.repeat(e, counts) + rng.normal(0, SIM_MATCH_SD, int(counts.sum()))
        ok, info = primary_decision(d, t, boot=boot)
        passes += ok
        floor_fails += bool(info["gain"] < -BUCKET_SE_FLOOR * info["se"])
    return int(passes), int(floor_fails)


def simulate_false_passes(rho: float, sims: int = FALSE_PASS_SIMS, **kw) -> int:
    return simulate_zero_gain(rho, sims, **kw)[0]


def _auc(y, p) -> float:
    return bl.auc(np.asarray(y, np.float64), np.asarray(p, np.float64))


# ---------------------------------------------------------------------------
# Round states (kind B): the grid, and what the gate knows at each state


def _played(rounds: pd.DataFrame) -> pd.DataFrame:
    keep = (rounds["post_played"].astype(bool)
            & rounds["post_winner"].notna()).to_numpy(bool)
    r = rounds.loc[keep]
    return pd.DataFrame({
        "match_id": bl._obj(r["match_id"]),
        "round_no": r["round_no"].to_numpy(np.int64),
        "started_at": r["started_at"].to_numpy(np.int64),
        "attacker": bl._obj(r["attacker"]),
        "y": (bl._obj(r["post_winner"]) == bl._obj(r["attacker"])).astype(np.int8),
        "att_score": np.where(bl._obj(r["attacker"]) == "Blue",
                              r["score_blue_before"], r["score_red_before"]).astype(np.int64),
        "def_score": np.where(bl._obj(r["attacker"]) == "Blue",
                              r["score_red_before"], r["score_blue_before"]).astype(np.int64),
    })


@dataclass
class _Clock:
    """Per played round: first-death times per side, first plant and defuse."""
    keys: pd.MultiIndex
    att_dead: np.ndarray
    def_dead: np.ndarray
    plant: np.ndarray
    defuse: np.ndarray

    @classmethod
    def build(cls, played: pd.DataFrame, events: pd.DataFrame) -> "_Clock":
        """`played`: one row per round, with match_id and round_no. The
        victim's side comes from each event's own `attacker` column."""
        keys = pd.MultiIndex.from_arrays([bl._obj(played["match_id"]),
                                          played["round_no"].to_numpy(np.int64)])
        n = len(keys)
        plant = np.full(n, np.inf)
        defuse = np.full(n, np.inf)
        empty = np.zeros(0, np.int64)
        if not len(events) or not n:
            return cls(keys, empty, empty, plant, defuse)
        kind = bl._obj(events["kind"])
        sel = _isin(kind, ["kill", "plant", "defuse"])
        ev = events.loc[sel]
        kind = kind[sel]
        rid = keys.get_indexer(pd.MultiIndex.from_arrays(
            [bl._obj(ev["match_id"]), ev["round_no"].to_numpy(np.int64)]))
        t = pd.to_numeric(ev["t_ms"], errors="coerce").to_numpy(np.float64)
        t = np.where(np.isfinite(t), np.clip(t, 0, _SCALE - 1), _SCALE - 1)
        ok = rid >= 0
        for name, arr in (("plant", plant), ("defuse", defuse)):
            m = ok & (kind == name)
            np.minimum.at(arr, rid[m], t[m])
        m = ok & (kind == "kill")
        victim_att = bl._obj(ev["victim_team"])[m] == bl._obj(ev["attacker"])[m]
        slot = pd.to_numeric(ev["victim_slot"], errors="coerce").to_numpy(np.float64)[m]
        # A kill with no victim slot counts as its own victim.
        slot = np.where(np.isfinite(slot), slot, -1.0 - np.arange(m.sum()))
        k = pd.DataFrame({"rid": rid[m], "att": victim_att, "slot": slot, "t": t[m]})
        k = k.sort_values("t", kind="stable").drop_duplicates(["rid", "att", "slot"])
        key = k["rid"].to_numpy(np.int64) * _SCALE + k["t"].to_numpy(np.int64)
        att = k["att"].to_numpy(bool)
        return cls(keys, np.sort(key[att]), np.sort(key[~att]), plant, defuse)

    def situation(self, rid: np.ndarray, t: np.ndarray) -> dict:
        rid = np.asarray(rid, np.int64)
        t = np.asarray(t, np.int64)
        base = rid * _SCALE
        q = base + t

        def dead(keys):
            return (np.searchsorted(keys, q, "right")
                    - np.searchsorted(keys, base, "left"))
        aa = np.clip(ROSTER - dead(self.att_dead), 0, ROSTER)
        ad = np.clip(ROSTER - dead(self.def_dead), 0, ROSTER)
        pt = self.plant[rid]
        planted = pt <= t
        over = ((aa == 0) | (ad == 0) | (self.defuse[rid] <= t)
                | (pt + SPIKE_MS <= t) | (~planted & (t > TIME_LIMIT_MS)))
        return {"alive_att": aa, "alive_def": ad, "planted": planted, "over": over}


def time_bucket(t_ms) -> np.ndarray:
    return bl.bucket(np.asarray(t_ms, np.int64), TIME_BUCKETS)


def state_situation(events: pd.DataFrame, states: pd.DataFrame) -> pd.DataFrame:
    """alive_att, alive_def, planted and t_bucket at each state, row-aligned
    with `states` (match_id, round_no, t_ms). Uses only events at or before
    each state's time and no `post_` column, so it is safe inside a candidate's
    predict and gives the same answer on truncated input. It is the gate's own
    situation computation, offered to builders."""
    st = pd.DataFrame({"match_id": bl._obj(states["match_id"]),
                       "round_no": states["round_no"].to_numpy(np.int64),
                       "t_ms": states["t_ms"].to_numpy(np.int64)})
    rounds = st.drop_duplicates(["match_id", "round_no"]).reset_index(drop=True)
    clock = _Clock.build(rounds, events)
    rid = clock.keys.get_indexer(pd.MultiIndex.from_arrays([st["match_id"],
                                                            st["round_no"]]))
    s = clock.situation(rid, st["t_ms"].to_numpy())
    return pd.DataFrame({"alive_att": s["alive_att"], "alive_def": s["alive_def"],
                         "planted": s["planted"], "t_bucket": time_bucket(st["t_ms"])})


def round_state_grid(rounds: pd.DataFrame, events: pd.DataFrame, *,
                     chunk: int = 200_000) -> pd.DataFrame:
    """The states a round model is scored at, and what the gate knows there.

    Public so that builders produce their prediction file on exactly these
    keys: match_id, round_no, t_ms. The other columns are the gate's own
    situation features: alive_att, alive_def, planted, t_bucket, the label y
    (attackers won the round), and the round-start score.
    """
    played = _played(rounds)
    clock = _Clock.build(played, events)
    times = np.arange(0, STATE_MAX_MS + 1, STATE_STEP_MS, dtype=np.int64)
    parts = []
    for lo in range(0, len(played), chunk):
        rid = np.repeat(np.arange(lo, min(lo + chunk, len(played))), len(times))
        t = np.tile(times, min(chunk, len(played) - lo))
        s = clock.situation(rid, t)
        keep = ~s["over"]
        parts.append(pd.DataFrame({
            "rid": rid[keep], "t_ms": t[keep], "alive_att": s["alive_att"][keep],
            "alive_def": s["alive_def"][keep], "planted": s["planted"][keep]}))
    g = (pd.concat(parts, ignore_index=True) if parts else
         pd.DataFrame({"rid": [], "t_ms": [], "alive_att": [], "alive_def": [],
                       "planted": []}))
    rid = g["rid"].to_numpy(np.int64)
    out = pd.DataFrame({
        "match_id": played["match_id"].to_numpy()[rid],
        "round_no": played["round_no"].to_numpy()[rid],
        "t_ms": g["t_ms"].to_numpy(np.int64),
        "started_at": played["started_at"].to_numpy()[rid],
        "alive_att": g["alive_att"].to_numpy(np.int64),
        "alive_def": g["alive_def"].to_numpy(np.int64),
        "planted": g["planted"].to_numpy(bool),
        "y": played["y"].to_numpy()[rid],
        "att_score": played["att_score"].to_numpy()[rid],
        "def_score": played["def_score"].to_numpy()[rid],
    })
    out["t_bucket"] = time_bucket(out["t_ms"])
    return out


@dataclass
class SituationTable:
    """P(attackers win) by (alive attackers, alive defenders, planted, time
    bucket). Each cell shrinks toward (alive difference, planted, bucket),
    which shrinks toward (planted, bucket), which shrinks toward the global
    rate. Every pseudo-count is K_SITUATION."""
    k: float = K_SITUATION
    levels: list = field(default_factory=list)
    global_rate: float = 0.5

    LEVEL_KEYS = (("planted", "t_bucket"), ("adiff", "planted", "t_bucket"),
                  ("alive_att", "alive_def", "planted", "t_bucket"))

    @staticmethod
    def _frame(s: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"alive_att": s["alive_att"].to_numpy(np.int64),
                             "alive_def": s["alive_def"].to_numpy(np.int64),
                             "adiff": (s["alive_att"] - s["alive_def"]).to_numpy(np.int64),
                             "planted": s["planted"].to_numpy(bool),
                             "t_bucket": bl._obj(s["t_bucket"])})

    def fit(self, states: pd.DataFrame, y) -> "SituationTable":
        f = self._frame(states)
        f["y"] = np.asarray(y, np.float64)
        self.global_rate = float(f["y"].mean()) if len(f) else 0.5
        self.levels = []
        for keys in self.LEVEL_KEYS:
            g = f.groupby(list(keys))["y"].agg(["size", "sum"]).reset_index()
            self.levels.append((keys, g))
        return self

    def predict(self, states: pd.DataFrame) -> np.ndarray:
        f = self._frame(states)
        p = np.full(len(f), self.global_rate)
        for keys, g in self.levels:
            m = f[list(keys)].merge(g, on=list(keys), how="left")
            n = m["size"].fillna(0).to_numpy(np.float64)
            s = m["sum"].fillna(0).to_numpy(np.float64)
            p = (s + self.k * p) / (n + self.k)
        return p


# ---------------------------------------------------------------------------
# Preparing what the gate scores


def _isin(values, ids) -> np.ndarray:
    """Hash-based membership. np.isin on object arrays compares every pair
    (about two hours for 3.4 million rounds against 200,000 match ids)."""
    ids = list(ids) if isinstance(ids, (set, frozenset)) else ids
    return pd.Series(bl._obj(values)).isin(bl._obj(ids)).to_numpy(bool)


def _split_of(df: pd.DataFrame) -> np.ndarray:
    t = df["started_at"].to_numpy(np.int64)
    return dsplit.boundaries().slices(t) if len(t) else np.zeros(0, object)


def _with_split(df: pd.DataFrame) -> pd.DataFrame:
    t = df["started_at"].to_numpy(np.int64)
    assert_development(t, "in-match gate row")
    if len(t) and int(t.max()) >= DEVELOPMENT_END:   # belt and braces
        raise ValueError("the in-match gate was handed a row at or after DEVELOPMENT_END")
    return df.assign(split=dsplit.boundaries().slices(t))


@dataclass
class _Prepared:
    kind: str
    index: pd.DataFrame          # all development matches, with split
    rounds: pd.DataFrame
    events: pd.DataFrame
    matches: pd.DataFrame        # what the candidate may see about a match
    states: dict                 # split -> gate state table (keys, labels, groups)
    base: dict                   # split -> baseline p aligned to states[split]
    baseline_model: dict


BASELINE_FEATURES = bl.ROUND_INPUTS
BASELINE_LABELS = bl.LABEL_COLS


def _match_states(frame, index: pd.DataFrame) -> pd.DataFrame:
    s = bl.score_states(frame, index)
    s["match_id"] = bl._obj(s["match_id"])
    s["round_no"] = s["round_no"].to_numpy(np.int64)
    s["blue_view"] = bl.perspective_is_blue(s["match_id"])
    s["diff"] = (s["own"] - s["opp"]).to_numpy(np.int64)
    return s


def prepare(kind: str, data: DevData) -> _Prepared:
    """Fit the baseline on train and build the gate's own state tables."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    index = _with_split(data.index)
    eligible = index[index["eligible"].astype(bool)] if "eligible" in index else index
    rounds = _with_split(data.rounds)
    events = _with_split(data.events) if len(data.events) else data.events
    rounds = rounds[_isin(rounds["match_id"], eligible["match_id"])]
    matches = pd.DataFrame({"match_id": bl._obj(eligible["match_id"]),
                            "started_at": eligible["started_at"].to_numpy(np.int64),
                            "map": bl._obj(eligible["map"])})
    missing = [sp for sp in ("train", "val", "test") if sp not in data.frames]
    if missing:
        raise ValueError(f"DevData.frames lacks RoundFrames for {missing}")

    def frame_rows(sp):
        """The split's RoundFrame as loaded, unfiltered. score_states keeps
        only matches in the eligible index, and the callers keep only rows
        whose start time falls in the split (a frame built by from_matches
        carries no split column)."""
        return data.frames[sp]

    states, base, model = {}, {}, {}
    if kind == "match":
        for sp in ("train", "val", "test"):
            s = _match_states(frame_rows(sp), eligible)
            states[sp] = s[_split_of(s) == sp].reset_index(drop=True)
        tr = states["train"]
        b1 = bl.ScoreTable().fit(tr["own"].to_numpy(), tr["opp"].to_numpy(),
                                 tr["attacking"].to_numpy(), tr["map"].to_numpy(),
                                 tr["y"].to_numpy())
        model["B1"] = b1
        for sp in ("val", "test"):
            st = states[sp]
            base[sp] = b1.predict_frame(st) if len(st) else np.zeros(0)
    else:
        for sp in ("train", "val", "test"):
            r = rounds[rounds["split"] == sp]
            e = events[events["split"] == sp] if len(events) else events
            states[sp] = round_state_grid(r, e)
        table = SituationTable().fit(states["train"], states["train"]["y"])
        rtr = bl.round_rows(frame_rows("train"))
        r1 = bl.EconLogit().fit(rtr[_split_of(rtr) == "train"])
        model["table"], model["R1"] = table, r1
        for sp in ("val", "test"):
            st = states[sp]
            p = table.predict(st) if len(st) else np.zeros(0)
            rr = bl.round_rows(frame_rows(sp))
            rr = rr[_split_of(rr) == sp]
            if len(rr) and len(st):
                q = pd.DataFrame({"match_id": bl._obj(rr["match_id"]),
                                  "round_no": rr["round_no"].to_numpy(np.int64),
                                  "r1": r1.predict(rr)})
                r1p = st[["match_id", "round_no"]].merge(
                    q, on=["match_id", "round_no"], how="left")["r1"].to_numpy()
                start = st["t_ms"].to_numpy() == 0
                p = np.where(start, r1p, p)
            base[sp] = p
    return _Prepared(kind, index, rounds, events, matches, states, base, model)


# ---------------------------------------------------------------------------
# Reading the candidate's predictions


def _read_table(src) -> pd.DataFrame:
    if isinstance(src, pd.DataFrame):
        return src.copy()
    path = confine(src, "file")
    if path.suffix == ".csv":
        return pd.read_csv(path, dtype={"match_id": str})
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    raise CandidateError(f"predictions must be .csv or .parquet, not {path.name}")


def _normalise_keys(df: pd.DataFrame, keys: list) -> pd.DataFrame:
    out = pd.DataFrame({"match_id": df["match_id"].astype(str).to_numpy(dtype=object)})
    for k in keys[1:]:
        v = pd.to_numeric(df[k], errors="coerce")
        if v.isna().any() or (v != np.round(v)).any():
            raise CandidateError(f"{k} must be integers")
        out[k] = v.to_numpy(np.int64)
    return out


def read_predictions(src, kind: str) -> tuple[pd.DataFrame, list[str]]:
    """The candidate's predictions, keyed, and the columns it was ignored on."""
    df = _read_table(src)
    keys = KEYS[kind]
    missing = [c for c in keys + ["p"] if c not in df.columns]
    if missing:
        raise CandidateError(f"predictions lack {missing}")
    ignored = [c for c in df.columns if c not in keys + ["p"]]
    out = _normalise_keys(df, keys)
    out["p"] = pd.to_numeric(df["p"], errors="coerce").to_numpy(np.float64)
    return out, ignored


def _align(states: pd.DataFrame, preds: pd.DataFrame, keys: list) -> np.ndarray:
    """p for every row of `states` (NaN where the candidate gave none)."""
    left = states[keys].reset_index(drop=True)
    return left.merge(preds[keys + ["p"]], on=keys, how="left")["p"].to_numpy(np.float64)


def _ids(src) -> list[str]:
    if src is None:
        return []
    if isinstance(src, (str, Path)):
        text = confine(src, "training-id file").read_text(encoding="utf-8")
        return [x.strip() for x in text.splitlines() if x.strip()]
    return [str(x) for x in src]


# ---------------------------------------------------------------------------
# Re-running the candidate on inputs the gate cuts


def _plain(df: pd.DataFrame) -> pd.DataFrame:
    """Categoricals as objects. Same-round post_ columns in dtypes that can
    hold a null: bool -> "boolean", integer -> float."""
    out = df.copy()
    for c in out.columns:
        s = out[c]
        if isinstance(s.dtype, pd.CategoricalDtype) or (
                s.dtype != object and pd.api.types.is_string_dtype(s.dtype)):
            out[c] = pd.Series(bl._obj(s), index=out.index, dtype=object)
            s = out[c]
        if c.startswith(POST_PREFIX):
            if s.dtype == bool:
                out[c] = s.astype("boolean")
            elif pd.api.types.is_integer_dtype(s.dtype):
                out[c] = s.astype(np.float64)
    return out


class _Pool:
    """The gate's frames, cut per match for re-running the candidate."""

    def __init__(self, prep: _Prepared, matches: pd.DataFrame):
        self.prep = prep
        self.matches = matches
        self.r_by = prep.rounds.groupby(bl._obj(prep.rounds["match_id"])).indices
        self.e_by = (prep.events.groupby(bl._obj(prep.events["match_id"])).indices
                     if len(prep.events) else {})
        self.m_by = matches.groupby(bl._obj(matches["match_id"])).indices

    def raw(self, mids, states: pd.DataFrame) -> Inputs:
        rp = np.concatenate([self.r_by.get(m, np.zeros(0, np.int64)) for m in mids])
        ep = np.concatenate([self.e_by.get(m, np.zeros(0, np.int64)) for m in mids]) \
            if self.e_by else np.zeros(0, np.int64)
        mp = np.concatenate([self.m_by.get(m, np.zeros(0, np.int64)) for m in mids])
        r = self.prep.rounds.iloc[np.sort(rp)].drop(columns="split").reset_index(drop=True)
        e = (self.prep.events.iloc[np.sort(ep)].drop(columns="split", errors="ignore")
             .reset_index(drop=True))
        m = self.matches.iloc[np.sort(mp)].reset_index(drop=True)
        for df in (r, e, m):
            for c in df.select_dtypes("category"):
                df[c] = df[c].cat.remove_unused_categories()
        return Inputs(r, e, m, states.reset_index(drop=True).copy())

    def plain(self, mids, states) -> Inputs:
        x = self.raw(mids, states)
        return Inputs(_plain(x.rounds), _plain(x.events), _plain(x.matches), x.states)


def _truncate(x: Inputs, r: int, t: int | None) -> Inputs:
    """The match as known at the start of round r (t None), or at time t of
    round r: earlier rounds whole, round r's post_ columns null, round r's
    events only up to t, nothing later."""
    rounds = x.rounds[x.rounds["round_no"] <= r].copy()
    cur = (rounds["round_no"] == r).to_numpy()
    for c in rounds.columns:
        if c.startswith(POST_PREFIX):
            rounds.loc[cur, c] = None
    rn = x.events["round_no"].to_numpy() if len(x.events) else np.zeros(0)
    if t is None:
        ekeep = rn < r
        skeep = x.states["round_no"].to_numpy() <= r
    else:
        et = pd.to_numeric(x.events["t_ms"], errors="coerce").to_numpy() \
            if len(x.events) else np.zeros(0)
        ekeep = (rn < r) | ((rn == r) & (et <= t))
        sr = x.states["round_no"].to_numpy()
        skeep = (sr < r) | ((sr == r) & (x.states["t_ms"].to_numpy() <= t))
    return Inputs(rounds.reset_index(drop=True),
                  x.events[ekeep].reset_index(drop=True) if len(x.events) else x.events,
                  x.matches.copy(), x.states[skeep].reset_index(drop=True))


@dataclass
class _Disguise:
    """Fresh match ids and start times shifted by whole weeks, applied the
    same way to every frame of an input, and to labels."""
    ids: dict
    shift: int

    @classmethod
    def make(cls, all_ids, rng) -> "_Disguise":
        ids = list(dict.fromkeys(str(m) for m in all_ids))
        new: list[str] = []
        seen: set[str] = set()
        while len(new) < len(ids):
            for v in rng.integers(0, 2**62, size=len(ids) - len(new)):
                t = f"g{int(v):016x}"
                if t not in seen:
                    seen.add(t)
                    new.append(t)
        weeks = int(rng.integers(1, DISGUISE_MAX_WEEKS + 1))
        return cls(dict(zip(ids, new)), -7 * DAY * weeks)

    def _ids_of(self, s: pd.Series) -> pd.Series:
        if isinstance(s.dtype, pd.CategoricalDtype):
            return s.cat.rename_categories([self.ids[str(c)] for c in s.cat.categories])
        codes, uniq = pd.factorize(pd.Series(bl._obj(s)))
        new = np.array([self.ids[str(u)] for u in uniq], dtype=object)
        out = new[codes] if len(codes) else np.zeros(0, object)
        return pd.Series(out, index=s.index, dtype=object)

    def frame(self, df):
        if not isinstance(df, pd.DataFrame) or not len(df):
            return df
        upd = {}
        if "match_id" in df.columns:
            upd["match_id"] = self._ids_of(df["match_id"])
        if "started_at" in df.columns and self.shift:
            upd["started_at"] = df["started_at"] + self.shift
        return df.assign(**upd) if upd else df

    def inputs(self, x: Inputs) -> Inputs:
        return Inputs(self.frame(x.rounds), self.frame(x.events), self.frame(x.matches),
                      self.frame(x.states))


def _swap_token(name: str) -> str:
    return "_".join({"blue": "red", "red": "blue"}.get(t, t) for t in name.split("_"))


def _swap_values(df: pd.DataFrame) -> pd.DataFrame:
    out = df.rename(columns={c: _swap_token(c) for c in df.columns})
    for c in out.columns:
        s = out[c]
        if s.dtype == object or pd.api.types.is_string_dtype(s.dtype) \
                or isinstance(s.dtype, pd.CategoricalDtype):
            v = s.to_numpy(dtype=object)
            out[c] = pd.Series(np.where(v == "Blue", "Red", np.where(v == "Red", "Blue", v)),
                               index=out.index, dtype=object)
    return out


def swap_teams(x: Inputs) -> Inputs:
    """Blue and Red exchanged everywhere a team is named or keyed, and the
    declared prior replaced by 1 - prior. Roster slots are not renumbered."""
    m = x.matches.copy()
    if "prior_blue" in m:
        m["prior_blue"] = 1.0 - m["prior_blue"].to_numpy(np.float64)
    return Inputs(_swap_values(x.rounds), _swap_values(x.events) if len(x.events)
                  else x.events, m, x.states.copy())


def _run(fn, x: Inputs, keys: list) -> np.ndarray:
    """Call a candidate predictor; p aligned to x.states, or CandidateError."""
    if fn is None:
        raise CandidateError("no predict callable supplied")
    want = x.states[keys].copy()
    try:
        out = fn(x)
    except (Exception, SystemExit) as e:     # the candidate's failure, not the gate's
        raise CandidateError(f"{type(e).__name__}: {e}") from e
    if not isinstance(out, pd.DataFrame) or not {*keys, "p"} <= set(out.columns):
        raise CandidateError(f"predict must return a DataFrame with {keys + ['p']}")
    got = _normalise_keys(out, keys)
    got["p"] = pd.to_numeric(out["p"], errors="coerce").to_numpy(np.float64)
    if got.duplicated(keys).any():
        raise CandidateError("predict returned duplicate states")
    want["match_id"] = want["match_id"].astype(str).to_numpy(dtype=object)
    p = _align(want, got, keys)
    if np.isnan(p).any():
        raise CandidateError(f"predict gave no finite p for {int(np.isnan(p).sum())} "
                             f"of {len(p)} states")
    return p


def _model_callable(model):
    if callable(model):
        return model
    if hasattr(model, "predict"):
        return model.predict
    raise CandidateError("fit must return a callable or an object with .predict")


# ---------------------------------------------------------------------------
# The judgement


def _req(name, rule, ok, detail, status=None, **numbers) -> Requirement:
    return Requirement(name, rule, status or ("PASS" if ok else "FAIL"), detail, numbers)


def _not_run(names_rules, why) -> list[Requirement]:
    return [Requirement(n, r, "NOT RUN", why) for n, r in names_rules]


ALL_REQUIREMENTS = (("predictions", "contract"), ("slice", "6"), ("declared", "6"),
                    ("consistency", "3"), ("no_future", "3"), ("antisymmetry", "4"),
                    ("refit", "3"), ("shuffled", "5"), ("opening", "7"), ("sanity", "7"),
                    ("calibration", "2"), ("primary", "1"))


def _sample(ids, k: int, rng) -> list:
    ids = sorted(set(ids))
    if len(ids) <= k:
        return ids
    return [ids[i] for i in sorted(rng.choice(len(ids), size=k, replace=False))]


def _permute_within_day(y: np.ndarray, day: np.ndarray, rng) -> np.ndarray:
    by_day = np.argsort(day, kind="stable")
    shuffled = np.lexsort((rng.random(len(day)), day))
    out = np.empty_like(y)
    out[by_day] = y[shuffled]
    return out


def _max_abs(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if not len(a):
        return 0.0
    d = np.abs(a - b)
    return float("inf") if np.isnan(d).any() else float(d.max())


def _rerun_all(fn, pool: "_Pool", states: pd.DataFrame, keys: list,
               disguise: "_Disguise") -> np.ndarray:
    """`fn` on every match of `states` (disguised, CHUNK_MATCHES at a time);
    p aligned to the rows of `states`."""
    out = np.full(len(states), np.nan)
    by = states.groupby(bl._obj(states["match_id"]), sort=True).indices
    mids = list(by)
    for lo in range(0, len(mids), CHUNK_MATCHES):
        part = mids[lo:lo + CHUNK_MATCHES]
        rows = np.concatenate([by[m] for m in part])
        st = states.iloc[rows][keys]
        out[rows] = _run(fn, disguise.inputs(pool.raw(part, st)), keys)
    return out


def _call_fit(fit, *args):
    try:
        return _model_callable(fit(*args))
    except CandidateError:
        raise
    except (Exception, SystemExit) as e:     # the candidate's fit raised or exited
        raise CandidateError(f"fit raised {type(e).__name__}: {e}") from e


@dataclass
class _Learning:
    """What the gate hands the candidate's learner: the declared training
    matches with their true labels, and validation (to predict on)."""
    x_tr: Inputs
    lab_tr: pd.DataFrame
    day_tr: np.ndarray
    x_val: Inputs
    lab_val: pd.DataFrame
    day_val: np.ndarray


def _labels_for(prep: "_Prepared", kind: str, mids) -> tuple[pd.DataFrame, np.ndarray]:
    mids = set(mids)
    if kind == "match":
        idx = prep.index[_isin(prep.index["match_id"], mids)]
        if "eligible" in idx:
            idx = idx[idx["eligible"].astype(bool)]
        lab = pd.DataFrame({"match_id": bl._obj(idx["match_id"]),
                            "y": (bl._obj(idx["winner"]) == "Blue").astype(np.int8)})
        day = idx["started_at"].to_numpy(np.int64) // DAY
    else:
        st = pd.concat([prep.states[sp] for sp in ("train", "val", "test")],
                       ignore_index=True)
        st = st[_isin(st["match_id"], mids)].drop_duplicates(["match_id", "round_no"])
        lab = pd.DataFrame({"match_id": bl._obj(st["match_id"]),
                            "round_no": st["round_no"].to_numpy(np.int64),
                            "y": st["y"].to_numpy(np.int8)})
        day = st["started_at"].to_numpy(np.int64) // DAY
    return lab.reset_index(drop=True), day


def _inputs_for(prep: "_Prepared", matches: pd.DataFrame, mids, keys,
                states: pd.DataFrame | None = None) -> Inputs:
    mids = set(mids)
    r = prep.rounds[_isin(prep.rounds["match_id"], mids)].drop(columns="split")
    ev = prep.events
    e = ev[_isin(ev["match_id"], mids)].drop(columns="split", errors="ignore") \
        if len(ev) else ev
    if states is None:
        st = pd.concat([prep.states[sp] for sp in ("train", "val", "test")],
                       ignore_index=True)
        states = st[_isin(st["match_id"], mids)]
    m = matches[_isin(matches["match_id"], mids)]
    return Inputs(r.reset_index(drop=True), e.reset_index(drop=True) if len(e) else e,
                  m.reset_index(drop=True), states[keys].reset_index(drop=True))


def _learning(prep, matches, kind, keys, train_ids) -> _Learning:
    eligible = set(bl._obj(prep.matches["match_id"]))
    tr = [m for m in train_ids if m in eligible]
    val_ids = list(pd.unique(bl._obj(prep.states["val"]["match_id"])))
    lab_tr, day_tr = _labels_for(prep, kind, tr)
    lab_val, day_val = _labels_for(prep, kind, val_ids)
    return _Learning(_inputs_for(prep, matches, tr, keys), lab_tr, day_tr,
                     _inputs_for(prep, matches, val_ids, keys, prep.states["val"]),
                     lab_val, day_val)


def judge(cand: Candidate, data: DevData, *, check_seed: int = 0,
          boot: int = SE_DRAWS, report_draws: int = REPORT_DRAWS,
          prepared: _Prepared | None = None) -> Result:
    """Every requirement, decided by the gate from its own data."""
    kind = cand.kind
    if kind not in KINDS:
        raise ValueError(f"candidate kind must be one of {KINDS}, not {kind!r}")
    if getattr(data, "origin", "synthetic") != "synthetic":
        _require_token(getattr(data, "token", None))
    prep = prepared or prepare(kind, data)
    keys = KEYS[kind]
    reqs: list[Requirement] = []
    rng = np.random.default_rng(check_seed)
    val, test = prep.states["val"], prep.states["test"]
    all_ids = bl._obj(prep.index["match_id"])

    # --- the predictions file (the contract) -----------------------------
    try:
        preds, ignored = read_predictions(cand.predictions, kind)
    except (CandidateError, OSError, ValueError) as e:
        return Result(kind, cand.name, [_req("predictions", "contract", False,
                                             f"unreadable: {e}")]
                      + _not_run(ALL_REQUIREMENTS[1:], "predictions unreadable"),
                      {}, [], check_seed)
    problems = []
    dup = int(preds.duplicated(keys).sum())
    if dup:
        problems.append(f"{dup:,} duplicate states")
    bad_p = int((~np.isfinite(preds["p"]) | (preds["p"] < 0) | (preds["p"] > 1)).sum())
    if bad_p:
        problems.append(f"{bad_p:,} p values not in [0, 1]")
    foreign = int((~_isin(preds["match_id"], all_ids)).sum())
    if foreign:
        problems.append(f"{foreign:,} rows for matches that are not development "
                        f"matches; predictions are accepted for development "
                        f"matches only")
    preds = preds.drop_duplicates(keys)
    p_val = _align(val, preds, keys)
    p_test = _align(test, preds, keys) if len(test) else np.zeros(0)
    miss = int(np.isnan(p_val).sum())
    if miss:
        problems.append(f"{miss:,} of {len(val):,} validation states have no "
                        f"prediction")
    if not len(val):
        problems.append("no validation states")
    reqs.append(_req("predictions", "contract", not problems,
                     "; ".join(problems) or
                     f"{len(val):,} validation states covered"
                     + (f"; ignored candidate columns {ignored}" if ignored else ""),
                     n_val_states=len(val), ignored_columns=ignored))
    if problems:
        return Result(kind, cand.name, reqs + _not_run(ALL_REQUIREMENTS[1:],
                                                       "predictions failed the contract"),
                      {}, [], check_seed, ignored)

    # Gate-owned labels and views. Built before any candidate code runs.
    y_val = val["y"].to_numpy(np.float64)
    t_val = val["started_at"].to_numpy(np.int64)
    b_val = prep.base["val"]
    if kind == "match":
        blue = val["blue_view"].to_numpy(bool)
        c_val = np.where(blue, p_val, 1 - p_val)      # the perspective team's p
        primary_rows = np.abs(val["diff"].to_numpy()) <= CLOSE_MAX_DIFF
        opening = val["round_no"].to_numpy() == 0
        band_rows = primary_rows
    else:
        blue = None
        c_val = p_val
        primary_rows = np.ones(len(val), bool)
        opening = (val["round_no"].to_numpy() == 0) & (val["t_ms"].to_numpy() == 0)
        band_rows = val["t_ms"].to_numpy() == 0

    # --- rule 6a: training matches, checked against the gate's own index ---
    bounds = dsplit.boundaries()
    train_ids = _ids(cand.train_match_ids)
    issues = []
    if cand.train_end is None or int(cand.train_end) > bounds.train_end:
        issues.append(f"recorded train end {cand.train_end} is not at or before "
                      f"TRAIN_END {bounds.train_end}")
    if not train_ids:
        issues.append("no training match ids recorded")
    start_of = dict(zip(all_ids, prep.index["started_at"].to_numpy(np.int64)))
    unknown = [m for m in train_ids if m not in start_of]
    late = [m for m in train_ids if m in start_of and start_of[m] >= bounds.train_end]
    if unknown:
        issues.append(f"{len(unknown):,} training ids are not development matches "
                      f"(e.g. {unknown[:2]})")
    if late:
        issues.append(f"{len(late):,} training matches start at or after TRAIN_END "
                      f"by the gate's own match index (e.g. {late[:2]})")
    last = max((start_of[m] for m in train_ids if m in start_of), default=None)
    reqs.append(_req("slice", "6", not issues, "; ".join(issues) or
                     f"{len(train_ids):,} training matches, the last starting "
                     f"{last} by the gate's match index, all before TRAIN_END "
                     f"{bounds.train_end}; the refit trains on exactly these",
                     n_train_ids=len(train_ids), last_train_start=last))

    # --- rule 6b: what was fitted on validation, and the prior -----------
    issues, notes = [], []
    for comp in cand.validation_fitted or []:
        scheme = (comp or {}).get("scheme") if isinstance(comp, dict) else None
        name = (comp or {}).get("name") if isinstance(comp, dict) else comp
        if scheme not in OOF_SCHEMES:
            issues.append(f"component {name!r} fitted on validation with scheme "
                          f"{scheme!r}; it must be scored out of fold ({OOF_SCHEMES})")
        else:
            notes.append(f"{name!r} declared {scheme} out of fold (the scheme itself "
                         f"is not verifiable; the refit must still reproduce the file)")
    matches = prep.matches.copy()
    r0_p = p_val[opening]
    if cand.prior is not None:
        if kind != "match":
            issues.append("a prior can be declared for match models only")
        else:
            try:
                pt = _read_table(cand.prior.get("table"))
                if not {"match_id", "p", "fitted_through"} <= set(pt.columns):
                    raise CandidateError("prior table needs match_id, p, fitted_through")
                pt = pd.DataFrame({"match_id": pt["match_id"].astype(str).to_numpy(dtype=object),
                                   "p": pd.to_numeric(pt["p"], errors="coerce"),
                                   "fitted_through": pd.to_numeric(pt["fitted_through"],
                                                                   errors="coerce")})
            except (CandidateError, OSError, ValueError, AttributeError) as e:
                pt = None
                issues.append(f"prior table unreadable: {e}")
            if pt is not None:
                if cand.prior.get("scheme") != PRIOR_SCHEME:
                    issues.append(f"prior scheme {cand.prior.get('scheme')!r}: a prior "
                                  f"must be {PRIOR_SCHEME} out of fold")
                pt = pt.drop_duplicates("match_id")
                have = dict(zip(pt["match_id"], pt["p"]))
                need = set(bl._obj(val["match_id"])) | set(train_ids)
                lacking = [m for m in need if m not in have]
                if lacking:
                    issues.append(f"prior missing for {len(lacking):,} validation or "
                                  f"training matches")
                st = pt["match_id"].map(start_of)
                ft = pt["fitted_through"]
                inside = int(((ft >= st) | ft.isna()).sum())
                if inside:
                    issues.append(f"{inside:,} prior rows were fitted through their "
                                  f"own match's start or later (in-sample, by the "
                                  f"declared fitted_through, which the gate cannot "
                                  f"verify further)")
                bad = int((~np.isfinite(pt["p"]) | (pt["p"] <= 0) | (pt["p"] >= 1)).sum())
                if bad:
                    issues.append(f"{bad:,} prior p values not in (0, 1)")
                matches["prior_blue"] = matches["match_id"].map(have).to_numpy(np.float64)
                v0 = val[opening]
                want = v0["match_id"].map(have).to_numpy(np.float64)
                err = np.nanmax(np.abs(r0_p - want)) if len(want) else 0.0
                if not np.isfinite(err) or err > TOLERANCE:
                    issues.append(f"the prediction before round 0 differs from the "
                                  f"declared prior by up to {err:.2e}")
                else:
                    notes.append(f"prediction at 0-0 equals the declared prior "
                                 f"(max error {err:.1e})")
    pool = _Pool(prep, matches)
    file_p = p_val

    # The opening (0-0) state of every validation match, re-run disguised.
    # Before round 0 the inputs hold only the map, the side attacking first,
    # the round-0 buy (economy after the buy phase), the declared prior, and
    # the match's id and start time. The id and the calendar must not matter.
    st0 = val[opening][keys]
    mids0 = list(pd.unique(bl._obj(st0["match_id"])))
    x0 = _truncate(pool.plain(mids0, st0), 0, 0 if kind == "round" else None)
    d_both = _Disguise.make(all_ids, rng)
    weeks = -d_both.shift // (7 * DAY)

    def moved(disguise) -> tuple[float, str]:
        """How far the opening predictions move under `disguise` (inf, with
        the error, if predict cannot even run)."""
        try:
            return _max_abs(_run(cand.predict, disguise.inputs(x0), keys), r0_p), ""
        except CandidateError as e:
            return float("inf"), f" ({e})"

    def how(e, msg):
        return f"by up to {e:.2e}" if np.isfinite(e) else f"so far that predict failed{msg}"
    e_both, m_both = moved(d_both)
    e_none, m_none = (moved(_Disguise({m: m for m in all_ids}, 0)) if e_both > TOLERANCE
                      else (0.0, ""))
    if e_none > TOLERANCE:
        issues.append(f"the opening (0-0) prediction is not reproduced even on the "
                      f"undisguised input cut before round 0: it moved "
                      f"{how(e_none, m_none)} (see no_future)")
    elif e_both > TOLERANCE:
        e_id, m_id = moved(_Disguise(d_both.ids, 0))
        e_time, m_time = moved(_Disguise({m: m for m in all_ids}, d_both.shift))
        if e_id > TOLERANCE:
            issues.append(f"the opening (0-0) prediction is keyed by match id: renaming "
                          f"the match moved it {how(e_id, m_id)}. A per-match opening "
                          f"is a pre-match prior; declare it (a time-forward prior "
                          f"table, handed to the model as matches.prior_blue)")
        if e_time > TOLERANCE:
            issues.append(f"the opening (0-0) prediction depends on the calendar: "
                          f"shifting started_at by {weeks} weeks moved it "
                          f"{how(e_time, m_time)}. The gate shifts start times in "
                          f"every re-run, so a model may use time only to order "
                          f"matches and measure gaps; a calendar-dependent opening is "
                          f"a pre-match prior and must be declared as one")
        if e_id <= TOLERANCE and e_time <= TOLERANCE:
            issues.append(f"the opening (0-0) prediction moved {how(e_both, m_both)} "
                          f"when the match was renamed AND its start shifted (neither "
                          f"alone moved it): it depends on match identity")
    else:
        notes.append(f"the opening prediction of all {len(mids0):,} validation matches "
                     f"is unchanged with fresh match ids and start times shifted "
                     f"{weeks} weeks")
    reqs.append(_req("declared", "6", not issues, "; ".join(issues + notes)))

    # --- rule 3: consistency on every validation match --------------------
    d_c = _Disguise.make(all_ids, rng)
    try:
        worst_c, err_c = _max_abs(_rerun_all(cand.predict, pool, val, keys, d_c), file_p), None
    except CandidateError as e:
        worst_c, err_c = float("inf"), str(e)

    # --- rules 3 and 4: cut and swapped inputs, on a sample ---------------
    val_ids = list(pd.unique(bl._obj(val["match_id"])))
    sample = _sample(val_ids, CHECK_MATCHES[kind], rng)
    st_by = val.groupby(bl._obj(val["match_id"])).indices
    ref_file = dict(zip(map(tuple, val[keys].itertuples(index=False, name=None)), file_p))
    d_f = _Disguise.make(all_ids, rng)
    worst_f, worst_a, worst_pf = 0.0, 0.0, 0.0
    where_f = None
    err_f = err_a = None
    n_cuts = 0
    for mid in sample:
        st = val.iloc[st_by[mid]][keys].sort_values(keys)
        try:
            full = pool.plain([mid], st)
            p_full = _run(cand.predict, d_f.inputs(full), keys)
            # These runs use null-capable dtypes; tie them to the file too.
            want = np.array([ref_file[tuple(k)] for k in st.itertuples(index=False, name=None)])
            worst_pf = max(worst_pf, _max_abs(p_full, want))
            ref = dict(zip(map(tuple, st.itertuples(index=False, name=None)), p_full))
            if kind == "match":
                cuts = [(int(r), None) for r in sorted(st["round_no"].unique())]
            else:
                rs = sorted(st["round_no"].unique())
                pick = sorted(rng.choice(len(rs), size=min(CHECK_ROUNDS_B, len(rs)),
                                         replace=False))
                cuts = [(int(rs[i]), int(t)) for i in pick
                        for t in st.loc[st["round_no"] == rs[i], "t_ms"]]
            for r, t in cuts:
                x = _truncate(full, r, t)
                w = np.array([ref[k] for k in x.states[keys].itertuples(index=False, name=None)])
                p = _run(cand.predict, d_f.inputs(x), keys)
                e = _max_abs(p, w)
                n_cuts += 1
                if e > worst_f:
                    worst_f, where_f = e, (mid, r, t)
        except CandidateError as e:
            err_f = err_f or f"{mid}: {e}"
        if kind == "match":
            try:
                full = pool.plain([mid], st)
                p_full = _run(cand.predict, d_f.inputs(full), keys)
                p_sw = _run(cand.predict, d_f.inputs(swap_teams(full)), keys)
                worst_a = max(worst_a, _max_abs(p_sw, 1 - p_full))
            except CandidateError as e:
                err_a = err_a or f"{mid}: {e}"
    n_val = len(val_ids)
    c_ok = err_c is None and worst_c <= TOLERANCE and worst_pf <= TOLERANCE
    reqs.append(_req(
        "consistency", "3", c_ok,
        (f"could not re-run predict on validation: {err_c}" if err_c else
         f"predict re-run on all {n_val:,} validation matches, with fresh match ids "
         f"and start times shifted {-d_c.shift // (7 * DAY)} weeks, reproduces the "
         f"file to {worst_c:.1e}; with null-capable dtypes ({len(sample)} matches) to "
         f"{worst_pf:.1e} (tolerance {TOLERANCE:g})"
         + ("" if c_ok else "; a model that looks anything up by match id or by "
            "calendar time fails here")),
        max_error=max(worst_c, worst_pf), matches=n_val))
    cut_what = "start of every round" if kind == "match" else \
        f"every state of {CHECK_ROUNDS_B} rounds per match"
    reqs.append(_req(
        "no_future", "3", err_f is None and worst_f <= TOLERANCE,
        (f"the candidate cannot be re-run on truncated input: {err_f}" if err_f else
         f"{n_cuts} truncations ({cut_what}, {len(sample)} matches, disguised): "
         f"predictions at or before each cut moved by up to {worst_f:.2e}"
         + (f", worst at match {where_f[0]} round {where_f[1]}"
            + (f" t={where_f[2]} ms" if where_f[2] is not None else "")
            if worst_f > TOLERANCE else "") + f" (tolerance {TOLERANCE:g})"),
        max_error=worst_f, truncations=n_cuts))
    if kind == "match":
        reqs.append(_req(
            "antisymmetry", "4", err_a is None and worst_a <= TOLERANCE,
            (f"could not run on team-swapped input: {err_a}" if err_a else
             f"max |p(swapped) - (1 - p)| {worst_a:.2e} over {len(sample)} matches "
             f"(tolerance {TOLERANCE:g})"), max_error=worst_a))
    else:
        reqs.append(Requirement("antisymmetry", "4", "PASS",
                                "not required of round models"))

    # --- rules 3 and 5: the learner, refitted by the gate -----------------
    learn = _learning(prep, matches, kind, keys, train_ids)
    req, p_true = _refit(cand, learn, keys, file_p, all_ids, rng)
    reqs.append(req)
    reqs.append(_shuffled(cand, learn, kind, keys, y_val, blue, band_rows, all_ids,
                          check_seed, p_true))

    # --- rule 7: opening AUC (fails) and pooled AUC (flags) ---------------
    a0 = _auc(y_val[opening], c_val[opening]) if opening.any() else float("nan")
    reqs.append(_req("opening", "7", not (np.isfinite(a0) and a0 > OPENING_AUC_MAX),
                     f"AUC at 0-0 {a0:.4f} (ceiling {OPENING_AUC_MAX}); above it the "
                     f"prediction is a pre-match one and the pre-match leak ceiling "
                     f"applies", auc_opening=a0))
    reqs.append(sanity(kind, y_val, c_val))

    # --- rule 2: calibration ------------------------------------------------
    reqs.append(calibration(y_val, c_val, b_val, bl._obj(val["match_id"]),
                            seed=check_seed))

    # --- rule 1: the primary test ---------------------------------------------
    d = log_loss_rows(b_val, y_val) - log_loss_rows(c_val, y_val)
    # Floating-point noise is not a gain: a candidate that equals the
    # baseline up to rounding (1e-16) must show a gain of exactly zero, not
    # a "significant" 1e-17 over an SE of 1e-18.
    d = np.where(np.abs(d) < NUMERIC_NOISE, 0.0, d)
    ok, info = primary_decision(d[primary_rows], t_val[primary_rows], boot=boot)
    where = (f"close states (|score difference| <= {CLOSE_MAX_DIFF})"
             if kind == "match" else "all sampled states")
    detail = (f"log-loss gain over the baseline on {where}: {info['gain']:+.5f} over "
              f"{info['n']:,} states; SE {info['se']:.5f} = larger of day "
              f"{info['se_day']:.5f} over {info['n_days']} days and 7-day block "
              f"{info['se_block']:.5f}; needs > {MIN_SE_MULTIPLE:g} SE"
              f" and >= {MIN_DAYS} days")
    numbers = dict(info)
    if kind == "round":
        tb = val["t_bucket"].to_numpy()
        floors = {}
        for lab in bl.bucket_order(TIME_BUCKETS):
            m = tb == lab
            if not m.any():
                continue
            c = mev.cluster_mean_se(d[m], t_val[m], draws=boot, seed=0)
            g = float(d[m].mean())
            floors[lab] = {"gain": g, "se": c["se"], "n": int(m.sum()),
                           "ok": bool(np.isfinite(c["se"])
                                      and g >= -BUCKET_SE_FLOOR * c["se"])}
        bad = [k for k, v in floors.items() if not v["ok"]]
        ok = ok and not bad
        detail += ("; per time bucket " + ", ".join(
            f"{k} {v['gain']:+.5f}±{v['se']:.5f}" for k, v in floors.items())
            + (f"; NEGATIVE beyond {BUCKET_SE_FLOOR:g} SE in {bad}" if bad else
               f"; none below -{BUCKET_SE_FLOOR:g} SE"))
        numbers["buckets"] = floors
    reqs.append(_req("primary", "1", ok, detail, **numbers))

    baseline = {"name": "B1" if kind == "match" else "table + R1 at round start",
                "val_log_loss": float(log_loss_rows(b_val, y_val).mean()),
                "val_log_loss_primary": float(log_loss_rows(b_val[primary_rows],
                                                            y_val[primary_rows]).mean()),
                "val_auc": _auc(y_val, b_val), "val_ece": ece_equal_count(y_val, b_val),
                "candidate_val_log_loss_primary": float(log_loss_rows(
                    c_val[primary_rows], y_val[primary_rows]).mean())}
    report = _report(prep, kind, c_val, p_test, report_draws)
    return Result(kind, cand.name, reqs, baseline, report, check_seed, ignored)


def sanity(kind: str, y, c) -> Requirement:
    """Rule 7's flag: a pooled AUC this high is more often a leak than skill.
    FLAG is reported and passes."""
    a_all = _auc(y, c)
    flag = bool(np.isfinite(a_all) and a_all > FLAG_AUC[kind])
    return _req("sanity", "7", True,
                f"pooled validation AUC {a_all:.4f}"
                + (f" is above {FLAG_AUC[kind]}: FLAGGED for a human to check "
                   f"(does not fail)" if flag else f" (flag above {FLAG_AUC[kind]})"),
                status="FLAG" if flag else "PASS", auc_pooled=a_all)


def _weighted_ece(y, p, w, order, bins: int = ECE_BINS) -> float:
    """ECE over `bins` bins of equal total weight, rows taken in `order`."""
    ws = w[order]
    cw = np.cumsum(ws)
    tot = cw[-1] if len(cw) else 0.0
    if tot <= 0:
        return float("nan")
    b = np.minimum(((cw - ws) / tot * bins).astype(np.int64), bins - 1)
    sy = np.bincount(b, ws * y[order], bins)
    sp = np.bincount(b, ws * p[order], bins)
    return float(np.abs(sy - sp).sum() / tot)


def ece_difference_se(y, pc, pb, groups, *, draws: int = ECE_DRAWS, seed: int = 0) -> float:
    """Bootstrap SE of ECE(candidate) - ECE(baseline), resampling whole
    matches (a Poisson(1) weight per match)."""
    y, pc, pb = (np.asarray(a, np.float64) for a in (y, pc, pb))
    codes = pd.factorize(pd.Series(bl._obj(groups)))[0]
    n_g = int(codes.max()) + 1 if len(codes) else 0
    oc, ob = np.argsort(pc, kind="stable"), np.argsort(pb, kind="stable")
    rng = np.random.default_rng([seed, 2])
    diffs = []
    for _ in range(draws):
        w = rng.poisson(1.0, n_g)[codes].astype(np.float64)
        diffs.append(_weighted_ece(y, pc, w, oc) - _weighted_ece(y, pb, w, ob))
    diffs = np.asarray(diffs)
    diffs = diffs[np.isfinite(diffs)]
    return float(np.std(diffs, ddof=1)) if len(diffs) > 1 else float("nan")


def calibration(y, c, b, groups, *, seed: int = 0, draws: int = ECE_DRAWS) -> Requirement:
    """Rule 2: FAIL only when candidate ECE exceeds baseline ECE + ECE_MARGIN
    by more than ECE_SE_MULTIPLE match-clustered SEs."""
    e_c, e_b = ece_equal_count(y, c), ece_equal_count(y, b)
    se = ece_difference_se(y, c, b, groups, draws=draws, seed=seed)
    excess = e_c - (e_b + ECE_MARGIN)
    ok = bool(np.isfinite(e_c) and not (np.isfinite(se) and excess > ECE_SE_MULTIPLE * se))
    return _req("calibration", "2", ok,
                f"validation ECE ({ECE_BINS} equal-count bins) {e_c:.4f} vs baseline "
                f"{e_b:.4f}: difference {e_c - e_b:+.4f} ± {se:.4f} (SE, whole matches "
                f"resampled, {draws} draws); fails only if it exceeds the margin "
                f"{ECE_MARGIN} by more than {ECE_SE_MULTIPLE:g} SE"
                + (f" (it exceeds the margin by {excess:.4f})" if not ok else ""),
                ece=e_c, ece_baseline=e_b, ece_diff_se=se)


def _gain_over_constant(p, y, const: float, blue) -> float:
    """Validation log-loss gain of `p` (P(Blue) or P(attackers)) over the
    constant `const` (a training base rate of the same quantity), scored in
    the gate's perspective."""
    p = np.asarray(p, np.float64)
    if blue is not None:
        p, cc = np.where(blue, p, 1 - p), np.where(blue, const, 1 - const)
    else:
        cc = np.full(len(p), const)
    return float(log_loss_rows(cc, y).mean() - log_loss_rows(p, y).mean())


def _refit(cand, learn: _Learning, keys, file_p, all_ids, rng):
    """Rule 3 on the learner: fit(declared training matches, true labels),
    run by the gate on disguised inputs, must reproduce the prediction file.
    Returns the requirement and the refit's validation predictions (None if
    there are none)."""
    if cand.fit is None:
        return Requirement("refit", "3", "FAIL", "no fit(inputs, labels) callable: the "
                           "gate cannot refit the learner"), None
    if cand.stochastic and cand.seed is None:
        return Requirement("refit", "3", "FAIL", "the learner declares itself stochastic "
                           "but fixes no seed: its refit cannot be held to the file"), None
    if not len(learn.lab_tr):
        return Requirement("refit", "3", "FAIL", "no declared training match is an "
                           "eligible development match the gate can refit on"), None
    d = _Disguise.make(all_ids, rng)
    args = [d.inputs(learn.x_tr), d.frame(learn.lab_tr)]
    if cand.validation_fitted:
        args += [d.inputs(learn.x_val), d.frame(learn.lab_val)]
    try:
        model = _call_fit(cand.fit, *args)
        p = _run(model, d.inputs(learn.x_val), keys)
    except CandidateError as e:
        return Requirement("refit", "3", "FAIL", f"refit could not be run: {e}"), None
    err = _max_abs(p, file_p)
    n = learn.lab_tr["match_id"].nunique()
    return _req("refit", "3", err <= TOLERANCE,
                f"fit on the {n:,} declared training matches (true labels, disguised "
                f"inputs" + (", plus validation for the declared components"
                             if cand.validation_fitted else "")
                + f"), then predict on all validation, reproduces the file to "
                f"{err:.1e} (tolerance {TOLERANCE:g})"
                + ("" if err <= TOLERANCE else
                   ": the file does not come from this learner on these matches (a "
                   "lookup by match id or calendar time, an undeclared component "
                   "fitted on validation, or wrong training ids)"),
                max_error=err, n_train=n), p


def _shuffled(cand, learn: _Learning, kind, keys, y_true, blue, band_rows, all_ids,
              seed, p_true) -> Requirement:
    if cand.fit is None:
        return Requirement("shuffled", "5", "FAIL",
                           "no fit(inputs, labels) callable: the learner cannot be "
                           "refitted on shuffled labels")
    with_val = bool(cand.validation_fitted)
    if p_true is None:        # the refit above failed; try once more, undisguised
        try:
            args = [learn.x_tr, learn.lab_tr] + ([learn.x_val, learn.lab_val]
                                                 if with_val else [])
            p_true = _run(_call_fit(cand.fit, *args), learn.x_val, keys)
        except CandidateError as e:
            return Requirement("shuffled", "5", "FAIL", f"refit failed: {e}")
    g_true = _gain_over_constant(p_true, y_true, float(learn.lab_tr["y"].mean()), blue)
    draws = shuffle_draws(cand.fit, learn, keys, y_true, blue, band_rows, all_ids, seed,
                          pairs=SHUFFLE_PAIRS, with_val=with_val)
    if isinstance(draws, str):
        return Requirement("shuffled", "5", "FAIL", f"refit failed: {draws}")
    limit = SHUFFLE_GAIN_SHARE * max(g_true, 0.0) + SHUFFLE_GAIN_FLOOR
    bad = [x for x in draws if not (np.isfinite(x["gain"]) and x["gain"] <= limit)]
    where = ("close validation states" if kind == "match"
             else "round-start validation states")
    detail = (f"learner refitted on train with outcomes permuted within day, "
              f"{SHUFFLE_PAIRS} permutations each with its complement. Validation "
              f"log-loss gain over a constant: true-label refit {g_true:+.4f}; "
              f"shuffled refits " + ", ".join(f"{x['gain']:+.4f}" for x in draws)
              + f" (each must be <= {SHUFFLE_GAIN_SHARE:g} x the true refit's gain + "
              f"{SHUFFLE_GAIN_FLOOR:g} = {limit:.4f}). Reported, not deciding: AUC "
              f"on {where} " + ", ".join(f"{x['auc']:.3f}" for x in draws))
    if bad:
        detail += ("; a refit on shuffled outcomes still predicts the true outcomes "
                   "about as well as the real one: the learner takes them from "
                   "somewhere other than the labels it is handed")
    return Requirement("shuffled", "5", "FAIL" if bad else "PASS", detail,
                       {"draws": draws, "true_gain": g_true, "limit": limit,
                        "max_share": (max(x["gain"] for x in draws) / g_true
                                      if g_true > 0 else float("nan")),
                        "pair_mean_auc": float(np.mean([x["auc"] for x in draws]))})


def shuffle_draws(fit, learn: _Learning, keys, y_true, blue, band_rows, all_ids, seed,
                  *, pairs: int, with_val: bool = False):
    """Refit `fit` on within-day permutations of the training labels and on
    their complements; per refit, the validation log-loss gain over a
    constant (the refit's own training base rate) and the AUC on `band_rows`,
    both on true validation outcomes. Returns the draws, or the error message
    if a refit failed."""
    d = _Disguise.make(all_ids, np.random.default_rng([seed, 5]))
    x_tr, x_val = d.inputs(learn.x_tr), d.inputs(learn.x_val)
    y_tr = learn.lab_tr["y"].to_numpy()
    y_va = learn.lab_val["y"].to_numpy()
    draws = []
    try:
        for k in range(pairs):
            rng = np.random.default_rng([seed, k])
            perm = _permute_within_day(y_tr, learn.day_tr, rng)
            perm_v = _permute_within_day(y_va, learn.day_val, rng)
            for half, yy, yv in (("permuted", perm, perm_v),
                                 ("complement", 1 - perm, 1 - perm_v)):
                args = [x_tr, d.frame(learn.lab_tr.assign(y=yy.astype(np.int8)))]
                if with_val:
                    args += [x_val, d.frame(learn.lab_val.assign(y=yv.astype(np.int8)))]
                p = _run(_call_fit(fit, *args), x_val, keys)
                c = np.where(blue, p, 1 - p) if blue is not None else p
                draws.append({"pair": k, "half": half,
                              "gain": _gain_over_constant(p, y_true, float(np.mean(yy)),
                                                          blue),
                              "auc": _auc(y_true[band_rows], c[band_rows]),
                              "p_sd": float(np.std(c))})
    except CandidateError as e:
        return str(e)
    return draws


# ---------------------------------------------------------------------------
# Rule 8: reported, not deciding


def _group_table(y, c, b, t, mids, groups: dict, order: dict, draws: int) -> list[str]:
    lines = []
    for gname, lab in groups.items():
        lines.append(f"    by {gname}:")
        lines.append(f"      {'group':<8} {'rows':>9} {'matches':>8} {'cand LL':>8} "
                     f"{'base LL':>8} {'gain':>9} {'± SE':>8} {'cand AUC':>8} "
                     f"{'base AUC':>8} {'cand ECE':>8} {'base ECE':>8}")
        for g in order.get(gname) or list(pd.unique(lab)):
            m = lab == g
            if not m.any():
                continue
            lc, lb = log_loss_rows(c[m], y[m]), log_loss_rows(b[m], y[m])
            se = mev.cluster_mean_se(lb - lc, t[m], draws=draws, seed=0)["se"]
            lines.append(
                f"      {str(g):<8} {int(m.sum()):>9,} {len(set(mids[m])):>8,} "
                f"{lc.mean():>8.4f} {lb.mean():>8.4f} {(lb - lc).mean():>+9.5f} "
                f"{se:>8.5f} {_auc(y[m], c[m]):>8.4f} {_auc(y[m], b[m]):>8.4f} "
                f"{ece_equal_count(y[m], c[m]):>8.4f} {ece_equal_count(y[m], b[m]):>8.4f}")
    return lines


def _report(prep, kind, c_val, p_test, draws) -> list[str]:
    out = []
    for sp, c in (("validation", c_val), ("dev-test", p_test)):
        st = prep.states["val" if sp == "validation" else "test"]
        if not len(st):
            out.append(f"  {sp}: no states")
            continue
        if sp == "dev-test":
            if np.isnan(c).any():
                out.append(f"  dev-test: predictions cover {int((~np.isnan(c)).sum()):,} "
                           f"of {len(c):,} states; not reported")
                continue
            if kind == "match":
                c = np.where(st["blue_view"].to_numpy(bool), c, 1 - c)
        y = st["y"].to_numpy(np.float64)
        b = prep.base["val" if sp == "validation" else "test"]
        t = st["started_at"].to_numpy(np.int64)
        mids = bl._obj(st["match_id"])
        if kind == "match":
            rp = (st["own"] + st["opp"]).to_numpy()
            diff = np.abs(st["diff"].to_numpy())
            groups = {"pooled": np.full(len(st), "all", object),
                      "close": np.where(diff <= CLOSE_MAX_DIFF, "close", "not"),
                      "abs_score_diff": bl.bucket(diff, bl.DIFF_BUCKETS),
                      "rounds_played": bl.bucket(rp, bl.RP_BUCKETS)}
        else:
            rp = (st["att_score"] + st["def_score"]).to_numpy()
            groups = {"pooled": np.full(len(st), "all", object),
                      "time_bucket": st["t_bucket"].to_numpy(),
                      "abs_score_diff": bl.bucket(
                          np.abs((st["att_score"] - st["def_score"]).to_numpy()),
                          bl.DIFF_BUCKETS),
                      "rounds_played": bl.bucket(rp, bl.RP_BUCKETS)}
        order = {"abs_score_diff": bl.bucket_order(bl.DIFF_BUCKETS),
                 "rounds_played": bl.bucket_order(bl.RP_BUCKETS),
                 "time_bucket": bl.bucket_order(TIME_BUCKETS),
                 "close": ["close", "not"]}
        out.append(f"  {sp} ({len(st):,} states, {len(set(mids)):,} matches, "
                   f"{len(np.unique(t // DAY))} days); reported, not deciding. "
                   f"Overtime is the OT row of rounds_played.")
        out += _group_table(y, c, b, t, mids, groups, order, draws)
    return out


# ---------------------------------------------------------------------------
# Loading, identity and the ledger (used by tools/inmatch_gate.py)


GATE_ROUND_COLS = ("round_no", *bl.ROUND_INPUTS, *bl.LABEL_COLS)
GATE_EVENT_COLS = ("round_no", "t_ms", "kind", "victim_team", "victim_slot", "attacker")


class GateRefused(Exception):
    """The gate will not run as asked (wrong place, unledgered data access)."""


@dataclass(frozen=True)
class RunToken:
    """Proof that a run's "started" line is in the ledger. Only start_run
    makes one; load_development and judge (on real data) require one."""
    run_id: str
    kind: str | None
    attempt: int


_ISSUED: dict[str, RunToken] = {}


def _require_token(token) -> None:
    if not isinstance(token, RunToken) or _ISSUED.get(token.run_id) is not token:
        raise GateRefused(
            "development data is loaded and judged only through tools/inmatch_gate.py, "
            "which writes the run's ledger line first (gate.start_run). Synthetic "
            "DevData (tests) needs no token.")


def load_development(token: RunToken, kind: str, columns: dict | None = None) -> DevData:
    """Development rows through split.load, the only sanctioned reader.
    Requires the token of a run already in the ledger. Columns: the gate's
    own plus whatever the candidate declared it needs (everything, if it
    declared nothing)."""
    _require_token(token)
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    want = columns or {}
    rc = want.get("rounds")
    ec = want.get("events")
    rcols = None if rc is None else sorted(set(rc) | set(GATE_ROUND_COLS))
    from valwr.inmatch import features
    index = dsplit.load("match_index", eligible_only=False,
                        columns=["winner", "map", "eligible"])
    frames = {sp: features.load(BASELINE_FEATURES, [sp], labels=BASELINE_LABELS)
              for sp in dsplit.DEV_SPLITS}
    rounds = dsplit.load("rounds", columns=rcols)
    need_events = kind == "round" or ec is None or len(ec) > 0
    if need_events:
        ecols = None if ec is None else sorted(set(ec) | set(GATE_EVENT_COLS))
        events = dsplit.load("events", columns=ecols)
    else:
        events = pd.DataFrame({"match_id": [], "round_no": [], "started_at": []})
    for df in (index, rounds, events):
        if "split" in df:
            df.drop(columns="split", inplace=True)
    return DevData(index, rounds, events, frames, origin="development", token=token)


# ---------------------------------------------------------------------------
# Where a candidate's files may live


def _under(p: Path, root: Path) -> bool:
    try:
        p.relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def confine(x, what: str):
    """A path the candidate names, resolved, if it lies in the repository or
    under DATA_HOME but outside DATA_HOME/data; otherwise CandidateError.
    DataFrames and lists pass through."""
    if not isinstance(x, (str, Path)):
        return x
    p = Path(x).resolve()
    if not any(_under(p, r) for r in ARTIFACT_ROOTS) or \
            any(_under(p, e) for e in ARTIFACT_EXCLUDED):
        raise CandidateError(
            f"{what} {p} refused: candidate files must be in the repository or under "
            f"{DATA_HOME}, and never under {ARTIFACT_EXCLUDED[0]}")
    return p


def load_candidate(path) -> tuple[Candidate, bytes]:
    """A candidate file is Python that defines CANDIDATE, a `Candidate`. It
    must live under one of CANDIDATE_DIRS. Relative paths in it are resolved
    against the file's folder and confined (see `confine`)."""
    path = Path(path).resolve()
    if not any(_under(path, d) for d in CANDIDATE_DIRS):
        raise CandidateError(
            f"candidate file {path} refused: candidate files live under "
            + " or ".join(str(d) for d in CANDIDATE_DIRS)
            + ", where the sealed-area scanner reads them")
    source = path.read_bytes()
    spec = importlib.util.spec_from_file_location("inmatch_candidate", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["inmatch_candidate"] = mod
    spec.loader.exec_module(mod)
    cand = getattr(mod, "CANDIDATE", None)
    if not isinstance(cand, Candidate):
        raise CandidateError(f"{path.name} defines no CANDIDATE of type Candidate")

    def resolve(x, what):
        if isinstance(x, (str, Path)) and not Path(x).is_absolute():
            x = path.parent / x
        return confine(x, what)
    cand.predictions = resolve(cand.predictions, "prediction file")
    cand.train_match_ids = resolve(cand.train_match_ids, "training-id file")
    if cand.prior and isinstance(cand.prior, dict):
        cand.prior = {**cand.prior, "table": resolve(cand.prior.get("table"), "prior table")}
    return cand, source


def _feed(h, x) -> None:
    if x is None:
        h.update(b"none")
    elif isinstance(x, pd.DataFrame):
        h.update(pd.util.hash_pandas_object(x, index=False).to_numpy().tobytes())
    elif isinstance(x, (str, Path)) and Path(x).exists():
        with open(x, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    else:
        h.update(json.dumps(x, sort_keys=True, default=str).encode())


def candidate_digest(cand: Candidate, source: bytes | None = None) -> str:
    """sha256 over the candidate's code, predictions, training ids, prior and
    declarations: what identifies the thing judged."""
    h = hashlib.sha256()
    h.update(f"{cand.kind}\0{cand.name}\0".encode())
    h.update(source or b"")
    _feed(h, cand.predictions)
    _feed(h, cand.train_match_ids if isinstance(cand.train_match_ids, (str, Path))
          else sorted(_ids(cand.train_match_ids)))
    _feed(h, (cand.prior or {}).get("table"))
    _feed(h, {"train_end": cand.train_end, "validation_fitted": cand.validation_fitted,
              "prior_scheme": (cand.prior or {}).get("scheme"),
              "stochastic": cand.stochastic, "seed": cand.seed})
    return h.hexdigest()


def _sha_file(path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except (OSError, TypeError):
        return None


def _git(cwd: Path = ROOT) -> tuple[str | None, bool | None]:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=cwd,
                                    capture_output=True, text=True,
                                    check=True).stdout.strip())
        return head, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None


def check_working_directory() -> None:
    """Refuse to run unless the working directory is inside the repository
    this module (and so the ledger) belongs to."""
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=os.getcwd(),
                             capture_output=True, text=True, check=True).stdout.strip()
        here = Path(top).resolve()
    except (OSError, subprocess.CalledProcessError):
        here = None
    if here != ROOT.resolve():
        raise GateRefused(f"run the gate from its own repository {ROOT} (the working "
                          f"directory {os.getcwd()} belongs to "
                          f"{here or 'no git repository'})")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _append(entry: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True, default=_jsonable) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _read_ledger() -> list[dict]:
    """Every line; an unreadable one becomes {"event": "unreadable"}."""
    if not LEDGER.exists():
        return []
    out = []
    for line in LEDGER.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            e = json.loads(line)
            out.append(e if isinstance(e, dict) else {"event": "unreadable"})
        except ValueError:
            out.append({"event": "unreadable"})
    return out


def _is_attempt(e: dict, kind) -> bool:
    """A started line of this kind; a line from before write-ahead logging
    (a verdict with no event field); or an unreadable line, which cannot be
    shown not to be one."""
    ev = e.get("event")
    if ev == "unreadable":
        return True
    if ev == "started":
        return e.get("kind") == kind
    return ev is None and "verdict" in e and e.get("kind") == kind


def start_run(argv, kind: str | None, candidate_path=None) -> RunToken:
    """Write the run's "started" line -- before the candidate file is even
    imported -- and return the token that unlocks development data."""
    commit, dirty = _git()
    attempt = 1 + sum(_is_attempt(e, kind) for e in _read_ledger())
    run_id = uuid.uuid4().hex
    cpath = Path(candidate_path).resolve() if candidate_path else None
    _append({"event": "started", "run_id": run_id, "timestamp": _now(), "kind": kind,
             "attempt": attempt, "argv": list(argv),
             "candidate_file": str(cpath) if cpath else None,
             "candidate_file_sha256": _sha_file(cpath) if cpath else None,
             "gate_sha256": _sha_file(Path(__file__).resolve()),
             "cli_sha256": _sha_file(CLI_PATH), "commit": commit, "dirty": dirty,
             "cwd": os.getcwd(), "pid": os.getpid()})
    token = RunToken(run_id, kind, attempt)
    _ISSUED[run_id] = token
    return token


def unfinished_runs(kind, exclude: str | None = None) -> list[dict]:
    """Started lines of this kind with no verdict line: runs that died
    (os._exit, a kill, a power cut) or are still running elsewhere. Each
    counts as a FAIL attempt."""
    lines = _read_ledger()
    done = {e.get("run_id") for e in lines if e.get("event") == "verdict"}
    return [{"run_id": e.get("run_id"), "timestamp": e.get("timestamp"),
             "argv": e.get("argv")} for e in lines
            if e.get("event") == "started" and e.get("kind") == kind
            and e.get("run_id") not in done and e.get("run_id") != exclude]


def finish_run(token: RunToken, entry: dict) -> dict:
    """Write the run's verdict line (referencing its started line); return
    the attempt number and the runs of this kind that never finished."""
    _append({**entry, "event": "verdict", "run_id": token.run_id,
              "attempt": token.attempt, "started_kind": token.kind})
    return {"attempt": token.attempt,
            "unfinished": unfinished_runs(token.kind, exclude=token.run_id)}


def ledger_entry(kind, candidate, digest, verdict, *, result: Result | None = None,
                 error: str | None = None) -> dict:
    commit, dirty = _git()
    entry = {
        "timestamp": _now(), "commit": commit, "dirty": dirty, "kind": kind,
        "candidate": candidate, "candidate_sha256": digest, "verdict": verdict,
        "false_pass_simulated": false_pass_text(),
    }
    if result is not None:
        entry["check_seed"] = result.check_seed
        entry["baseline"] = result.baseline
        entry["ignored_candidate_columns"] = result.ignored
        entry["requirements"] = {r.name: {"rule": r.rule, "status": r.status,
                                          "detail": r.detail, "numbers": r.numbers}
                                 for r in result.requirements}
    if error is not None:
        entry["error"] = error
    return entry


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def attempt_lines(kind, info: dict) -> list[str]:
    lines = [f"(attempt {info['attempt']} for {kind} models, recorded in "
             f"{ledger_display()})"]
    un = info.get("unfinished") or []
    if un:
        lines.append(f"  {len(un)} earlier {kind} run(s) never finished and count as "
                     f"FAIL attempts: " + "; ".join(
                         f"{u['timestamp']} run {str(u['run_id'])[:8]}" for u in un))
    return lines


def render(result: Result, info) -> str:
    if not isinstance(info, dict):
        info = {"attempt": info, "unfinished": []}
    lines = [f"\n  in-match gate: {result.kind} model {result.candidate!r}\n"]
    for r in result.requirements:
        lines.append(f"  {r.status:<7} {r.name:<12} (rule {r.rule}) {r.detail}")
    if result.report:
        lines.append("\n  Reported, not deciding (rule 8):")
        lines += result.report
    rates = ", ".join(f"{k} {v}" for k, v in false_pass_text().items())
    lines.append(f"\n  Standing caveat: simulated false-PASS rate of the primary test "
                 f"under zero true gain, at the real validation shape, under the "
                 f"noise model in docs/INMATCH.md: {rates} ({FALSE_PASS_SIMS} "
                 f"simulations each). A PASS is weaker evidence when day effects "
                 f"persist.")
    lines.append("  If this candidate was chosen by looking at this validation slice, "
                 "its margin here is optimistic.")
    failed = [r.name for r in result.requirements if not r.ok]
    head, *rest = attempt_lines(result.kind, info)
    lines.append(f"\n  {'FAIL: ' + ', '.join(failed) if failed else 'PASS'}   {head}")
    lines += rest
    return "\n".join(lines)


def ledger_display() -> str:
    try:
        return LEDGER.relative_to(ROOT).as_posix()
    except ValueError:
        return str(LEDGER)


# ---------------------------------------------------------------------------
# --baseline-only: the gate's own numbers on real data, judging nothing


def _state_view(x: Inputs, cols) -> pd.DataFrame:
    r = x.rounds[["match_id", "round_no", *cols]]
    r = r.assign(match_id=bl._obj(r["match_id"]))
    st = x.states.assign(match_id=bl._obj(x.states["match_id"]))
    return st.merge(r, on=["match_id", "round_no"], how="left")


def _y_for(f: pd.DataFrame, labels: pd.DataFrame) -> np.ndarray:
    lab = labels.assign(match_id=bl._obj(labels["match_id"]))
    on = ["match_id", "round_no"] if "round_no" in lab else ["match_id"]
    return f[on].merge(lab, on=on, how="left")["y"].to_numpy(np.float64)


def _att_econ(f: pd.DataFrame) -> np.ndarray:
    att = bl._obj(f["attacker"]) == "Blue"
    rem = np.where(att, f["blue_remaining"], f["red_remaining"]).astype(np.float64) \
        - np.where(att, f["red_remaining"], f["blue_remaining"]).astype(np.float64)
    lo = np.where(att, f["blue_loadout"], f["red_loadout"]).astype(np.float64) \
        - np.where(att, f["red_loadout"], f["blue_loadout"]).astype(np.float64)
    return np.nan_to_num(np.column_stack([rem / 1000, lo / 1000]))


def reference_learners(kind: str) -> dict[str, Callable]:
    """Honest learners whose refits on shuffled outcomes check
    SHUFFLE_GAIN_SHARE on real data: label-symmetric ones and ones that are
    not (class weights, a monotone constraint)."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    def logit(weights):
        def fit(x, labels):
            f = _state_view(x, ["attacker", "blue_remaining", "red_remaining",
                                "blue_loadout", "red_loadout", "score_blue_before",
                                "score_red_before"])
            y = _y_for(f, labels)
            if kind == "match":
                X = np.nan_to_num(np.column_stack([
                    (f["blue_remaining"] - f["red_remaining"]).to_numpy(np.float64) / 1000,
                    (f["score_blue_before"] - f["score_red_before"]).to_numpy(np.float64)]))
            else:
                X = _att_econ(f)
            ok = np.isfinite(y)
            m = LogisticRegression(class_weight=weights).fit(X[ok], y[ok].astype(int))

            def predict(xx):
                g = _state_view(xx, ["attacker", "blue_remaining", "red_remaining",
                                     "blue_loadout", "red_loadout", "score_blue_before",
                                     "score_red_before"])
                Z = (np.nan_to_num(np.column_stack([
                    (g["blue_remaining"] - g["red_remaining"]).to_numpy(np.float64) / 1000,
                    (g["score_blue_before"] - g["score_red_before"]).to_numpy(np.float64)]))
                    if kind == "match" else _att_econ(g))
                return g[KEYS[kind]].assign(p=m.predict_proba(Z)[:, 1])
            return predict
        return fit

    def iso(x, labels):
        if kind == "match":
            f = _state_view(x, ["score_blue_before", "score_red_before"])
            z = (f["score_blue_before"] - f["score_red_before"]).to_numpy(np.float64)
        else:
            f = x.states.assign(match_id=bl._obj(x.states["match_id"]))
            s = state_situation(x.events, x.states)
            z = (s["alive_att"] - s["alive_def"]).to_numpy(np.float64)
        y = _y_for(f, labels)
        ok = np.isfinite(y)
        m = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(z[ok], y[ok])

        def predict(xx):
            if kind == "match":
                g = _state_view(xx, ["score_blue_before", "score_red_before"])
                zz = (g["score_blue_before"] - g["score_red_before"]).to_numpy(np.float64)
            else:
                g = xx.states.assign(match_id=bl._obj(xx.states["match_id"]))
                s2 = state_situation(xx.events, xx.states)
                zz = (s2["alive_att"] - s2["alive_def"]).to_numpy(np.float64)
            return g[KEYS[kind]].assign(p=m.predict(zz))
        return predict

    if kind == "match":
        def b1(x, labels):
            f = _state_view(x, list(bl.SCORE_STATE_INPUTS))
            y = _y_for(f, labels)
            ok = np.isfinite(y)
            t = bl.ScoreTable().fit(f["score_blue_before"].to_numpy()[ok],
                                    f["score_red_before"].to_numpy()[ok],
                                    (bl._obj(f["attacker"]) == "Blue")[ok],
                                    bl._obj(f["map"])[ok], y[ok])

            def predict(xx):
                g = _state_view(xx, list(bl.SCORE_STATE_INPUTS))
                return g[KEYS[kind]].assign(p=t.predict(
                    g["score_blue_before"].to_numpy(), g["score_red_before"].to_numpy(),
                    bl._obj(g["attacker"]) == "Blue", bl._obj(g["map"])))
            return predict
        return {"B1 score table (label-symmetric)": b1,
                "logistic on credits and score (label-symmetric)": logit(None),
                "class-weighted logistic, 1:2 (not label-symmetric)": logit({0: 1, 1: 2}),
                "isotonic in score difference (monotone, not label-symmetric)": iso}
    return {"logistic on round-start credits (label-symmetric)": logit(None),
            "class-weighted logistic, 1:2 (not label-symmetric)": logit({0: 1, 1: 2}),
            "isotonic in alive difference (monotone, not label-symmetric)": iso}


def baseline_report(data: DevData, kind: str, *, null_pairs: int = 0,
                    seed: int = 0) -> dict:
    """The gate's baseline numbers on development validation, through the
    same prepare() a judgement uses; optionally the null study behind rule
    5's thresholds. Judges nothing."""
    if getattr(data, "origin", "synthetic") != "synthetic":
        _require_token(getattr(data, "token", None))
    import time
    t0 = time.time()
    prep = prepare(kind, data)
    st = prep.states["val"]
    y, b = st["y"].to_numpy(np.float64), prep.base["val"]
    ll = log_loss_rows(b, y)
    out = {"model_kind": kind, "prepare_seconds": round(time.time() - t0, 1),
           "val_states": int(len(st)), "val_matches": int(st["match_id"].nunique()),
           "baseline": "B1" if kind == "match" else "table + R1 at round start",
           "val_log_loss": float(ll.mean()), "val_auc": _auc(y, b),
           "val_ece": ece_equal_count(y, b)}
    if kind == "match":
        m = np.abs(st["diff"].to_numpy()) <= CLOSE_MAX_DIFF
        band = m
        blue = st["blue_view"].to_numpy(bool)
        out.update(close_states=int(m.sum()), close_log_loss=float(ll[m].mean()),
                   close_auc=_auc(y[m], b[m]))
    else:
        m = st["t_ms"].to_numpy() == 0
        band = m
        blue = None
        out.update(round_start_states=int(m.sum()), r1_log_loss=float(ll[m].mean()),
                   r1_auc=_auc(y[m], b[m]),
                   by_bucket={lab: float(ll[st["t_bucket"].to_numpy() == lab].mean())
                              for lab in bl.bucket_order(TIME_BUCKETS)
                              if (st["t_bucket"].to_numpy() == lab).any()})
    r = prep.rounds
    first = r[(r["split"] == "val") & (r["round_no"] == 0)]
    cols = [c for c in ROUND_START_FEATURES if c in first.columns]
    g = first.groupby([first[c].astype(str) for c in cols], dropna=False).size()
    out["opening_groups"] = {"matches": int(len(first)), "groups": int(len(g)),
                             "groups_shared": int((g >= 2).sum()),
                             "matches_in_shared_groups": int(g[g >= 2].sum())}
    if null_pairs:
        train_ids = sorted(pd.unique(bl._obj(prep.states["train"]["match_id"])))
        if len(train_ids) > NULL_STUDY_MAX_TRAIN:
            pick = np.random.default_rng([seed, 9]).choice(
                len(train_ids), NULL_STUDY_MAX_TRAIN, replace=False)
            train_ids = [train_ids[i] for i in sorted(pick)]
        out["null_study_train_matches"] = len(train_ids)
        learn = _learning(prep, prep.matches, kind, KEYS[kind], train_ids)
        all_ids = bl._obj(prep.index["match_id"])
        study = {}
        for name, fit in reference_learners(kind).items():
            try:
                p_true = _run(_call_fit(fit, learn.x_tr, learn.lab_tr), learn.x_val,
                              KEYS[kind])
            except CandidateError as e:
                study[name] = {"error": str(e)}
                continue
            g_true = _gain_over_constant(p_true, y, float(learn.lab_tr["y"].mean()), blue)
            draws = shuffle_draws(fit, learn, KEYS[kind], y, blue, band, all_ids,
                                  seed, pairs=null_pairs)
            if isinstance(draws, str):
                study[name] = {"error": draws}
                continue
            gains = [x["gain"] for x in draws]
            study[name] = {"true_gain": round(g_true, 6),
                           "gain": [round(g, 6) for g in gains],
                           "max_share": (round(max(gains) / g_true, 4) if g_true > 0
                                         else None),
                           "auc": [round(x["auc"], 4) for x in draws],
                           "max_abs_auc_dev": round(float(max(abs(x["auc"] - 0.5)
                                                              for x in draws)), 4)}
        out["null_study"] = study
    out["seconds"] = round(time.time() - t0, 1)
    return out
