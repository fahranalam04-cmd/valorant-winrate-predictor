"""The acceptance gate for in-match models: the logic.

`tools/inmatch_gate.py` is the command line, and docs/INMATCH.md, "How in-match
models are judged", is the prose. This gate exists so that the people who build
a model are not the people who judge it:

* the gate fits its own baselines, on train only;
* it loads its own labels from the development extraction;
* it recomputes every metric from the candidate's predictions;
* it re-runs the candidate's own code, and refits its learner, on inputs it
  has cut and disguised itself: truncated, team-swapped, and always with
  fresh match ids and shifted start times.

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
import re
import subprocess
import time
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
# cut), so they use a random sample of validation matches: a match model is
# cut at the start of every round, a round model after every state of every
# round, of each sampled match.
CHUNK_MATCHES = 4000
CHUNK_ROUNDS = 50_000          # rounds per slice when the gate builds a state grid
CHUNK_ROWS = 1_000_000         # states per slice when a SituationTable fits or predicts
CHECK_MATCHES = {"match": 12, "round": 8}   # matches cut / swapped
# Phantom rounds. A surrendered match is padded with rounds that were never
# played (post_played False); the first is still a valid score state, the
# moment of surrender. They are not prediction points: the gate removes every
# unplayed round (and its events) from everything a candidate of either kind
# gets, and, for match models, the moments of surrender from every state it
# judges (see _drop_phantoms; round states are played rounds only). This one
# line on the rounds reproduces the gate's training rows. It is for building
# training rows: the gate has already removed those rounds before predict.
# It is null-safe all the same: on a cut input the cut round's post_played is
# null, and the round is kept (a plain astype(bool) raises on a nullable
# boolean and drops the round on object dtype; review).
PHANTOM_FILTER = ('rounds = rounds[rounds["post_played"].astype("boolean")'
                  '.fillna(True).to_numpy(bool)]')
# Every re-run and refit hands the candidate DISGUISED inputs: each match gets
# a fresh random id, and every start time moves earlier by the same whole
# number of weeks (1 to DISGUISE_MAX_WEEKS, drawn per check). Order, gaps, day
# of week and time of day are kept, and so is the sort order of match ids
# (sorted fresh ids are assigned to the sorted old ones), so a learner that
# sorts by match id sees its rows in the same order. A model that looks
# anything up by match id or by calendar time gives different predictions,
# and fails. Truncated and team-swapped calls get fresh ids on every call.
DISGUISE_MAX_WEEKS = 52
# A refit that misses the file by no more than this is reported as a
# determinism problem (row order, threads, unseeded draws), not as a lookup.
REFIT_SMALL_ERROR = 1e-3
# --- Rule 3, half_refit: the learner must learn from what it is handed -------
# The refit proves only that fit is deterministic: a fit that ignores its
# inputs and returns a frozen model (fitted on validation, say) reproduces
# the file too (review, E1: PASS at 3.9 SE). So the gate also fits on a
# seeded random half of the declared training matches (disguised) and
# predicts HALF_CHECK_MATCHES sampled validation matches. A state counts as
# moved if it moves under that half refit OR under any of rule 5's
# shuffled-label refits, which the gate runs anyway (their predictions on the
# same states are kept; no extra fit). A learner that learns from its inputs
# moves under one of them: the baseline table re-estimates every cell from
# the half and moves essentially every state, and a learner whose fitted
# state is coarse (coefficients rounded to 0.5, say) can learn the same
# model from half the data, but not from shuffled outcomes (review). A
# frozen model ignores matches and labels alike and moves under none. FAIL
# when fewer than HALF_MIN_MOVED of the checked states move by more than
# max(TOLERANCE, 2 x the refit's own error). The share leaves room for
# states a model pins on purpose (a declared prior's 0-0 is about 5% of
# match states and must not move) while a frozen model moves none.
HALF_CHECK_MATCHES = 2_000
HALF_MIN_MOVED = 0.01
# predictions = GATE_REFIT: the prediction file is the gate's own fit of the
# learner. Allowed only in known-answer smoke runs and on synthetic data.
GATE_REFIT = "gate-refit"
# train_match_ids = ALL_TRAIN: every eligible training-slice match. Same limits.
ALL_TRAIN = "all-eligible-train"
# The only candidates --known-answer judges: the gate's own, beside this file.
KNOWN_ANSWERS = tuple(f"known_answer_{w}_{k}.py" for w in ("baseline", "keyed_leak")
                      for k in ("match", "round")) + ("known_answer_surrender_leak_match.py",
                                                      "known_answer_frozen_fit_match.py",
                                                      "known_answer_prior_only_match.py")

# --- Rule 5: shuffled labels, REPORTED ONLY ---------------------------------
# The learner is refitted on training outcomes permuted within day, and on
# their complement, and its gain on the true validation outcomes is reported
# (status INFO). It decides nothing, because no shuffle of the labels handed
# to fit can take the outcomes out of in-match training inputs: the score
# before every round is the running count of round winners, the final score
# names the match winner, and the training rounds carry post_winner, which an
# honest match model may use to train a round sub-model. A rule that failed a
# learner for recovering outcomes from its inputs failed such honest designs
# (review, finding 9), and a shuffle of the inputs too would leave nothing true
# to learn. Leaks are caught by rule 3: the disguised refit, consistency and
# the no-future cuts.
SHUFFLE_PAIRS = 1
# The diagnostic refits on at most this many training matches (drawn from the
# check seed), true labels and shuffled alike, so it costs a bounded amount.
SHUFFLE_MAX_TRAIN = 20_000
NULL_STUDY_PAIRS = 5           # pairs per reference learner in --null-study
# The null study trains on a random subset of this many training matches: a
# smaller training set fits noise harder, so the shares it measures are, if
# anything, larger than a full-size learner's. It also bounds memory.
NULL_STUDY_MAX_TRAIN = 20_000

# --- Rule 7: sanity ----------------------------------------------------------
FLAG_AUC = {"match": 0.90, "round": 0.88}   # flagged, not failed
# AUC at 0-0 above this fails, for match models (the label there is the match
# winner, so skill at 0-0 is pre-match skill). For round models it is
# reported only (INFO): their 0-0 label is the pistol round's winner. The
# pre-match model's own validation AUC was
# measured at 0.547-0.553, so an honest pre-match prior sits near 0.56 at
# most; 0.58 leaves room for noise and none for a leak the size the review
# planted (0.59 passed the old ceiling of 0.60).
OPENING_AUC_MAX = 0.58

# --- Rule 6: what may be fitted outside the training slice ----------------------
# Nothing, in this epoch: a candidate declaring validation_fitted components
# is refused outright. A prior must be time-forward, with a manifest.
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
                       `inputs` with targets taken from `labels` (and, if it
                       likes, the training rounds' own outcome columns). The
                       gate calls it on the declared training matches,
                       disguised, and requires the result to reproduce
                       `predictions`: it must be deterministic and independent
                       of match-id values and row order (training_inputs and
                       disguise let a builder check this beforehand).
    train_match_ids    every match id the model was trained on: a list, or a
                       text file with one id per line. All must be eligible
                       development matches before TRAIN_END.
    train_end          the training cutoff the builder used (Unix seconds).
    validation_fitted  must be empty: components fitted on validation are
                       refused in this epoch.
    prior              match models only: {"table": path (.csv or .parquet)
                       with match_id, p (P(Blue wins)), fitted_through;
                       "scheme": "time-forward"}, with the manifest
                       <table stem>.manifest.json beside the table.
    artifacts          paths of any other files the model reads (weights,
                       tables); hashed into the ledger.
    columns            {"rounds": [...], "events": [...]}: columns the code
                       needs, so the command line can load less.
    notes              free-form. Never read by the gate.
    stochastic         informational only; the refit must reproduce the file
                       either way, so a learner that draws random numbers
                       fixes its seed inside fit.
    modules            set by load_candidate: sha256 of every module under
                       this package and the candidate folders that was
                       loaded with the candidate. Not for the builder.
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
    artifacts: list = field(default_factory=list)
    modules: dict = field(default_factory=dict)
    # Accepted for older candidate files and recorded, never acted on: the
    # refit must reproduce the file whatever it says (fix any seed inside fit).
    stochastic: bool = False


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
    # Set by load_development, which stores rounds and events compactly:
    # {"rounds": {column: dtype}, "events": {...}}, the dtypes split.load
    # gave them. Candidates are always handed these (see _edge).
    dtypes: dict | None = None


@dataclass
class Requirement:
    name: str
    rule: str
    status: str                # PASS, FAIL, FLAG / INFO (reported, pass), NOT RUN
    detail: str
    numbers: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status in ("PASS", "FLAG", "INFO")


@dataclass
class Result:
    kind: str
    candidate: str
    requirements: list
    baseline: dict
    report: list
    check_seed: int
    ignored: list = field(default_factory=list)
    ledger: dict | None = None        # attempt info, when judge wrote the verdict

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
        cols = [c for c in ("match_id", "round_no", "t_ms", "victim_team", "victim_slot",
                            "attacker") if c in events.columns]
        ev = events[cols].loc[sel]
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
                     chunk: int = 200_000, compact: bool = False) -> pd.DataFrame:
    """The states a round model is scored at, and what the gate knows there.

    Public so that builders produce their prediction file on exactly these
    keys: match_id, round_no, t_ms. The other columns are the gate's own
    situation features: alive_att, alive_def, planted, t_bucket, the label y
    (attackers won the round), and the round-start score. compact=True
    stores the same values in small dtypes (the gate's own tables), built
    chunk by chunk so the whole grid is never held twice.
    """
    played = _played(rounds)
    clock = _Clock.build(played, events)
    times = np.arange(0, STATE_MAX_MS + 1, STATE_STEP_MS, dtype=np.int64)
    if not compact:
        return _grid_wide(played, clock, times, chunk)
    p_mid = played["match_id"].to_numpy()
    p_cols = {c: played[c].to_numpy() for c in ("round_no", "started_at", "y",
                                                 "att_score", "def_score")}
    parts = []
    for lo in range(0, len(played), chunk):
        rid = np.repeat(np.arange(lo, min(lo + chunk, len(played))), len(times))
        t = np.tile(times, min(chunk, len(played) - lo))
        s = clock.situation(rid, t)
        keep = ~s["over"]
        rid, t = rid[keep], t[keep]
        part = pd.DataFrame({
            "match_id": p_mid[rid],
            "round_no": p_cols["round_no"][rid],
            "t_ms": t,
            "started_at": p_cols["started_at"][rid],
            "alive_att": np.asarray(s["alive_att"][keep]).astype(np.int64),
            "alive_def": np.asarray(s["alive_def"][keep]).astype(np.int64),
            "planted": np.asarray(s["planted"][keep]).astype(bool),
            "y": p_cols["y"][rid],
            "att_score": p_cols["att_score"][rid],
            "def_score": p_cols["def_score"][rid],
        })
        part["t_bucket"] = time_bucket(part["t_ms"])
        parts.append(_compact(part))
        del s, keep, rid, t
    if parts:
        return pd.concat(parts, ignore_index=True)
    return _compact(_grid_wide(played, clock, times, chunk))


def _gate_grid(rounds: pd.DataFrame, events: pd.DataFrame, ev_rows: "_ByMatch",
               cats: pd.Index, chunk: int = CHUNK_ROUNDS) -> pd.DataFrame:
    """round_state_grid(rounds, events, compact=True) for the gate's own
    tables (match_id categorical over `cats`; ev_rows indexes `events` by
    match): the same rows in the same order, built CHUNK_ROUNDS played
    rounds at a time from those rounds' own events, so no split's whole
    clock, and no copy of its events, is ever held. Each round's states
    depend on that round's events alone."""
    keep = (rounds["post_played"].astype(bool) & rounds["post_winner"].notna()).to_numpy(bool)
    codes = rounds["match_id"].cat.codes.to_numpy()[keep]
    played = _played(rounds)
    times = np.arange(0, STATE_MAX_MS + 1, STATE_STEP_MS, dtype=np.int64)
    ecols = [c for c in ("match_id", "round_no", "t_ms", "kind", "victim_team",
                         "victim_slot", "attacker") if c in events.columns]
    cols = ("round_no", "started_at", "y", "att_score", "def_score")
    parts = []
    for lo in range(0, len(played), chunk):
        hi = min(lo + chunk, len(played))
        pl = played.iloc[lo:hi]
        pc = codes[lo:hi]
        e = (events.iloc[ev_rows.rows(np.unique(pc))][ecols] if len(events)
             else events)
        clock = _Clock.build(pl, e)
        rid = np.repeat(np.arange(hi - lo), len(times))
        t = np.tile(times, hi - lo)
        sit = clock.situation(rid, t)
        k = ~sit["over"]
        rid, t = rid[k], t[k]
        part = pd.DataFrame({"match_id": pd.Categorical.from_codes(pc[rid], categories=cats),
                             "t_ms": t})
        for c in cols:
            part[c] = pl[c].to_numpy()[rid]
        part["alive_att"] = np.asarray(sit["alive_att"][k]).astype(np.int64)
        part["alive_def"] = np.asarray(sit["alive_def"][k]).astype(np.int64)
        part["planted"] = np.asarray(sit["planted"][k]).astype(bool)
        part = part[["match_id", "round_no", "t_ms", "started_at", "alive_att", "alive_def",
                     "planted", "y", "att_score", "def_score"]]
        part["t_bucket"] = time_bucket(part["t_ms"])
        parts.append(_compact(part))
        del e, clock, sit, rid, t, k
    if parts:
        return pd.concat(parts, ignore_index=True)
    g = _compact(_grid_wide(played, _Clock.build(played, events.iloc[:0]), times, chunk))
    return g.assign(match_id=pd.Categorical([], categories=cats))


def _grid_wide(played, clock, times, chunk) -> pd.DataFrame:
    """round_state_grid's original layout (int64 columns), built as before."""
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
        """Counts and sums of the 0/1 labels per cell, gathered CHUNK_ROWS
        states at a time: exactly the table one pass would give."""
        y = np.asarray(y, np.float64)
        if not len(states):
            f = self._frame(states)
            f["y"] = y
            self.global_rate = 0.5
            self.levels = [(keys, f.groupby(list(keys))["y"].agg(["size", "sum"])
                            .reset_index()) for keys in self.LEVEL_KEYS]
            return self
        return self.fit_parts((states.iloc[lo:lo + CHUNK_ROWS], y[lo:lo + CHUNK_ROWS])
                              for lo in range(0, len(states), CHUNK_ROWS))

    def fit_parts(self, parts) -> "SituationTable":
        """fit, on (states, y) parts given one at a time: the same table
        (cell counts and sums of 0/1 labels add exactly), without holding
        every state at once."""
        acc = {keys: [] for keys in self.LEVEL_KEYS}
        n = tot = 0.0
        for states, y in parts:
            f = self._frame(states)
            f["y"] = np.asarray(y, np.float64)
            n, tot = n + len(f), tot + float(f["y"].sum())
            for keys in self.LEVEL_KEYS:
                acc[keys].append(f.groupby(list(keys))["y"].agg(["size", "sum"]))
        self.global_rate = tot / n if n else 0.5
        self.levels = []
        for keys in self.LEVEL_KEYS:
            g = (pd.concat(acc[keys]).groupby(level=list(range(len(keys))))
                 .sum().reset_index())
            g["size"] = g["size"].astype(np.int64)
            self.levels.append((keys, g))
        return self

    def predict(self, states: pd.DataFrame) -> np.ndarray:
        if len(states) > CHUNK_ROWS:          # row by row, so slices give the same p
            return np.concatenate([self.predict(states.iloc[lo:lo + CHUNK_ROWS])
                                   for lo in range(0, len(states), CHUNK_ROWS)])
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


def _with_split(df: pd.DataFrame, compact: bool = False,
                inplace: bool = False) -> pd.DataFrame:
    t = df["started_at"].to_numpy(np.int64)
    assert_development(t, "in-match gate row")
    if len(t) and int(t.max()) >= DEVELOPMENT_END:   # belt and braces
        raise ValueError("the in-match gate was handed a row at or after DEVELOPMENT_END")
    if compact:
        # boundaries().slices as codes: one byte a row, not a five-character
        # string (half a GB for the events of a round judgement).
        b = dsplit.boundaries()
        code = (t >= b.train_end).astype(np.int8) + (t >= b.val_end).astype(np.int8)
        val = pd.Categorical.from_codes(code, categories=["train", "val", "test"])
    else:
        val = dsplit.boundaries().slices(t)
    if inplace:                       # the caller owns df: no copy
        df["split"] = val
        return df
    return df.assign(split=val)


def _by_split(df: pd.DataFrame) -> pd.DataFrame:
    if not len(df) or "split" not in df:
        return df
    codes = df["split"].cat.codes.to_numpy() if isinstance(
        df["split"].dtype, pd.CategoricalDtype) else pd.factorize(df["split"])[0]
    if (np.diff(codes) >= 0).all():
        return df
    return df.take(np.argsort(codes, kind="stable")).reset_index(drop=True)


# The gate's state tables, stored compactly (a round model's grid has tens of
# millions of training states). Candidate code is handed int64 keys.
_COMPACT = {"round_no": np.int16, "t_ms": np.int32, "alive_att": np.int8,
            "alive_def": np.int8, "att_score": np.int16, "def_score": np.int16,
            "y": np.int8}


def _compact(df: pd.DataFrame) -> pd.DataFrame:
    upd = {c: df[c].to_numpy().astype(t) for c, t in _COMPACT.items() if c in df}
    if "started_at" in df and len(df):
        t = df["started_at"].to_numpy()
        if _small_int(int(t.min()), int(t.max())) is not None:
            upd["started_at"] = t.astype(np.int32)
    if "t_bucket" in df:
        upd["t_bucket"] = pd.Categorical(bl._obj(df["t_bucket"]),
                                         categories=bl.bucket_order(TIME_BUCKETS))
    return df.assign(**upd)


# The gate holds rounds and events compactly: match ids as one categorical
# over every development match (four bytes a row, one code per match shared by
# rounds, events and state tables) and numbers in the smallest dtype that holds
# every value exactly. Candidate code never sees this: every frame it is handed
# goes through _edge, which restores the dtypes the rows were loaded with.


def _small_int(lo: int, hi: int):
    for t in (np.int8, np.int16, np.int32):
        i = np.iinfo(t)
        if i.min <= lo and hi <= i.max:
            return t
    return None


def _shrink(df: pd.DataFrame, inplace: bool = False) -> tuple[pd.DataFrame, dict]:
    """Numeric columns in the smallest dtype that holds every value exactly
    (checked: nothing is lost); the frame and the original dtype of every
    column changed."""
    upd, was = {}, {}
    for c in df.columns:
        if c in ("match_id", "split"):
            continue
        dt = df[c].dtype
        if not isinstance(dt, np.dtype) or dt.kind not in "iuf" or not len(df):
            continue
        a = df[c].to_numpy()
        if dt.kind in "iu":
            t = _small_int(int(a.min()), int(a.max()))
            if t is None or np.dtype(t).itemsize >= dt.itemsize:
                continue
            new = a.astype(t)
        else:
            if dt.itemsize <= 4:
                continue
            new = a.astype(np.float32)
            if not np.array_equal(new.astype(dt), a, equal_nan=True):
                continue
        upd[c], was[c] = new, dt
    if inplace:
        for c, v in upd.items():
            df[c] = v
        return df, was
    return (df.assign(**upd) if upd else df), was


def _ids_cat(s: pd.Series, cats: pd.Index) -> pd.Categorical:
    """Match ids as a categorical over `cats` (every development match id,
    sorted). Raises if a row's match is not among them."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        at = cats.get_indexer(pd.Index(bl._obj(s.cat.categories), dtype=object))
        at = np.append(at.astype(np.int32), np.int32(-1))      # code -1 stays -1
        new = at[s.cat.codes.to_numpy()]
    else:
        f, uniq = pd.factorize(pd.Series(bl._obj(s)))
        at = cats.get_indexer(pd.Index(bl._obj(uniq), dtype=object))
        new = np.where(f >= 0, at[np.maximum(f, 0)] if len(at) else -1, -1)
    lost = (new < 0) & s.notna().to_numpy()
    if lost.any():
        raise ValueError(f"{int(lost.sum()):,} rows belong to matches that are not in the "
                         f"development index")
    return pd.Categorical.from_codes(new.astype(np.int32), categories=cats)


def _internal(df: pd.DataFrame, cats: pd.Index, loaded: dict | None = None,
              inplace: bool = False) -> tuple[pd.DataFrame, dict]:
    """The gate's copy of rounds or events (match ids recoded, numbers
    shrunk) and the dtypes _edge restores: those it was `loaded` with if
    given, else those it had."""
    if "match_id" not in df.columns:
        return df, dict(loaded or {})
    was = {"match_id": df["match_id"].dtype}
    ids = _ids_cat(df["match_id"], cats)
    if inplace:
        df["match_id"] = ids
    else:
        df = df.assign(match_id=ids)
    df, w = _shrink(df, inplace=inplace)
    was.update(w)
    if loaded:
        was.update({c: d for c, d in loaded.items() if c in df.columns and c != "split"})
    return df, was


def _edge(df: pd.DataFrame, was: dict, prune: bool = True) -> pd.DataFrame:
    """A frame as candidate code sees it: every column in the dtype it was
    loaded with (match ids as loaded: strings or a categorical) and, with
    prune, categoricals holding only the categories they use."""
    if not isinstance(df, pd.DataFrame) or not len(df.columns):
        return df
    starts = was.get("__starts__")
    if starts is not None and "started_at" not in df.columns:
        # Stored once per match, not per row (see _drop_derived).
        cols = [c for c in was["__columns__"] if c in df.columns or c == "started_at"]
        df = df.copy(deep=False)
        df.insert(cols.index("started_at"), "started_at",
                  starts[df["match_id"].cat.codes.to_numpy()])
    upd = {}
    for c in df.columns:
        s = df[c]
        dt = was.get(c)
        cat = isinstance(s.dtype, pd.CategoricalDtype)
        if dt is not None and s.dtype != dt and not isinstance(dt, pd.CategoricalDtype):
            if cat and dt == object:
                upd[c] = pd.Series(bl._obj(s), index=s.index, dtype=object)
            else:
                upd[c] = s.astype(dt)
        elif cat and prune:
            upd[c] = s.cat.remove_unused_categories()
    return df.assign(**upd) if upd else df


def _drop_derived(df: pd.DataFrame, was: dict, index: pd.DataFrame, cats: pd.Index,
                  inplace: bool) -> pd.DataFrame:
    """Events carry their match's start time on every row: when every row's
    equals its match's (checked), the column is dropped and _edge puts it
    back from one start time per match."""
    if "started_at" not in df.columns or not len(df) or "match_id" not in df.columns:
        return df
    st = pd.Series(index["started_at"].to_numpy(np.int64), index=bl._obj(index["match_id"]))
    st = st[~st.index.duplicated()]
    starts = st.reindex(cats).to_numpy()
    if np.isnan(starts).any() if starts.dtype.kind == "f" else False:
        return df
    starts = starts.astype(np.int64)
    if not np.array_equal(df["started_at"].to_numpy(np.int64),
                          starts[df["match_id"].cat.codes.to_numpy()]):
        return df
    was["__starts__"] = starts
    was["__columns__"] = [c for c in df.columns if c != "split"]
    if inplace:
        df.drop(columns="started_at", inplace=True)
        return df
    return df.drop(columns="started_at")


def _release() -> None:
    """Hand freed memory back: collect reference cycles (a frame in one is
    only freed by the collector) and empty the Arrow pool."""
    import gc
    gc.collect()
    try:
        import pyarrow as pa
        pa.default_memory_pool().release_unused()
    except ImportError:
        pass


def _member(values, ids) -> np.ndarray:
    """_isin, by category code when `values` is a categorical: no object
    copy of millions of rows."""
    if isinstance(getattr(values, "dtype", None), pd.CategoricalDtype):
        cats = values.cat.categories
        tbl = np.zeros(len(cats) + 1, bool)
        at = cats.get_indexer(pd.Index(bl._obj(list(ids)), dtype=object))
        tbl[at[at >= 0]] = True
        return tbl[values.cat.codes.to_numpy()]
    return _isin(values, ids)


def _id_codes(s, cats: pd.Index) -> np.ndarray:
    """Integer codes of match ids against `cats`; an id not among them gets
    its own code from len(cats) on; a missing id -1."""
    if isinstance(s.dtype, pd.CategoricalDtype) and s.cat.categories.equals(cats):
        return s.cat.codes.to_numpy().astype(np.int64)
    f, uniq = pd.factorize(s if isinstance(s.dtype, pd.CategoricalDtype)
                           else pd.Series(bl._obj(s)))
    at = cats.get_indexer(pd.Index(bl._obj(uniq), dtype=object)).astype(np.int64)
    new = np.flatnonzero(at < 0)
    at[new] = len(cats) + np.arange(len(new))
    return np.where(f >= 0, at[np.maximum(f, 0)] if len(at) else -1, -1)


def _pack(left: list, right: list | None = None):
    """One int64 per row from integer key columns (mixed radix over the
    values' joint range), for `left` and, on the same scale, `right`; None
    if the ranges are too wide to fit."""
    right = right or []
    n_l = len(left[0]) if left else 0
    kl = np.zeros(n_l, np.int64)
    kr = np.zeros(len(right[0]) if right else 0, np.int64)
    mult = 1
    for i in reversed(range(len(left))):
        a = np.asarray(left[i], np.int64)
        b = np.asarray(right[i], np.int64) if right else np.zeros(0, np.int64)
        both = [x for x in (a, b) if len(x)]
        if not both:
            continue
        lo = min(int(x.min()) for x in both)
        span = max(int(x.max()) for x in both) - lo + 1
        kl += (a - lo) * mult
        if right:
            kr += (b - lo) * mult
        mult *= span
        if mult >= 2**62:
            return None
    return (kl, kr) if right else kl


def _first_of_each(key: np.ndarray) -> np.ndarray:
    """True at the first occurrence (in row order) of each key."""
    order = np.argsort(key, kind="stable")
    srt = key[order]
    first = np.ones(len(key), bool)
    if len(key) > 1:
        first[order[1:][srt[1:] == srt[:-1]]] = False
    return first


def _str_ids(s) -> np.ndarray:
    """s.astype(str) as an object array, one string object per distinct id
    (millions of fresh copies of a few thousand ids cost hundreds of MB)."""
    f, uniq = pd.factorize(s, use_na_sentinel=False)
    u = pd.Series(np.asarray(uniq, dtype=object), dtype=object).astype(str).to_numpy(
        dtype=object)
    return u[f] if len(f) else np.zeros(0, object)


class _ByMatch:
    """Row positions of each match in a big table, by match code: the rows
    of a few matches are gathered without a dict of arrays per match."""

    def __init__(self, codes: np.ndarray, n: int):
        codes = np.asarray(codes)
        order = np.argsort(codes, kind="stable")
        self.skip = int((codes < 0).sum())
        self.start = np.zeros(n + 1, np.int64)
        np.cumsum(np.bincount(codes[codes >= 0].astype(np.int64), minlength=n),
                  out=self.start[1:])
        # Rows usually come a match at a time: then each match is one run of
        # positions, and no order array need be kept.
        b = self.skip + self.start
        cnt = np.diff(self.start)
        has = np.flatnonzero(cnt)
        first = order[b[has]] if len(has) else np.zeros(0, np.int64)
        last = order[b[has + 1] - 1] if len(has) else np.zeros(0, np.int64)
        if np.array_equal(last - first + 1, cnt[has]):
            self.first = np.zeros(n, np.int64)
            self.first[has] = first
            self.count = cnt
            self.order = None
        else:
            self.order = order.astype(np.int32) if len(order) < 2**31 else order
        del order

    def rows(self, codes) -> np.ndarray:
        """Positions of the rows of the matches with these codes, sorted."""
        c = np.asarray(codes, np.int64)
        c = c[(c >= 0) & (c < len(self.start) - 1)]
        if not len(c):
            return np.zeros(0, np.int64)
        if self.order is None:
            return np.sort(np.concatenate([np.arange(self.first[k], self.first[k] + self.count[k])
                                           for k in c])).astype(np.int64)
        b = self.skip + self.start
        return np.sort(np.concatenate([self.order[b[k]:b[k + 1]] for k in c])).astype(np.int64)


def _rows_by_match(states: pd.DataFrame) -> dict:
    """match id -> row positions in `states`, in match-id order."""
    s = states["match_id"]
    if isinstance(s.dtype, pd.CategoricalDtype):
        g = pd.Series(np.arange(len(s))).groupby(s.cat.codes.to_numpy(), sort=True).indices
        cats = s.cat.categories
        return {cats[int(c)]: rows for c, rows in g.items() if c >= 0}
    return states.groupby(bl._obj(s), sort=True).indices


def _stack(parts: list[dict]) -> pd.DataFrame:
    """One frame from parts given as {column: Series}, built a column at a
    time with each part's column let go of as it is used, so the table is
    never held twice."""
    out = pd.DataFrame(index=pd.RangeIndex(sum(len(next(iter(p.values()))) for p in parts
                                               if p)))
    for c in list(parts[0]):
        vals = [p.pop(c) for p in parts]
        if all(isinstance(v.dtype, pd.CategoricalDtype) for v in vals):
            col = pd.api.types.union_categoricals([v.array for v in vals], ignore_order=True)
        elif any(isinstance(v.dtype, pd.CategoricalDtype) or v.dtype == object for v in vals):
            col = np.concatenate([bl._obj(v) for v in vals])
        else:
            col = np.concatenate([v.to_numpy() for v in vals])
        del vals
        out[c] = col
        del col
    return out


# Real development data carries Riot match ids (UUIDs) and tens of thousands of
# matches; synthetic test data carries neither. Data that looks real must come
# with a run token (see judge and prepare).
REAL_DATA_MIN_MATCHES = 20_000
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)


def _looks_real(index: pd.DataFrame) -> bool:
    if len(index) >= REAL_DATA_MIN_MATCHES:
        return True
    return any(_UUID.match(str(m)) for m in bl._obj(index["match_id"].iloc[:200]))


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
    cats: pd.Index | None = None  # every development match id, sorted (_ids_cat)
    dtypes: dict = field(default_factory=dict)   # "rounds"/"events" -> see _edge
    rows: dict = field(default_factory=dict)     # "rounds"/"events" -> _ByMatch
    removed: dict = field(default_factory=dict)  # phantom rounds/states removed, by split


BASELINE_FEATURES = bl.ROUND_INPUTS
BASELINE_LABELS = bl.LABEL_COLS


def _round_key(df: pd.DataFrame, cats: pd.Index) -> np.ndarray:
    return _id_codes(df["match_id"], cats) * 4096 + df["round_no"].to_numpy(np.int64)


def _drop_phantoms(rounds: pd.DataFrame, events: pd.DataFrame, cats: pd.Index):
    """Every round never played (a surrender's padding) and its events
    removed. Returns (rounds, events, surrender_keys, n_removed by
    split), the keys being (match, round) of the moments of surrender (the
    unplayed rounds whose state is valid), which leave the state tables too."""
    if not {"post_played", "post_state_valid"} <= set(rounds.columns):
        raise ValueError("the gate needs post_played and post_state_valid to remove "
                         "phantom rounds (it always loads them)")
    played = rounds["post_played"].astype(bool).to_numpy()
    valid = rounds["post_state_valid"].astype(bool).to_numpy()
    ph = _round_key(rounds[~played & valid], cats)
    gone = rounds[~played]
    n = ({str(k): int(v) for k, v in gone["split"].astype(str).value_counts().items()}
         if "split" in gone else {"all": int(len(gone))})
    if played.all():
        return rounds, events, ph, n
    lost = _round_key(gone, cats)
    rounds = rounds[played].reset_index(drop=True)
    if len(events) and "match_id" in events.columns:
        # Keys only for the events of matches with an unplayed round (a few
        # thousand), not for all 27.7 million events.
        ec = _id_codes(events["match_id"], cats)
        near = np.flatnonzero(np.isin(ec, np.unique(lost // 4096)))
        if len(near):
            k = np.isin(ec[near] * 4096 + events["round_no"].to_numpy(np.int64)[near], lost)
            if k.any():
                drop = np.zeros(len(events), bool)
                drop[near[k]] = True
                events = events[~drop].reset_index(drop=True)
    return rounds, events, ph, n


def _match_states(frame, index: pd.DataFrame) -> pd.DataFrame:
    s = bl.score_states(frame, index)
    s["match_id"] = bl._obj(s["match_id"])
    s["round_no"] = s["round_no"].to_numpy(np.int64)
    s["blue_view"] = bl.perspective_is_blue(s["match_id"])
    s["diff"] = (s["own"] - s["opp"]).to_numpy(np.int64)
    return s


def prepare(kind: str, data: DevData) -> _Prepared:
    """Fit the baseline on train and build the gate's own state tables.
    Development data needs its run's token; so does synthetic-looking data
    that is the size of real data or carries real match ids."""
    _check_access(data, allow=("issued", "judging"))
    return _prepare(kind, data)


def _prepare(kind: str, data: DevData, consume: bool = False) -> _Prepared:
    """consume=True (judge's own call, on data nobody else holds): the raw
    frames are marked in place and let go of, never copied whole."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    index = _with_split(data.index)
    eligible = index[index["eligible"].astype(bool)] if "eligible" in index else index
    cats = pd.Index(sorted(set(bl._obj(index["match_id"]))), dtype=object)
    loaded = getattr(data, "dtypes", None) or {}
    rounds = _with_split(data.rounds, compact=True, inplace=consume)
    events = (_with_split(data.events, compact=True, inplace=consume) if len(data.events)
              else data.events)
    if consume:
        data.rounds = data.events = None
        # Each split's rows contiguous (a stable sort, so the order within a
        # split is unchanged): the training rows and the rest are then views
        # of one table, never copies of it (see _learning).
        rounds, events = _by_split(rounds), _by_split(events)
    rounds, r_was = _internal(rounds, cats, loaded.get("rounds"), inplace=consume)
    events, e_was = _internal(events, cats, loaded.get("events"), inplace=consume)
    events = _drop_derived(events, e_was, index, cats, inplace=consume)
    keep = _member(rounds["match_id"], bl._obj(eligible["match_id"]))
    if not keep.all():
        rounds = rounds[keep].reset_index(drop=True)
    removed = {}
    rounds, events, ph, n_rounds = _drop_phantoms(rounds, events, cats)
    removed["rounds"] = n_rounds
    rows = {"rounds": _ByMatch(rounds["match_id"].cat.codes.to_numpy(), len(cats))}
    if "match_id" in events.columns:
        rows["events"] = _ByMatch(events["match_id"].cat.codes.to_numpy(), len(cats))
    _release()
    _mem("prepare: compact rounds and events")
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
        removed["states"] = {}
        for sp in ("train", "val", "test"):
            s = _match_states(frame_rows(sp), eligible)
            s = s[_split_of(s) == sp]
            gone = np.isin(_round_key(s, cats), ph)
            removed["states"][sp] = int(gone.sum())
            states[sp] = s[~gone].reset_index(drop=True)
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
            states[sp] = _gate_grid(_part(rounds, sp), events, rows.get("events"), cats)
            _mem(f"prepare: {sp} grid")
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
                q = pd.DataFrame({"code": _id_codes(rr["match_id"], cats),
                                  "round_no": rr["round_no"].to_numpy(np.int64),
                                  "r1": r1.predict(rr)})
                left = pd.DataFrame({"code": _id_codes(st["match_id"], cats),
                                     "round_no": st["round_no"].to_numpy(np.int64)})
                r1p = left.merge(q, on=["code", "round_no"], how="left")["r1"].to_numpy()
                start = st["t_ms"].to_numpy() == 0
                p = np.where(start, r1p, p)
            base[sp] = p
    _release()
    return _Prepared(kind, index, rounds, events, matches, states, base, model, cats=cats,
                     dtypes={"rounds": r_was, "events": e_was}, rows=rows, removed=removed)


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
    out = pd.DataFrame({"match_id": _str_ids(df["match_id"])})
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
    """p for every row of `states` (NaN where the candidate gave none). The
    match ids are joined as integer codes: same matches, far less memory."""
    lm = states["match_id"]
    cats = (lm.cat.categories if isinstance(lm.dtype, pd.CategoricalDtype)
            else pd.Index(pd.unique(bl._obj(lm)), dtype=object))
    lc = [_id_codes(lm, cats)] + [states[k].to_numpy(np.int64) for k in keys[1:]]
    rc = [_id_codes(preds["match_id"], cats)] + [preds[k].to_numpy(np.int64)
                                                 for k in keys[1:]]
    rp = preds["p"].to_numpy(np.float64)
    packed = _pack(lc, rc)
    if packed is None:                      # key ranges too wide: a plain join
        on = ["_c", *keys[1:]]
        left = pd.DataFrame(dict(zip(on, lc)))
        right = pd.DataFrame(dict(zip(on, rc))).assign(p=rp)
        return left.merge(right, on=on, how="left")["p"].to_numpy(np.float64)
    kl, kr = packed
    del lc, rc
    order = np.argsort(kr, kind="stable")
    srt = kr[order]
    out = np.full(len(kl), np.nan)
    if len(srt):
        at = np.minimum(np.searchsorted(srt, kl), len(srt) - 1)
        hit = srt[at] == kl
        out[hit] = rp[order[at[hit]]]
    return out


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
        self.cats = prep.cats
        self.r_rows = prep.rows["rounds"]
        self.e_rows = prep.rows.get("events")
        self.m_by = matches.groupby(bl._obj(matches["match_id"])).indices

    def raw(self, mids, states: pd.DataFrame, last_round: int | None = None) -> Inputs:
        """The rounds, events and match rows of `mids` (positions sorted), in
        the dtypes they were loaded with, and `states`. With last_round, only
        rounds up to it, selected before anything is copied."""
        mc = self.cats.get_indexer(pd.Index(bl._obj(list(mids)), dtype=object))
        rp = self.r_rows.rows(mc)
        ep = self.e_rows.rows(mc) if self.e_rows is not None else np.zeros(0, np.int64)
        mp = np.concatenate([self.m_by.get(m, np.zeros(0, np.int64)) for m in mids])
        if last_round is not None:
            rp = rp[self.prep.rounds["round_no"].to_numpy()[rp] <= last_round]
            if len(ep):
                ep = ep[self.prep.events["round_no"].to_numpy()[ep] <= last_round]
        dt = self.prep.dtypes
        r = _edge(self.prep.rounds.iloc[rp].drop(columns="split"),
                  dt.get("rounds", {})).reset_index(drop=True)
        e = _edge(self.prep.events.iloc[ep].drop(columns="split", errors="ignore"),
                  dt.get("events", {})).reset_index(drop=True)
        m = self.matches.iloc[np.sort(mp)].reset_index(drop=True)
        for c in m.select_dtypes("category"):
            m[c] = m[c].cat.remove_unused_categories()
        return Inputs(r, e, m, states.reset_index(drop=True).copy())

    def plain(self, mids, states, last_round: int | None = None) -> Inputs:
        x = self.raw(mids, states, last_round)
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
    ids: dict | None              # None: ids kept
    shift: int

    @classmethod
    def make(cls, all_ids, rng, shift: int | None = None) -> "_Disguise":
        """Fresh ids, order-preserving: the sorted fresh ids go to the sorted
        old ids, so sorting by match id gives the same order before and after."""
        ids = sorted(set(str(m) for m in all_ids))
        new: set[str] = set()
        while len(new) < len(ids):
            new.update(f"g{int(v):016x}" for v in
                       rng.integers(0, 2**62, size=len(ids) - len(new)))
        if shift is None:
            shift = -7 * DAY * int(rng.integers(1, DISGUISE_MAX_WEEKS + 1))
        return cls(dict(zip(ids, sorted(new))), shift)

    @classmethod
    def identity(cls) -> "_Disguise":
        return cls(None, 0)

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
        if "match_id" in df.columns and self.ids is not None:
            upd["match_id"] = self._ids_of(df["match_id"])
        if "started_at" in df.columns and self.shift:
            upd["started_at"] = pd.Series(df["started_at"].to_numpy(np.int64) + self.shift,
                                          index=df.index)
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
    want["match_id"] = _str_ids(want["match_id"])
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


ALL_REQUIREMENTS = (("predictions", "contract"), ("surrender", "contract"), ("slice", "6"), ("declared", "6"),
                    ("consistency", "3"), ("no_future", "3"), ("antisymmetry", "4"),
                    ("refit", "3"), ("half_refit", "3"), ("shuffled", "5"), ("opening", "7"),
                    ("sanity", "7"),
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
    p aligned to the rows of `states`. Every re-run of the candidate's code
    over many matches goes through here, so its memory is bounded by a chunk."""
    out = np.full(len(states), np.nan)
    by = _rows_by_match(states)
    mids = list(by)
    for lo in range(0, len(mids), CHUNK_MATCHES):
        part = mids[lo:lo + CHUNK_MATCHES]
        rows = np.concatenate([by[m] for m in part])
        st = _key_dtypes(states.iloc[rows], keys)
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
    matches, cut from the gate's own frames, with their true labels. x_tr
    holds the gate's compact rows; inputs() builds what fit is handed."""
    x_tr: Inputs
    lab_tr: pd.DataFrame
    day_tr: np.ndarray
    was: dict = field(default_factory=dict)        # "rounds"/"events" -> see _edge

    def inputs(self, d: "_Disguise | None" = None) -> Inputs:
        """The training inputs in the dtypes they were loaded with (state
        keys plain: match ids as strings, integers int64), disguised by d if
        given. Built per call, so the gate holds only the compact rows."""
        x = Inputs(_edge(self.x_tr.rounds, self.was.get("rounds", {}), prune=False),
                   _edge(self.x_tr.events, self.was.get("events", {}), prune=False),
                   self.x_tr.matches, self.x_tr.states)
        if d is not None:
            x = d.inputs(x)
        return Inputs(x.rounds, x.events, x.matches,
                      _key_dtypes(x.states, list(x.states.columns)))


def _key_dtypes(st: pd.DataFrame, keys) -> pd.DataFrame:
    """State keys as handed to candidate code: match_id, then int64 integers
    (the gate stores them compactly)."""
    m = st["match_id"]
    cols = {"match_id": (np.asarray(bl._obj(m), dtype=object)
                         if isinstance(m.dtype, pd.CategoricalDtype) else m.to_numpy(copy=True))}
    for k in keys[1:]:
        cols[k] = st[k].to_numpy(np.int64, copy=True)
    ids = cols.pop("match_id")
    out = pd.DataFrame(cols, index=st.index, copy=False)
    # Plain Python strings (object), one per match shared by its rows: the
    # inferred Arrow string dtype would copy every row's bytes.
    out.insert(0, "match_id", pd.Series(ids, index=st.index, copy=False,
                                        dtype=object if isinstance(m.dtype, pd.CategoricalDtype)
                                        else m.dtype))
    return out


def _part(df: pd.DataFrame, which: str, invert: bool = False) -> pd.DataFrame:
    """The rows of one split (or all but it): a view, not a copy, when they
    are contiguous, as judge's own tables are (see _prepare)."""
    if not len(df) or "split" not in df:
        return df
    sel = (df["split"] == which).to_numpy()
    if invert:
        sel = ~sel
    at = np.flatnonzero(sel)
    if not len(at):
        return df.iloc[:0]
    if at[-1] - at[0] + 1 == len(at):
        return df.iloc[at[0]: at[-1] + 1]
    return df[sel]


def _learning(prep: "_Prepared", matches: pd.DataFrame, kind: str, keys,
              train_ids) -> _Learning:
    """The declared training matches as the gate hands them to fit. Every
    declared id must be an eligible development match in the training slice:
    the refit trains on exactly these, so none may be dropped silently."""
    idx = prep.index
    ok = idx["split"].astype(str).to_numpy() == "train"
    if "eligible" in idx:
        ok &= idx["eligible"].astype(bool).to_numpy()
    allowed = set(bl._obj(idx.loc[ok, "match_id"]))
    ids = list(dict.fromkeys(str(m) for m in train_ids))
    bad = [m for m in ids if m not in allowed]
    if bad:
        raise CandidateError(
            f"{len(bad):,} declared training ids are not eligible development matches "
            f"of the training slice, so the gate cannot hand them to fit: "
            + ", ".join(map(str, bad[:5])) + (" ..." if len(bad) > 5 else ""))
    if not ids:
        raise CandidateError("no training match ids declared")
    mids = set(ids)

    def only(df):
        """The declared matches' rows, from the training slice (a view when
        the slice is contiguous and every match in it is declared)."""
        if not len(df):
            return df
        df = _part(df, "train")
        keep = _member(df["match_id"], mids)
        return df if keep.all() else df[keep]
    r = only(prep.rounds).drop(columns="split")
    e = only(prep.events).drop(columns="split", errors="ignore") if len(prep.events) \
        else prep.events
    st = prep.states["train"]
    keep = _member(st["match_id"], mids)
    st = st if keep.all() else st[keep]
    m = matches[_isin(matches["match_id"], mids)]
    if kind == "match":
        i = idx[_isin(idx["match_id"], mids)]
        lab = pd.DataFrame({"match_id": bl._obj(i["match_id"]),
                            "y": (bl._obj(i["winner"]) == "Blue").astype(np.int8)})
        day = i["started_at"].to_numpy(np.int64) // DAY
    else:
        s = st[st["t_ms"].to_numpy() == 0]    # each played round's first state
        lab = pd.DataFrame({"match_id": bl._obj(s["match_id"]),
                            "round_no": s["round_no"].to_numpy(np.int64),
                            "y": s["y"].to_numpy(np.int8)})
        day = s["started_at"].to_numpy(np.int64) // DAY
    # The state keys in their own (compact) arrays, so that the gate's
    # training state table can be let go of.
    xs = pd.DataFrame({k: (st[k].array.copy() if k == "match_id" else st[k].to_numpy().copy())
                       for k in keys})
    x = Inputs(r.reset_index(drop=True), e.reset_index(drop=True) if len(e) else e,
               m.reset_index(drop=True), xs)
    return _Learning(x, lab.reset_index(drop=True), day,
                     {k: prep.dtypes.get(k, {}) for k in ("rounds", "events")})


def training_inputs(data: DevData, kind: str, train_match_ids,
                    prior=None) -> tuple[Inputs, pd.DataFrame]:
    """Exactly what the gate's refit hands fit(inputs, labels), before the
    disguise: the declared training matches cut from the gate's own frames
    (with matches.prior_blue if a prior table is given), and their labels.
    For builders: fit on disguise(*training_inputs(...)) and on the plain
    inputs must give the same predictions, or the refit fails. Builds only
    the training slice; judges nothing."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    index = _with_split(data.index)
    eligible = index[index["eligible"].astype(bool)] if "eligible" in index else index
    ids = set(_ids(train_match_ids))
    keep = set(bl._obj(eligible["match_id"])) & ids
    cats = pd.Index(sorted(set(bl._obj(index["match_id"]))), dtype=object)
    loaded = getattr(data, "dtypes", None) or {}
    rounds, r_was = _internal(_with_split(data.rounds, compact=True), cats,
                              loaded.get("rounds"))
    rounds = rounds[_member(rounds["match_id"], keep)].reset_index(drop=True)
    events, e_was = data.events, dict(loaded.get("events") or {})
    if len(events):
        events, e_was = _internal(_with_split(events, compact=True), cats,
                                  loaded.get("events"))
        events = events[_member(events["match_id"], keep)].reset_index(drop=True)
    matches = pd.DataFrame({"match_id": bl._obj(eligible["match_id"]),
                            "started_at": eligible["started_at"].to_numpy(np.int64),
                            "map": bl._obj(eligible["map"])})
    if prior is not None:
        src = prior.get("table") if isinstance(prior, dict) else prior
        pt = _read_table(src)
        have = dict(zip(pt["match_id"].astype(str), pd.to_numeric(pt["p"], errors="coerce")))
        matches["prior_blue"] = (pd.Series(bl._obj(matches["match_id"])).map(have)
                                 .to_numpy(np.float64))
    rounds, events, ph, _ = _drop_phantoms(rounds, events, cats)
    if kind == "match":
        # States of every eligible match (score_states needs each frame match's
        # winner), then the declared ones (_learning keeps those).
        s = _match_states(data.frames["train"], eligible)
        s = s[(_split_of(s) == "train") & _isin(s["match_id"], keep)]
        st = s[~np.isin(_round_key(s, cats), ph)].reset_index(drop=True)
    else:
        ev_rows = _ByMatch(events["match_id"].cat.codes.to_numpy(), len(cats)) \
            if len(events) else None
        st = _gate_grid(_part(rounds, "train"), events, ev_rows, cats)
    prep = _Prepared(kind, index, rounds, events, matches, {"train": st}, {}, {}, cats=cats,
                     dtypes={"rounds": r_was, "events": e_was})
    learn = _learning(prep, matches, kind, KEYS[kind], _ids(train_match_ids))
    return learn.inputs(), learn.lab_tr


def disguise(x: Inputs, labels: pd.DataFrame | None = None,
             seed: int = 0) -> tuple[Inputs, pd.DataFrame | None]:
    """A disguise like the gate's: fresh match ids (sorted fresh ids for the
    sorted old ones, so the order by match id is kept) and start times
    shifted a whole number of weeks. For builders checking that their fit
    does not depend on match-id values or the calendar."""
    ids = set()
    for df in (x.matches, x.states, x.rounds, x.events):
        if isinstance(df, pd.DataFrame) and "match_id" in df.columns:
            m = df["match_id"]
            # A categorical's unused categories are renamed too (training_inputs
            # gives every development id as a category).
            ids |= set(map(str, m.cat.categories) if isinstance(m.dtype, pd.CategoricalDtype)
                       else bl._obj(m))
    d = _Disguise.make(ids, np.random.default_rng(seed))
    return d.inputs(x), (d.frame(labels) if labels is not None else None)


def _newton_logit(X: np.ndarray, y: np.ndarray, iters: int = 50,
                  ridge: float = 1e-6) -> np.ndarray:
    """Logistic regression with no intercept, by Newton's method."""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(X @ beta)))
        g = X.T @ (y - p) - ridge * beta
        h = X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(h, g)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-12:
            break
    return beta


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def _fit_weight(offset: np.ndarray, x: np.ndarray, y: np.ndarray, iters: int = 50) -> float:
    """The one weight w of logit p = offset + w * x, by Newton's method (no
    intercept). 0 when x carries nothing."""
    w = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(offset + w * x)))
        h = float(np.sum(x * x * p * (1 - p)))
        if not h > 0:
            break
        step = float(np.sum(x * (y - p))) / h
        w += step
        if abs(step) < 1e-12:
            break
    return w


def _prior_baseline(prep: "_Prepared", have: dict) -> tuple[dict, dict, dict, tuple]:
    """The baseline of a match model that declares a prior: B1 plus the
    prior. A logistic fitted on train with two inputs, B1's logit and the
    prior's logit, both for the perspective team, and no intercept, so it
    stays antisymmetric. An honest prior's own skill is then part of the
    baseline, not of the in-match gain. Validation states whose match has no
    usable prior keep plain B1 (the declared check fails such a prior)."""
    b1 = prep.baseline_model["B1"]

    def feats(st):
        b = b1.predict_frame(st) if len(st) else np.zeros(0)
        pr = pd.Series(bl._obj(st["match_id"])).map(have).to_numpy(np.float64)
        pv = np.where(st["blue_view"].to_numpy(bool), pr, 1 - pr)
        ok = np.isfinite(pv) & (pv > 0) & (pv < 1)
        return np.column_stack([_logit(b), _logit(np.where(ok, pv, 0.5))]), ok
    tr = prep.states["train"]
    X, ok = feats(tr)
    beta = _newton_logit(X[ok], tr["y"].to_numpy(np.float64)[ok]) if ok.any() \
        else np.array([1.0, 0.0])
    out, one, val_x = {}, {}, (np.zeros((0, 2)), np.zeros(0, bool))
    for sp in ("val", "test"):
        st = prep.states[sp]
        if not len(st):
            out[sp] = one[sp] = np.zeros(0)
            continue
        Xs, oks = feats(st)
        if sp == "val":
            val_x = (Xs, oks)
        out[sp] = np.where(oks, 1.0 / (1.0 + np.exp(-(Xs @ beta))), prep.base[sp])
        # The prior at weight 1 on top of B1: no weight learned on train-era
        # priors, so a train-era prior that was over-confident cannot shrink
        # the validation-era prior's skill out of the baseline (review, E3).
        one[sp] = np.where(oks, 1.0 / (1.0 + np.exp(-(Xs[:, 0] + Xs[:, 1]))), prep.base[sp])
    return out, one, {"b1_logit_coef": float(beta[0]), "prior_logit_coef": float(beta[1]),
                      "train_states": int(ok.sum())}, val_x


def _oracle_baseline(prep: "_Prepared", val_x: tuple, y: np.ndarray,
                     fit_rows: np.ndarray) -> tuple[np.ndarray, float, float]:
    """B1 + the prior at the one weight that fits the VALIDATION states in
    fit_rows best (logit p = B1 logit + w x prior logit, no intercept, so it
    stays antisymmetric). An oracle in the baseline's favour: the gap between
    a train-era weight and the validation era's cannot be scored as in-match
    gain (review: a hand-set weight between the fitted weight and 1 passed
    with no in-match skill). Returns its validation predictions, w, and the
    weight fitted on all validation states (reported)."""
    X, ok = val_x
    w = w_all = 0.0
    m = fit_rows & ok
    if m.any():
        w = _fit_weight(X[m, 0], X[m, 1], y[m].astype(np.float64))
    if ok.any():
        w_all = _fit_weight(X[ok, 0], X[ok, 1], y[ok].astype(np.float64))
    p = np.where(ok, 1.0 / (1.0 + np.exp(-(X[:, 0] + w * X[:, 1]))), prep.base["val"])
    return p, float(w), float(w_all)


def prior_manifest_path(table) -> Path:
    """Where a prior table's manifest must be: <table stem>.manifest.json."""
    t = Path(table)
    return t.with_name(t.stem + ".manifest.json")


def _check_prior(prior: dict, need: set, start_of: dict) -> tuple[dict | None, list, list, dict]:
    """Read and check a declared prior: the table, its manifest, coverage
    and range. Returns (match_id -> p, issues, notes, numbers)."""
    issues, notes, numbers = [], [], {}
    src = prior.get("table") if isinstance(prior, dict) else None
    if prior.get("scheme") != PRIOR_SCHEME:
        issues.append(f"prior scheme {prior.get('scheme')!r}: a prior must be "
                      f"{PRIOR_SCHEME} out of fold")
    if not isinstance(src, (str, Path)):
        issues.append("the prior table must be a file (.csv or .parquet) with its "
                      "manifest beside it, not an in-memory table")
        return None, issues, notes, numbers
    try:
        path = confine(src, "prior table")
        raw = _read_table(path)
        if not {"match_id", "p", "fitted_through"} <= set(raw.columns):
            raise CandidateError("prior table needs match_id, p, fitted_through")
        pt = pd.DataFrame({"match_id": raw["match_id"].astype(str).to_numpy(dtype=object),
                           "p": pd.to_numeric(raw["p"], errors="coerce").to_numpy(np.float64),
                           "fitted_through": pd.to_numeric(raw["fitted_through"],
                                                           errors="coerce")})
    except (CandidateError, OSError, ValueError, AttributeError) as e:
        issues.append(f"prior table unreadable: {e}")
        return None, issues, notes, numbers
    numbers["prior_table_sha256"] = _sha_file(path)
    # The manifest: how the table was made, and what each fold saw.
    mpath = prior_manifest_path(path)
    try:
        man = json.loads(confine(mpath, "prior manifest").read_text(encoding="utf-8"))
        if not isinstance(man, dict):
            raise ValueError("not a JSON object")
    except (CandidateError, OSError, ValueError) as e:
        issues.append(f"prior manifest {mpath.name} missing or unreadable ({e}); it must "
                      f"record the producing command, the commit, the table's sha256 "
                      f"and the fitted-through boundary of every fold")
        man = None
    if man is not None:
        numbers["prior_manifest_sha256"] = _sha_file(mpath)
        if man.get("sha256") != numbers["prior_table_sha256"]:
            issues.append("the prior table's sha256 does not match its manifest: the "
                          "table changed after the manifest was written")
        for k in ("command", "commit"):
            if not (isinstance(man.get(k), str) and man[k].strip()):
                issues.append(f"the prior manifest lacks {k!r}")
        folds = man.get("folds")
        bounds = set()
        if isinstance(folds, dict) and folds:
            for name, f in folds.items():
                ft = f.get("fitted_through") if isinstance(f, dict) else None
                if not isinstance(ft, int) or isinstance(ft, bool):
                    issues.append(f"prior manifest fold {name!r} has no integer "
                                  f"fitted_through")
                    continue
                bounds.add(ft)
                lo = f.get("fitted_through_min")
                if isinstance(lo, int) and not isinstance(lo, bool):
                    bounds.add(lo)
        else:
            issues.append("the prior manifest lists no folds")
        if bounds:
            off = pt["fitted_through"].dropna()
            off = int((~off.astype(np.int64).isin(sorted(bounds))).sum())
            if off:
                issues.append(f"{off:,} prior rows have a fitted_through that is no "
                              f"fold boundary in the manifest")
        numbers["prior_manifest"] = {k: man.get(k) for k in ("command", "commit", "dirty")}
    dup = pt[pt["match_id"].duplicated(keep=False)]
    dup_need = sorted(set(dup["match_id"]) & need)
    if dup_need:
        issues.append(f"{len(dup_need):,} validation or training matches have more than "
                      f"one prior row (e.g. {dup_need[:2]})")
    pt = pt.drop_duplicates("match_id")
    have = dict(zip(pt["match_id"], pt["p"]))
    lacking = [m for m in need if m not in have]
    if lacking:
        issues.append(f"prior missing for {len(lacking):,} validation or training "
                      f"matches (e.g. {sorted(lacking)[:2]})")
    rel = pt[pt["match_id"].isin(need)]
    bad = int((~np.isfinite(rel["p"]) | (rel["p"] <= 0) | (rel["p"] >= 1)).sum())
    if bad:
        issues.append(f"{bad:,} prior p values of validation or training matches are "
                      f"not strictly inside (0, 1)")
    st = rel["match_id"].map(start_of)
    ft = rel["fitted_through"]
    inside = int(((ft >= st) | ft.isna()).sum())
    if inside:
        issues.append(f"{inside:,} prior rows were fitted through their own match's "
                      f"start or later (in-sample, by the declared fitted_through, "
                      f"which the gate cannot verify further)")
    if not issues:
        notes.append(f"prior table and manifest check out ({len(rel):,} matches covered, "
                     f"one prior each, all inside (0, 1), fitted before each match)")
    return have, issues, notes, numbers


def _refit(cand, learn: _Learning | None, learn_err: str | None, pool: "_Pool",
           val: pd.DataFrame, keys, file_p, all_ids, rng):
    """Rule 3 on the learner: the gate calls fit(declared training matches,
    true labels) on disguised inputs, predicts all of validation through the
    chunked re-run, and requires the prediction file back. Returns the
    requirement and the refit's validation predictions (None if none)."""
    if cand.fit is None:
        return Requirement("refit", "3", "FAIL", "no fit(inputs, labels) callable: the "
                           "gate cannot refit the learner"), None
    if learn is None:
        return Requirement("refit", "3", "FAIL", f"the gate cannot build the training "
                           f"inputs: {learn_err}"), None
    d = _Disguise.make(all_ids, rng)
    _release()
    _mem("refit: gate holding, before the inputs are built")
    try:
        x = learn.inputs(d)
        _mem("refit: disguised training inputs built")
        model = _call_fit(cand.fit, x, d.frame(learn.lab_tr))
        del x
        _release()
        _mem("refit: fitted")
        p = _rerun_all(model, pool, val, keys, d)
    except CandidateError as e:
        return Requirement("refit", "3", "FAIL", f"refit could not be run: {e}"), None
    err = _max_abs(p, file_p)
    n = learn.lab_tr["match_id"].nunique()
    why = ""
    if err > TOLERANCE:
        why = (": a small mismatch, typical of a learner that is not deterministic "
               "under the re-run (training-row order, thread count, an unseeded random "
               "draw, summation order). Make fit deterministic and independent of the "
               "match-id values and the row order; gate.training_inputs and "
               "gate.disguise reproduce exactly what the gate hands fit"
               if err <= REFIT_SMALL_ERROR else
               ": the file does not come from this learner trained on these matches "
               "(a lookup by match id or calendar time, a component fitted outside "
               "the declared training matches, or training ids that are not the "
               "ones the model saw)")
    return _req("refit", "3", err <= TOLERANCE,
                f"fit on the {n:,} declared training matches (true labels, disguised "
                f"inputs), then predict on all validation, reproduces the file to "
                f"{err:.1e} (tolerance {TOLERANCE:g})" + why,
                max_error=err, n_train=n), p


def _half_refit(cand, learn: "_Learning | None", learn_err, pool: "_Pool",
                val: pd.DataFrame, st_by, keys, file_p, refit_err, all_ids,
                seed) -> tuple["Requirement | None", "dict | None"]:
    """Rule 3, half_refit, first part: fit on a seeded random half of the
    declared training matches (disguised) and predict sampled validation
    matches. Returns (a FAIL if it could not run, else None) and the state
    _half_refit_verdict decides on, once rule 5's shuffled-label refits have
    predicted the same rows. A learner that returns the same model whatever
    it is handed (frozen: fitted elsewhere, e.g. on validation, and baked in)
    moves under neither."""
    if cand.fit is None:
        return Requirement("half_refit", "3", "FAIL", "no fit(inputs, labels) callable"), None
    if learn is None:
        return Requirement("half_refit", "3", "FAIL", f"the gate cannot build the training "
                           f"inputs: {learn_err}"), None
    mids = np.sort(pd.unique(bl._obj(learn.lab_tr["match_id"])).astype(object))
    if len(mids) < 2:
        return Requirement("half_refit", "3", "FAIL", "fewer than two training matches: "
                           "no half to refit on"), None
    rng = np.random.default_rng([seed, 13])
    half = set(mids[rng.choice(len(mids), len(mids) // 2, replace=False)])
    check = _sample(list(st_by), HALF_CHECK_MATCHES, rng)
    rows = np.sort(np.concatenate([st_by[m] for m in check]))
    # A learner the refit found merely non-deterministic (a miss up to
    # REFIT_SMALL_ERROR) moves by that much on its own: such moves do not count.
    # A larger miss is the refit's to report; the threshold stays 1e-9 then.
    tol = TOLERANCE
    if refit_err is not None and np.isfinite(refit_err) and refit_err <= REFIT_SMALL_ERROR:
        tol = max(TOLERANCE, 2 * float(refit_err))
    d = _Disguise.make(all_ids, np.random.default_rng([seed, 17]))
    try:
        sub = _subset_learning(learn, half)
        model = _call_fit(cand.fit, sub.inputs(d), d.frame(sub.lab_tr))
        del sub
        _release()
        p = _rerun_all(model, pool, val.iloc[rows], keys, d)
    except CandidateError as e:
        return Requirement("half_refit", "3", "FAIL",
                           f"the half refit could not be run: {e}"), None
    return None, {"p": p, "rows": rows, "ref": file_p[rows], "tol": tol, "half": len(half),
                  "n_train": len(mids), "n_check": len(check)}


def _half_refit_verdict(st: dict, shuffled_p: list) -> Requirement:
    """Rule 3, half_refit, the decision: a checked state counts as moved if
    the half refit OR any shuffled-label refit (rule 5's) moved it by more
    than the tolerance. NaN counts as moved."""
    ref, tol = st["ref"], st["tol"]
    delta = np.abs(st["p"] - ref)
    moved_half = ~(delta <= tol)
    moved_shuf = np.zeros(len(ref), bool)
    for q in shuffled_p:
        moved_shuf |= ~(np.abs(q - ref) <= tol)
    moved_any = moved_half | moved_shuf
    moved = float(np.mean(moved_any)) if len(ref) else 0.0
    ok = moved >= HALF_MIN_MOVED
    share = (lambda m: float(np.mean(m)) if len(m) else 0.0)
    return _req(
        "half_refit", "3", ok,
        f"fit on a random half ({st['half']:,} of {st['n_train']:,}) of the declared "
        f"training matches (disguised) and on {len(shuffled_p)} shuffled-label "
        f"training sets (rule 5's refits), predicted on {st['n_check']:,} validation "
        f"matches ({len(ref):,} states): {moved:.1%} of the states moved by more than "
        f"{tol:.1e} under at least one of them (half refit alone {share(moved_half):.1%}, "
        f"shuffled refits alone {share(moved_shuf):.1%}; needs at least "
        f"{HALF_MIN_MOVED:.0%})"
        + ("" if ok else ". fit returns the same model whatever matches and outcomes it "
           "is handed: its fitted part does not come from the declared training "
           "matches (a frozen model, e.g. one fitted on validation, or one with no "
           "fitted part at all)"),
        moved_share=moved, moved_share_half=share(moved_half),
        moved_share_shuffled=share(moved_shuf), shuffled_refits=len(shuffled_p),
        threshold=tol, half_train=st["half"], checked_states=len(ref),
        max_change=float(np.nanmax(delta)) if len(delta) else 0.0)


def _shuffled(cand, learn: _Learning | None, pool: "_Pool", val: pd.DataFrame, keys,
              y_true, blue, base_c, rows, all_ids, seed, p_true,
              keep: "tuple | None" = None) -> Requirement:
    """Rule 5, reported only (status INFO): the learner refitted on training
    outcomes permuted within day, and on their complement. See the rule 5
    comment at the top of this module for why it no longer decides. With
    keep = (rows, list), each shuffled refit's predictions on those rows are
    appended to the list (half_refit decides on them)."""
    if cand.fit is None or learn is None:
        return Requirement("shuffled", "5", "INFO", "not run: no learner to refit "
                           "(see refit); reported only, never deciding")
    d = _Disguise.make(all_ids, np.random.default_rng([seed, 5]))
    mids = pd.unique(bl._obj(learn.lab_tr["match_id"]))
    n_all = len(mids)
    if n_all > SHUFFLE_MAX_TRAIN:
        pick = np.random.default_rng([seed, 7]).choice(n_all, SHUFFLE_MAX_TRAIN,
                                                       replace=False)
        learn = _subset_learning(learn, set(mids[np.sort(pick)]))
        p_true = None
    try:
        if p_true is None:        # subsampled, or the refit failed: disguised as documented
            p_true = _rerun_all(_call_fit(cand.fit, learn.inputs(d),
                                          d.frame(learn.lab_tr)), pool, val, keys, d)
        draws = shuffle_draws(cand.fit, learn, pool, val, keys, y_true, blue, base_c,
                              rows, all_ids, seed, pairs=SHUFFLE_PAIRS, disguise=d,
                              keep=keep)
    except CandidateError as e:
        return Requirement("shuffled", "5", "INFO", f"not run: refit failed ({e}); "
                           f"reported only, never deciding")
    c_true = np.where(blue, p_true, 1 - p_true) if blue is not None else p_true
    g_true = float((log_loss_rows(base_c[rows], y_true[rows])
                    - log_loss_rows(c_true[rows], y_true[rows])).mean())
    n_used = learn.lab_tr["match_id"].nunique()
    detail = (f"reported only, never deciding. Learner refitted on "
              f"{n_used:,} of {n_all:,} training matches with true outcomes, with "
              f"outcomes permuted within day, and with their complement; log-loss gain over the "
              f"applicable baseline on the primary states: true-label refit "
              f"{g_true:+.4f}; shuffled refits "
              + ", ".join(f"{x['gain_vs_baseline']:+.4f}" for x in draws)
              + "; gain over a constant: "
              + ", ".join(f"{x['gain_vs_constant']:+.4f}" for x in draws)
              + "; AUC " + ", ".join(f"{x['auc']:.3f}" for x in draws))
    return Requirement("shuffled", "5", "INFO", detail,
                       {"draws": draws, "true_gain_vs_baseline": g_true,
                        "train_matches": n_used, "train_matches_declared": n_all})


def _subset_learning(learn: _Learning, mids: set) -> _Learning:
    x = learn.x_tr

    def cut(df):
        return df[_member(df["match_id"], mids)].reset_index(drop=True) if len(df) else df
    keep = _isin(learn.lab_tr["match_id"], mids)
    return _Learning(Inputs(cut(x.rounds), cut(x.events), cut(x.matches), cut(x.states)),
                     learn.lab_tr[keep].reset_index(drop=True), learn.day_tr[keep], learn.was)


def shuffle_draws(fit, learn: _Learning, pool: "_Pool", val: pd.DataFrame, keys, y_true,
                  blue, base_c, rows, all_ids, seed, *, pairs: int,
                  disguise: "_Disguise | None" = None,
                  keep: "tuple | None" = None) -> list[dict]:
    """Refit `fit` on within-day permutations of the training labels and on
    their complements; per refit, on true validation outcomes, the log-loss
    gain over the baseline `base_c` and over a constant (the refit's own
    training base rate) on `rows`, and the AUC there. Raises CandidateError
    if a refit fails."""
    d = disguise or _Disguise.make(all_ids, np.random.default_rng([seed, 5]))
    x_tr = learn.inputs(d)
    y_tr = learn.lab_tr["y"].to_numpy()
    yv = y_true[rows]
    draws = []
    for k in range(pairs):
        rng = np.random.default_rng([seed, k])
        perm = _permute_within_day(y_tr, learn.day_tr, rng)
        for half, yy in (("permuted", perm), ("complement", 1 - perm)):
            model = _call_fit(fit, x_tr, d.frame(learn.lab_tr.assign(y=yy.astype(np.int8))))
            p = _rerun_all(model, pool, val, keys, d)
            if keep is not None:
                keep[1].append(p[keep[0]].copy())
            c = np.where(blue, p, 1 - p) if blue is not None else p
            const = float(np.mean(yy))
            cc = (np.where(blue, const, 1 - const) if blue is not None
                  else np.full(len(p), const))
            draws.append({"pair": k, "half": half,
                          "gain_vs_baseline": float((log_loss_rows(base_c[rows], yv)
                                                     - log_loss_rows(c[rows], yv)).mean()),
                          "gain_vs_constant": float((log_loss_rows(cc[rows], yv)
                                                     - log_loss_rows(c[rows], yv)).mean()),
                          "auc": _auc(yv, c[rows]), "p_sd": float(np.std(c[rows]))})
    return draws


def _gate_refit_predictions(cand, learn: _Learning, pool: "_Pool", prep: "_Prepared",
                            keys) -> pd.DataFrame:
    """Known-answer candidates only: the prediction file is the gate's own
    undisguised fit of the learner, predicted on validation and dev-test, and
    that fitted model becomes `predict`."""
    model = _call_fit(cand.fit, learn.inputs(), learn.lab_tr)
    cand.predict = model
    _release()
    _mem("gate-refit predictions: fitted")
    parts = []
    for sp in ("val", "test"):
        st = prep.states[sp]
        if len(st):
            p = _rerun_all(model, pool, st, keys, _Disguise.identity())
            parts.append(pd.DataFrame({k: st[k].array if k == "match_id" else st[k].to_numpy()
                                       for k in keys}).assign(p=p))
    return pd.concat(parts, ignore_index=True)


def judge(cand: Candidate, data: DevData, *, check_seed: int = 0,
          boot: int = SE_DRAWS, report_draws: int = REPORT_DRAWS,
          prepared: _Prepared | None = None, digest: str | None = None) -> Result:
    """Every requirement, decided by the gate from its own data.

    On development data (from load_development) this consumes the run's
    token: one token, one judgement. The verdict line is written to the
    ledger here, before judge returns (an ERROR line if it raises), and
    `Result.ledger` holds the attempt information. Development data is
    consumed: without `prepared`, its raw frames are let go of as soon as
    the gate's own tables are built. Synthetic data needs no token, writes
    nothing and is left as it was."""
    if cand.kind not in KINDS:
        raise ValueError(f"candidate kind must be one of {KINDS}, not {cand.kind!r}")
    token = _claim(data)
    t0 = time.time()
    _mem("start")
    box = [data]
    del data                                  # let the raw frames go after prepare
    if token is None and prepared is not None and _looks_real(prepared.index):
        raise GateRefused("these prepared tables look like development data: judge "
                          "them with the run's own data and token, through "
                          "tools/inmatch_gate.py")
    if token is None:
        return _judge(cand, box, check_seed=check_seed, boot=boot,
                      report_draws=report_draws, prepared=prepared, smoke=True,
                      consume=False)
    try:
        res = _judge(cand, box, check_seed=check_seed, boot=boot,
                     report_draws=report_draws, prepared=prepared,
                     smoke=token.kind == SMOKE, consume=True)
    except BaseException as e:                # noqa: BLE001 -- ledger first
        err = f"{type(e).__name__}: {e}"
        finish_run(token, ledger_entry(token.kind, cand.name, digest, "ERROR", error=err,
                                       model_kind=cand.kind, resources=_resources(t0),
                                       modules=_modules_now(cand)))
        raise
    res.ledger = finish_run(token, ledger_entry(token.kind, cand.name, digest, res.verdict,
                                                result=res, model_kind=cand.kind,
                                                resources=_resources(t0),
                                                modules=_modules_now(cand)))
    return res


def _ordered(reqs: dict) -> list:
    return [reqs[n] for n, _ in ALL_REQUIREMENTS if n in reqs]


def _judge(cand: Candidate, box: list, *, check_seed, boot, report_draws, prepared,
           smoke: bool, consume: bool) -> Result:
    kind = cand.kind
    keys = KEYS[kind]
    rng = np.random.default_rng(check_seed)
    reqs: dict[str, Requirement] = {}

    def stop(why):
        for n, r in ALL_REQUIREMENTS:
            reqs.setdefault(n, Requirement(n, r, "NOT RUN", why))
        return Result(kind, cand.name, _ordered(reqs), {}, [], check_seed)

    # --- refused in this epoch: anything fitted on validation ----------------
    if cand.validation_fitted:
        names = [c.get("name") if isinstance(c, dict) else c for c in cand.validation_fitted]
        reqs["declared"] = _req(
            "declared", "6", False,
            f"declares components fitted on validation ({names}): refused in this "
            f"epoch; fit everything inside the training slice (train_match_ids). The "
            f"gate then refits it and holds it to the file. An in-sample validation "
            f"stage declared out of fold passed every other rule in review")
        return stop("validation-fitted components are refused")

    owned = prepared is None
    prep = _prepare(kind, box.pop(), consume=consume) if owned else prepared
    _mem("prepared")
    val, test = prep.states["val"], prep.states["test"]
    all_ids = bl._obj(prep.index["match_id"])
    reqs["surrender"] = _removed_note(kind, prep.removed)

    # --- rule 6a: training matches, checked against the gate's own index ---
    bounds = dsplit.boundaries()
    issues = []
    if isinstance(cand.train_match_ids, str) and cand.train_match_ids == ALL_TRAIN:
        ix = prep.index
        ok_tr = ix["split"].astype(str).to_numpy() == "train"
        if "eligible" in ix:
            ok_tr &= ix["eligible"].astype(bool).to_numpy()
        train_ids = sorted(bl._obj(ix.loc[ok_tr, "match_id"])) if smoke else []
        if not smoke:
            issues.append(f"train_match_ids={ALL_TRAIN!r} is for known-answer smoke runs "
                          f"only")
    else:
        train_ids = _ids(cand.train_match_ids)
    if cand.train_end is None or int(cand.train_end) > bounds.train_end:
        issues.append(f"recorded train end {cand.train_end} is not at or before "
                      f"TRAIN_END {bounds.train_end}")
    if not train_ids:
        issues.append("no training match ids recorded")
    start_of = dict(zip(all_ids, prep.index["started_at"].to_numpy(np.int64)))
    elig_of = (dict(zip(all_ids, prep.index["eligible"].astype(bool).to_numpy()))
               if "eligible" in prep.index else {})
    unknown = [m for m in train_ids if m not in start_of]
    late = [m for m in train_ids if m in start_of and start_of[m] >= bounds.train_end]
    inel = [m for m in train_ids if m in start_of and not elig_of.get(m, True)]
    if unknown:
        issues.append(f"{len(unknown):,} training ids are not development matches "
                      f"(e.g. {unknown[:2]})")
    if late:
        issues.append(f"{len(late):,} training matches start at or after TRAIN_END "
                      f"by the gate's own match index (e.g. {late[:2]})")
    if inel:
        issues.append(f"{len(inel):,} training ids are ineligible development matches "
                      f"the gate does not hand to fit (e.g. {inel[:2]})")
    last = max((start_of[m] for m in train_ids if m in start_of), default=None)
    reqs["slice"] = _req("slice", "6", not issues, "; ".join(issues) or
                         f"{len(train_ids):,} training matches, the last starting "
                         f"{last} by the gate's match index, all eligible and before "
                         f"TRAIN_END {bounds.train_end}; the refit trains on exactly "
                         f"these", n_train_ids=len(train_ids), last_train_start=last)

    # --- the declared prior (read before any candidate code runs) ----------
    matches = prep.matches.copy()
    prior_issues, prior_notes, prior_numbers = [], [], {}
    have = None
    val_mids = set(bl._obj(val["match_id"]))
    if cand.prior is not None:
        if kind != "match":
            prior_issues.append("a prior can be declared for match models only")
        else:
            have, prior_issues, prior_notes, prior_numbers = _check_prior(
                cand.prior, val_mids | set(train_ids), start_of)
            if have is not None:
                matches["prior_blue"] = (pd.Series(bl._obj(matches["match_id"]))
                                         .map(have).to_numpy(np.float64))
    prior_base = prior_one = prior_coef = prior_val_x = None
    if have is not None:
        prior_base, prior_one, prior_coef, prior_val_x = _prior_baseline(prep, have)

    # --- the gate's training inputs; then let go of what is no longer needed
    try:
        learn, learn_err = _learning(prep, matches, kind, keys, train_ids), None
    except CandidateError as e:
        learn, learn_err = None, str(e)
    if owned:
        # The training rows of rounds and events stay: learn holds views of
        # them. The training state table goes (learn has its keys).
        prep.states["train"] = prep.states["train"].iloc[:0]
    pool = _Pool(prep, matches)
    _release()
    _mem("training inputs built")

    # --- the predictions file (the contract) -----------------------------
    try:
        if isinstance(cand.predictions, str) and cand.predictions == GATE_REFIT:
            if not smoke:
                raise CandidateError(f"predictions={GATE_REFIT!r} is for known-answer "
                                     f"smoke runs only")
            if learn is None or cand.fit is None:
                raise CandidateError(f"cannot build {GATE_REFIT!r} predictions: "
                                     f"{learn_err or 'no fit'}")
            preds, ignored = _gate_refit_predictions(cand, learn, pool, prep, keys), []
        else:
            preds, ignored = read_predictions(cand.predictions, kind)
    except (CandidateError, OSError, ValueError) as e:
        reqs["predictions"] = _req("predictions", "contract", False, f"unreadable: {e}")
        return stop("predictions unreadable")
    problems = []
    pc = _id_codes(preds["match_id"], prep.cats)
    key = _pack([pc] + [preds[k].to_numpy(np.int64) for k in keys[1:]])
    if key is None:
        kf = pd.DataFrame({"_c": pc, **{k: preds[k].to_numpy(np.int64) for k in keys[1:]}})
        first = ~kf.duplicated().to_numpy()
        del kf
    else:
        first = _first_of_each(key)
    del key
    dup = int((~first).sum())
    if dup:
        problems.append(f"{dup:,} duplicate states")
    bad_p = int((~np.isfinite(preds["p"]) | (preds["p"] < 0) | (preds["p"] > 1)).sum())
    if bad_p:
        problems.append(f"{bad_p:,} p values not in [0, 1]")
    foreign = int(((pc < 0) | (pc >= len(prep.cats))).sum())
    if foreign:
        problems.append(f"{foreign:,} rows for matches that are not development "
                        f"matches; predictions are accepted for development "
                        f"matches only")
    preds = preds[first] if dup else preds
    del pc, first
    p_val = _align(val, preds, keys)
    p_test = _align(test, preds, keys) if len(test) else np.zeros(0)
    del preds
    miss = int(np.isnan(p_val).sum())
    if miss:
        problems.append(f"{miss:,} of {len(val):,} validation states have no "
                        f"prediction")
    if not len(val):
        problems.append("no validation states")
    reqs["predictions"] = _req("predictions", "contract", not problems,
                               "; ".join(problems) or
                               f"{len(val):,} validation states covered"
                               + (f"; ignored candidate columns {ignored}" if ignored else ""),
                               n_val_states=len(val), ignored_columns=ignored)
    if problems:
        return stop("predictions failed the contract")

    # Gate-owned labels and views. Built before any candidate code runs.
    y_val = val["y"].to_numpy(np.float64)
    t_val = val["started_at"].to_numpy(np.int64)
    b_val = prep.base["val"]                       # B1, or table + R1
    if kind == "match":
        blue = val["blue_view"].to_numpy(bool)
        c_val = np.where(blue, p_val, 1 - p_val)      # the perspective team's p
        primary_rows = np.abs(val["diff"].to_numpy()) <= CLOSE_MAX_DIFF
        opening = val["round_no"].to_numpy() == 0
    else:
        blue = None
        c_val = p_val
        primary_rows = np.ones(len(val), bool)
        opening = (val["round_no"].to_numpy() == 0) & (val["t_ms"].to_numpy() == 0)
    b_prim = prior_base["val"] if prior_base is not None else b_val

    # --- rule 6b: the prior, and the opening (0-0) state -------------------
    issues, notes = list(prior_issues), list(prior_notes)
    r0_p = p_val[opening]
    if have is not None:
        v0 = val[opening]
        want = pd.Series(bl._obj(v0["match_id"])).map(have).to_numpy(np.float64)
        err = float(np.nanmax(np.abs(r0_p - want))) if len(want) else 0.0
        if not np.isfinite(err) or err > TOLERANCE:
            issues.append(f"the prediction before round 0 differs from the declared "
                          f"prior by up to {err:.2e}")
        else:
            notes.append(f"prediction at 0-0 equals the declared prior (max error "
                         f"{err:.1e})")
    # Before round 0 the inputs hold only the map, the side attacking first,
    # the round-0 buy (economy after the buy phase), the declared prior, and
    # the match's id and start time. The id and the calendar must not matter.
    st0 = _key_dtypes(val[opening], keys)
    mids0 = list(pd.unique(bl._obj(st0["match_id"])))
    x0 = pool.plain(mids0, st0, last_round=0)
    x0 = _truncate(x0, 0, 0 if kind == "round" else None)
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
    e_none, m_none = (moved(_Disguise.identity()) if e_both > TOLERANCE else (0.0, ""))
    if e_none > TOLERANCE:
        issues.append(f"the opening (0-0) prediction is not reproduced even on the "
                      f"undisguised input cut before round 0: it moved "
                      f"{how(e_none, m_none)} (see no_future)")
    elif e_both > TOLERANCE:
        e_id, m_id = moved(_Disguise(d_both.ids, 0))
        e_time, m_time = moved(_Disguise(None, d_both.shift))
        if e_id > TOLERANCE:
            issues.append(
                f"a prior is declared, but the opening (0-0) prediction moved "
                f"{how(e_id, m_id)} when the match was renamed: the model must "
                f"read the prior from matches.prior_blue, which the gate "
                f"carries through every disguise, not join its own copy (or "
                f"anything else) by match id" if have is not None else
                f"the opening (0-0) prediction is keyed by match id: renaming "
                f"the match moved it {how(e_id, m_id)}. A per-match opening "
                f"is a pre-match prior; declare it (a time-forward prior "
                f"table with its manifest, handed to the model as "
                f"matches.prior_blue)")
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
    x0 = None                                # noqa: F841 -- let it go
    reqs["declared"] = _req("declared", "6", not issues, "; ".join(issues + notes),
                            **prior_numbers)
    _mem("predictions read, opening checked")

    # --- rule 3: consistency on every validation match --------------------
    d_c = _Disguise.make(all_ids, rng)
    try:
        worst_c, err_c = _max_abs(_rerun_all(cand.predict, pool, val, keys, d_c),
                                  p_val), None
    except CandidateError as e:
        worst_c, err_c = float("inf"), str(e)

    _mem("consistency")

    # --- rules 3 and 4: cut and swapped inputs, on a sample ---------------
    # Every call gets fresh match ids (the same time shift): a predict that
    # caches anything by match id cannot carry the uncut match into a cut.
    val_ids = list(pd.unique(bl._obj(val["match_id"])))
    sample = _sample(val_ids, CHECK_MATCHES[kind], rng)
    st_by = _rows_by_match(val)
    shift = _Disguise.make([], rng).shift

    def fresh(mid):
        return _Disguise.make([mid], rng, shift=shift)
    worst_f, worst_a, worst_pf = 0.0, 0.0, 0.0
    where_f = None
    err_f = err_a = None
    n_cuts = 0
    for mid in sample:
        rows = st_by[mid]
        st = _key_dtypes(val.iloc[rows], keys)
        try:
            full = pool.plain([mid], st)
            p_full = _run(cand.predict, fresh(mid).inputs(full), keys)
            # These runs use null-capable dtypes; tie them to the file too.
            worst_pf = max(worst_pf, _max_abs(p_full, p_val[rows]))
            ref = dict(zip(st.itertuples(index=False, name=None), p_full))
            if kind == "match":
                cuts = [(int(r), None) for r in sorted(st["round_no"].unique())]
            else:
                cuts = [(int(r), int(t)) for r, t in
                        sorted(set(zip(st["round_no"], st["t_ms"])))]
            for r, t in cuts:
                x = _truncate(full, r, t)
                w = np.array([ref[k] for k in x.states[keys].itertuples(index=False,
                                                                         name=None)])
                p = _run(cand.predict, fresh(mid).inputs(x), keys)
                e = _max_abs(p, w)
                n_cuts += 1
                if e > worst_f:
                    worst_f, where_f = e, (mid, r, t)
        except CandidateError as e:
            err_f = err_f or f"{mid}: {e}"
        if kind == "match":
            try:
                full = pool.plain([mid], st)
                p_full = _run(cand.predict, fresh(mid).inputs(full), keys)
                p_sw = _run(cand.predict, fresh(mid).inputs(swap_teams(full)), keys)
                worst_a = max(worst_a, _max_abs(p_sw, 1 - p_full))
            except CandidateError as e:
                err_a = err_a or f"{mid}: {e}"
    n_val = len(val_ids)
    c_ok = err_c is None and worst_c <= TOLERANCE and worst_pf <= TOLERANCE
    reqs["consistency"] = _req(
        "consistency", "3", c_ok,
        (f"could not re-run predict on validation: {err_c}" if err_c else
         f"predict re-run on all {n_val:,} validation matches, with fresh match ids "
         f"and start times shifted {-d_c.shift // (7 * DAY)} weeks, reproduces the "
         f"file to {worst_c:.1e}; with null-capable dtypes ({len(sample)} matches) to "
         f"{worst_pf:.1e} (tolerance {TOLERANCE:g})"
         + ("" if c_ok else "; a model that looks anything up by match id or by "
            "calendar time fails here")),
        max_error=max(worst_c, worst_pf), matches=n_val)
    cut_what = ("start of every round" if kind == "match" else
                "every state of every round")
    reqs["no_future"] = _req(
        "no_future", "3", err_f is None and worst_f <= TOLERANCE,
        (f"the candidate cannot be re-run on truncated input: {err_f}" if err_f else
         f"{n_cuts} truncations ({cut_what}, {len(sample)} matches, fresh ids per "
         f"call): predictions at or before each cut moved by up to {worst_f:.2e}"
         + (f", worst at match {where_f[0]} round {where_f[1]}"
            + (f" t={where_f[2]} ms" if where_f[2] is not None else "")
            if worst_f > TOLERANCE else "") + f" (tolerance {TOLERANCE:g})"),
        max_error=worst_f, truncations=n_cuts)
    if kind == "match":
        reqs["antisymmetry"] = _req(
            "antisymmetry", "4", err_a is None and worst_a <= TOLERANCE,
            (f"could not run on team-swapped input: {err_a}" if err_a else
             f"max |p(swapped) - (1 - p)| {worst_a:.2e} over {len(sample)} matches "
             f"(tolerance {TOLERANCE:g})"), max_error=worst_a)
    else:
        reqs["antisymmetry"] = Requirement("antisymmetry", "4", "PASS",
                                           "not required of round models")

    _mem("no_future, antisymmetry")

    # --- rules 3 and 5: the learner, refitted by the gate -----------------
    b_prim_c = b_prim                         # baselines are in the gate's perspective
    reqs["refit"], p_true = _refit(cand, learn, learn_err, pool, val, keys, p_val,
                                   all_ids, rng)
    _mem("refit")
    half_fail, half_st = _half_refit(cand, learn, learn_err, pool, val, st_by, keys, p_val,
                                     reqs["refit"].numbers.get("max_error"), all_ids,
                                     check_seed)
    _mem("half refit")
    shuffled_p = []
    reqs["shuffled"] = _shuffled(cand, learn, pool, val, keys, y_val, blue, b_prim_c,
                                 primary_rows, all_ids, check_seed, p_true,
                                 keep=(half_st["rows"], shuffled_p) if half_st else None)
    reqs["half_refit"] = half_fail or _half_refit_verdict(half_st, shuffled_p)
    del learn, p_true, half_st, shuffled_p
    _mem("shuffled (reported)")

    # --- rule 7: opening AUC (fails) and pooled AUC (flags) ---------------
    a0 = _auc(y_val[opening], c_val[opening]) if opening.any() else float("nan")
    if kind == "match":
        reqs["opening"] = _req("opening", "7",
                               not (np.isfinite(a0) and a0 > OPENING_AUC_MAX),
                               f"AUC at 0-0 {a0:.4f} (ceiling {OPENING_AUC_MAX}); above it "
                               f"the prediction is a pre-match one and the pre-match leak "
                               f"ceiling applies", auc_opening=a0)
    else:
        reqs["opening"] = Requirement(
            "opening", "7", "INFO",
            f"reported only: AUC at the start of round 0 {a0:.4f} (the label there is "
            f"the pistol round's winner, not a pre-match quantity, so the match "
            f"model's ceiling {OPENING_AUC_MAX} does not apply)", {"auc_opening": a0})
    reqs["sanity"] = sanity(kind, y_val, c_val)

    # --- rule 2: calibration ------------------------------------------------
    base_label = ("B1 + the declared prior (fitted weight)" if prior_base is not None
                  else "B1" if kind == "match" else "table + R1")
    reqs["calibration"] = calibration(y_val, c_val, b_prim, bl._obj(val["match_id"]),
                                      seed=check_seed)
    reqs["calibration"].detail += f"; baseline: {base_label}"

    # --- rule 1: the primary test ---------------------------------------------
    d = log_loss_rows(b_prim, y_val) - log_loss_rows(c_val, y_val)
    # Floating-point noise is not a gain: a candidate that equals the
    # baseline up to rounding (1e-16) must show a gain of exactly zero, not
    # a "significant" 1e-17 over an SE of 1e-18.
    d = np.where(np.abs(d) < NUMERIC_NOISE, 0.0, d)
    ok, info = primary_decision(d[primary_rows], t_val[primary_rows], boot=boot)
    where = (f"close states (|score difference| <= {CLOSE_MAX_DIFF})"
             if kind == "match" else "all sampled states")
    base_name = ("B1 + the declared prior (a logistic on train)" if prior_base is not None
                 else "the baseline")
    detail = (f"log-loss gain over {base_name} on {where}: {info['gain']:+.5f} over "
              f"{info['n']:,} states; SE {info['se']:.5f} = larger of day "
              f"{info['se_day']:.5f} over {info['n_days']} days and 7-day block "
              f"{info['se_block']:.5f}; needs > {MIN_SE_MULTIPLE:g} SE"
              f" and >= {MIN_DAYS} days")
    numbers = dict(info)
    if prior_base is not None:
        # Also against B1 + the prior at weight 1 and at the validation-fitted
        # weight; the rule must hold against all three baselines.
        ok_fit = ok
        d_one = log_loss_rows(prior_one["val"], y_val) - log_loss_rows(c_val, y_val)
        d_one = np.where(np.abs(d_one) < NUMERIC_NOISE, 0.0, d_one)
        ok_one, info_one = primary_decision(d_one[primary_rows], t_val[primary_rows],
                                            boot=boot)
        ok = ok and ok_one
        # And against B1 + the prior at the weight fitted on these validation
        # states themselves: deliberately in the baseline's favour.
        p_or, w_or, w_or_all = _oracle_baseline(prep, prior_val_x, y_val, primary_rows)
        d_or = log_loss_rows(p_or, y_val) - log_loss_rows(c_val, y_val)
        d_or = np.where(np.abs(d_or) < NUMERIC_NOISE, 0.0, d_or)
        ok_oracle, info_or = primary_decision(d_or[primary_rows], t_val[primary_rows],
                                              boot=boot)
        del p_or, d_or
        ok = ok and ok_oracle
        detail = detail.replace(
            "B1 + the declared prior (a logistic on train)",
            f"B1 + the declared prior, fitted weight (a logistic on train: B1 logit x "
            f"{prior_coef['b1_logit_coef']:.3f}, prior logit x "
            f"{prior_coef['prior_logit_coef']:.3f})", 1)
        fails = [n for n, o in (("the fitted weight", ok_fit), ("weight 1", ok_one),
                                 ("the validation-fitted weight", ok_oracle)) if not o]
        detail += (f"; over B1 + the prior at weight 1: {info_one['gain']:+.5f}, SE "
                   f"{info_one['se']:.5f} (larger of day {info_one['se_day']:.5f} and "
                   f"7-day block {info_one['se_block']:.5f}); over B1 + the prior at the "
                   f"weight fitted on these validation states (prior logit x {w_or:.3f}; "
                   f"fitted on all validation states it would be {w_or_all:.3f}): "
                   f"{info_or['gain']:+.5f}, SE {info_or['se']:.5f} (larger of day "
                   f"{info_or['se_day']:.5f} and 7-day block {info_or['se_block']:.5f}); "
                   f"the rule must hold against all three baselines"
                   + (f" and fails against {', '.join(fails)}" if fails else ""))
        d1 = log_loss_rows(b_val, y_val) - log_loss_rows(c_val, y_val)
        g1 = float(d1[primary_rows].mean())
        detail += f". Reported, not deciding: gain over plain B1 {g1:+.5f}"
        numbers.update(gain_over_b1=g1, prior_baseline=prior_coef,
                       gain_vs_fitted_weight=info["gain"], se_vs_fitted_weight=info["se"],
                       gain_vs_weight_one=info_one["gain"], se_vs_weight_one=info_one["se"],
                       weight_one=info_one,
                       gain_vs_validation_weight=info_or["gain"],
                       se_vs_validation_weight=info_or["se"], validation_weight=info_or,
                       validation_prior_weight=w_or,
                       validation_prior_weight_all_states=w_or_all)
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
    reqs["primary"] = _req("primary", "1", ok, detail, **numbers)

    baseline = {"name": ("B1 + declared prior" if prior_base is not None else
                         "B1" if kind == "match" else "table + R1 at round start"),
                "val_log_loss": float(log_loss_rows(b_prim, y_val).mean()),
                "val_log_loss_primary": float(log_loss_rows(b_prim[primary_rows],
                                                            y_val[primary_rows]).mean()),
                "val_auc": _auc(y_val, b_prim), "val_ece": ece_equal_count(y_val, b_prim),
                "candidate_val_log_loss_primary": float(log_loss_rows(
                    c_val[primary_rows], y_val[primary_rows]).mean())}
    if prior_base is not None:
        baseline["b1_val_log_loss_primary"] = float(log_loss_rows(
            b_val[primary_rows], y_val[primary_rows]).mean())
    report = _report(prep, kind, c_val, p_test, report_draws,
                     base=prior_base, base_label=base_label)
    _mem("report")
    return Result(kind, cand.name, _ordered(reqs), baseline, report, check_seed,
                  ignored)


def _removed_note(kind: str, removed: dict) -> Requirement:
    """Reported, not deciding: the phantom rounds the gate removed."""
    st, rr = removed.get("states", {}), removed.get("rounds", {})
    what = ("phantom rounds removed (never played: a surrender's padding), with their "
            "events, from everything the candidate gets")
    if kind == "match":
        detail = (what + "; the moments of surrender removed from the states "
                  "(prediction rows for them are ignored): "
                  + ", ".join(f"{sp} {st.get(sp, 0):,} states / {rr.get(sp, 0):,} rounds"
                              for sp in ("train", "val", "test")))
    else:
        detail = (what + " (round states are played rounds only, so no state is "
                  "removed): " + ", ".join(f"{sp} {rr.get(sp, 0):,} rounds"
                                           for sp in ("train", "val", "test")))
    return Requirement("surrender", "contract", "INFO", detail,
                       numbers={"states": st, "rounds": rr})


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


def _report(prep, kind, c_val, p_test, draws, base=None, base_label="the baseline"
            ) -> list[str]:
    """Rule 8 tables. `base`: split -> baseline p replacing prep.base (the
    declared prior's fitted-weight baseline), named in the header."""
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
        b = (base or prep.base)["val" if sp == "validation" else "test"]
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
                   f"{len(np.unique(t // DAY))} days); reported, not deciding; "
                   f"base = {base_label}. Overtime is the OT row of rounds_played.")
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
    makes one. One token, one judgement: load_development needs a fresh
    one, judge consumes it and writes the verdict line, and after that the
    token opens nothing."""
    run_id: str
    kind: str | None
    attempt: int


_ISSUED: dict[str, RunToken] = {}
_STATE: dict[str, str] = {}          # run_id -> issued | judging | finished


def run_state(token) -> str | None:
    return _STATE.get(token.run_id) if isinstance(token, RunToken) else None


def _require_token(token, allow=("issued",)) -> None:
    if not isinstance(token, RunToken) or _ISSUED.get(token.run_id) is not token:
        raise GateRefused(
            "development data is loaded and judged only through tools/inmatch_gate.py, "
            "which writes the run's ledger line first (gate.start_run). Synthetic "
            "DevData (tests) needs no token.")
    if _STATE.get(token.run_id) not in allow:
        raise GateRefused(f"this run's token is {_STATE.get(token.run_id)}: one token "
                          f"opens one judgement; start a new run (a new ledger line)")


def _check_access(data, allow) -> RunToken | None:
    """The token of development data, checked; None for synthetic data. Data
    marked synthetic that looks real (the size of the extraction, or Riot
    match ids) is refused: a DevData assembled by hand from split.load must
    not be judged unledgered. What this cannot catch is documented."""
    if getattr(data, "origin", "synthetic") == "synthetic":
        if _looks_real(data.index):
            raise GateRefused(
                f"this DevData is marked synthetic but looks like development data "
                f"({len(data.index):,} matches, or real match ids): load it with "
                f"load_development, through tools/inmatch_gate.py, so the run is "
                f"ledgered")
        return None
    tok = getattr(data, "token", None)
    _require_token(tok, allow)
    return tok


def _claim(data) -> RunToken | None:
    """judge's entry: consume the run's token (None for synthetic data)."""
    tok = _check_access(data, allow=("issued",))
    if tok is not None:
        _STATE[tok.run_id] = "judging"
    return tok


def load_development(token: RunToken, kind: str, columns: dict | None = None) -> DevData:
    """Development rows through split.load, the only sanctioned reader.
    Requires the fresh token of a run already in the ledger. Columns: the
    gate's own plus whatever the candidate declared it needs (everything, if
    it declared nothing)."""
    _require_token(token)
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    want = columns or {}
    rc = want.get("rounds")
    ec = want.get("events")
    rcols = None if rc is None else sorted(set(rc) | set(GATE_ROUND_COLS))
    from valwr.inmatch import features
    _mem("start")
    index = dsplit.load("match_index", eligible_only=False,
                        columns=["winner", "map", "eligible"])
    index.drop(columns="split", inplace=True)
    _mem("load: match index")
    # The biggest table first, while nothing else is held.
    need_events = kind == "round" or ec is None or len(ec) > 0
    dtypes = {}
    if need_events:
        ecols = None if ec is None else sorted(set(ec) | set(GATE_EVENT_COLS))
        events, dtypes["events"] = _load_by_split("events", ecols)
    else:
        events = pd.DataFrame({"match_id": [], "round_no": [], "started_at": []})
    rounds, dtypes["rounds"] = _load_by_split("rounds", rcols)
    frames = {}
    for sp in dsplit.DEV_SPLITS:
        frames[sp] = features.load(BASELINE_FEATURES, [sp], labels=BASELINE_LABELS)
        _mem(f"load: baseline frame {sp}")
    LOAD_STAGES[:] = list(_STAGES)
    return DevData(index, rounds, events, frames, origin="development", token=token,
                   dtypes=dtypes)


def _load_by_split(dataset: str, columns) -> tuple[pd.DataFrame, dict]:
    """One development table read a split at a time (split.load reads only
    that split's days), each part shrunk (see _shrink) before the next is
    read, then stacked a column at a time (_stack): the whole table is never
    held twice, nor read at once. Rows come train, val, test, each split in
    the order split.load gives. Returns the table and the dtypes split.load
    gave it."""
    parts, loaded = [], {}
    for sp in dsplit.DEV_SPLITS:
        df = dsplit.load(dataset, [sp], columns=columns)
        df.drop(columns="split", inplace=True)
        for c in df.columns:
            loaded.setdefault(c, df[c].dtype)
        df, _ = _shrink(df, inplace=True)
        parts.append({c: df[c] for c in df.columns})
        del df
        _mem(f"load: {dataset} {sp}")
    out = _stack(parts)
    _mem(f"load: {dataset} stacked")
    return out, loaded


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
        if isinstance(x, str) and x in (GATE_REFIT, ALL_TRAIN):
            return x
        if isinstance(x, (str, Path)) and not Path(x).is_absolute():
            x = path.parent / x
        return confine(x, what)
    cand.predictions = resolve(cand.predictions, "prediction file")
    cand.train_match_ids = resolve(cand.train_match_ids, "training-id file")
    if cand.prior and isinstance(cand.prior, dict):
        cand.prior = {**cand.prior, "table": resolve(cand.prior.get("table"), "prior table")}
    cand.artifacts = [resolve(a, "artifact") for a in (cand.artifacts or [])]
    cand.modules = loaded_modules()
    return cand, source


def _modules_now(cand) -> dict:
    """The candidate's modules at its verdict: those loaded with it, plus any
    it imported later, inside fit or predict. (The candidate digest is taken
    at load, so it covers only the former.)"""
    return {**cand.modules, **loaded_modules()} if cand.modules else {}


def loaded_modules() -> dict[str, str]:
    """sha256 of every loaded module in this package or a candidate
    folder: the code a judgement ran, beyond the candidate file itself."""
    dirs = (Path(__file__).resolve().parent, *CANDIDATE_DIRS)
    out = {}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        fp = Path(f).resolve()
        if fp.suffix == ".py" and any(_under(fp, d) for d in dirs):
            try:
                key = fp.relative_to(ROOT).as_posix()
            except ValueError:
                key = str(fp)
            out[key] = _sha_file(fp)
    return dict(sorted(out.items()))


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
    table = (cand.prior or {}).get("table")
    _feed(h, table)
    if isinstance(table, (str, Path)):
        _feed(h, prior_manifest_path(table))
    for a in cand.artifacts or []:
        _feed(h, a)
    _feed(h, {"train_end": cand.train_end, "validation_fitted": cand.validation_fitted,
              "prior_scheme": (cand.prior or {}).get("scheme"),
              "artifacts": [str(a) for a in cand.artifacts or []],
              "modules": cand.modules})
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
    _STATE[run_id] = "issued"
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
    the attempt number and the runs of this kind that never finished. A run
    gets one verdict line: a second is refused."""
    if _STATE.get(token.run_id) == "finished":
        raise GateRefused("this run's verdict line is already in the ledger")
    _append({**entry, "event": "verdict", "run_id": token.run_id,
              "attempt": token.attempt, "started_kind": token.kind})
    _STATE[token.run_id] = "finished"
    return {"attempt": token.attempt, "kind": token.kind,
            "unfinished": unfinished_runs(token.kind, exclude=token.run_id)}


def run_info(token: RunToken) -> dict:
    """What finish_run returned, for a run whose verdict judge wrote."""
    return {"attempt": token.attempt, "kind": token.kind,
            "unfinished": unfinished_runs(token.kind, exclude=token.run_id)}


def ledger_entry(kind, candidate, digest, verdict, *, result: Result | None = None,
                 error: str | None = None, model_kind: str | None = None,
                 resources: dict | None = None, modules: dict | None = None) -> dict:
    commit, dirty = _git()
    entry = {
        "timestamp": _now(), "commit": commit, "dirty": dirty, "kind": kind,
        "candidate": candidate, "candidate_sha256": digest, "verdict": verdict,
        "false_pass_simulated": false_pass_text(),
    }
    if model_kind is not None:
        entry["model_kind"] = model_kind
    if resources is not None:
        entry["resources"] = resources
    if modules:
        entry["candidate_modules"] = modules
    if result is not None:
        entry["check_seed"] = result.check_seed
        entry["baseline"] = result.baseline
        entry["ignored_candidate_columns"] = result.ignored
        entry["requirements"] = {r.name: {"rule": r.rule, "status": r.status,
                                          "detail": r.detail, "numbers": r.numbers}
                                 for r in result.requirements}
        decl = {r.name: r for r in result.requirements}.get("declared")
        for k in ("prior_table_sha256", "prior_manifest_sha256"):
            if decl is not None and decl.numbers.get(k):
                entry[k] = decl.numbers[k]
    if error is not None:
        entry["error"] = error
    return entry


_STAGES: list = []                 # (stage, seconds, rss GB, peak GB) of this judgement
LOAD_STAGES: list = []             # the same, for the last load_development


def _mem(stage: str) -> None:
    """Record memory at a stage of a judgement (and print it to stderr when
    VALWR_GATE_MEMLOG is set), so a run over budget can be attributed."""
    try:
        import psutil
        mi = psutil.Process().memory_info()
        rss = round(mi.rss / 2**30, 2)
        peak = round(getattr(mi, "peak_wset", mi.rss) / 2**30, 2)
        priv = round(getattr(mi, "private", 0) / 2**30, 2)
        ppeak = round(getattr(mi, "peak_pagefile", 0) / 2**30, 2)
    except ImportError:
        rss = peak = priv = ppeak = None
    t = round(time.time() - (_STAGES[0][1] if _STAGES and stage != "start" else time.time()), 1)
    if stage == "start":
        _STAGES.clear()
        _STAGES.append((stage, time.time(), rss, peak))
        if os.environ.get("VALWR_GATE_MEMLOG"):
            print(f"[gate] start: rss {rss} GB peak {peak} GB", file=sys.stderr,
                  flush=True)
        return
    _STAGES.append((stage, t, rss, peak))
    if os.environ.get("VALWR_GATE_MEMLOG"):
        print(f"[gate] {stage}: {t}s rss {rss} GB peak {peak} GB (private {priv} GB, "
              f"peak {ppeak} GB)", file=sys.stderr, flush=True)
    if os.environ.get("VALWR_GATE_MEMLOG") == "2":
        _held()


def _held() -> None:
    """Diagnostics (VALWR_GATE_MEMLOG=2): every live DataFrame over 20 MB."""
    import gc
    seen = []
    for o in gc.get_objects():
        if isinstance(o, pd.DataFrame):
            try:
                b = int(o.memory_usage(deep=False, index=False).sum())
            except Exception:                 # noqa: BLE001 -- diagnostics only
                continue
            if b > 20 * 2**20:
                seen.append((b, o.shape, list(o.columns)[:6]))
    for b, shape, cols in sorted(seen, reverse=True)[:15]:
        print(f"[gate]    held frame {b / 2**20:.0f} MB {shape} {cols}", file=sys.stderr,
              flush=True)


def _resources(t0: float) -> dict:
    """Run time, and the process's peak working set where the OS reports it."""
    out = {"seconds": round(time.time() - t0, 1)}
    if LOAD_STAGES:
        out["load_stages"] = [{"stage": a, "seconds": b, "rss_gb": c, "peak_gb": d}
                              for a, b, c, d in LOAD_STAGES[1:]]
    if len(_STAGES) > 1:
        out["loaded"] = {"rss_gb": _STAGES[0][2], "peak_gb": _STAGES[0][3]}
        out["stages"] = [{"stage": a, "seconds": b, "rss_gb": c, "peak_gb": d}
                         for a, b, c, d in _STAGES[1:]]
    try:
        import psutil
        mi = psutil.Process().memory_info()
        peak = getattr(mi, "peak_wset", None)
        out["peak_working_set_gb" if peak else "rss_gb"] = round((peak or mi.rss) / 2**30, 2)
    except ImportError:
        pass
    return out


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def attempt_lines(kind, info: dict) -> list[str]:
    what = "smoke runs (never attempts of a model kind)" if kind == SMOKE \
        else f"{kind} models"
    lines = [f"(attempt {info['attempt']} for {what}, recorded in {ledger_display()})"]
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
    head, *rest = attempt_lines(info.get("kind") or result.kind, info)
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
    the rule 5 share on real data: label-symmetric ones and ones that are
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
    _check_access(data, allow=("issued",))
    t0 = time.time()
    prep = _prepare(kind, data)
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
    first = _edge(r[(r["split"] == "val") & (r["round_no"] == 0)], prep.dtypes.get("rounds", {}))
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
        pool = _Pool(prep, prep.matches)
        all_ids = bl._obj(prep.index["match_id"])
        ident = _Disguise.identity()
        study = {}
        for name, fit in reference_learners(kind).items():
            try:
                p_true = _rerun_all(_call_fit(fit, learn.inputs(), learn.lab_tr), pool, st,
                                    KEYS[kind], ident)
                draws = shuffle_draws(fit, learn, pool, st, KEYS[kind], y, blue, b,
                                      band, all_ids, seed, pairs=null_pairs)
            except CandidateError as e:
                study[name] = {"error": str(e)}
                continue
            c = np.where(blue, p_true, 1 - p_true) if blue is not None else p_true
            g_true = float((log_loss_rows(b[band], y[band])
                            - log_loss_rows(c[band], y[band])).mean())
            study[name] = {"true_gain_vs_baseline": round(g_true, 6),
                           "gain_vs_baseline": [round(x["gain_vs_baseline"], 6)
                                                for x in draws],
                           "gain_vs_constant": [round(x["gain_vs_constant"], 6)
                                                for x in draws],
                           "auc": [round(x["auc"], 4) for x in draws]}
        out["null_study"] = study
    out["seconds"] = round(time.time() - t0, 1)
    return out
