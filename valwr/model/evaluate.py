"""Metrics.

Log loss is primary. Accuracy is the least informative number here and the one
people ask about, so it is reported last.

Calibration matters more than ranking for this product: it displays "58%", and
that has to mean 58%. A model can have decent AUC and useless calibration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             f1_score, log_loss, precision_score, recall_score,
                             roc_auc_score)

EPS = 1e-12


@dataclass(frozen=True)
class Scores:
    name: str
    n: int
    log_loss: float
    brier: float
    auc: float
    accuracy: float
    ece: float
    # Precision and recall need a positive class and a threshold. Here it is
    # "Blue wins" -- the target -- at 0.5, the same call `accuracy` makes. Both
    # depend on which side is labelled positive in a way AUC and log loss do
    # not: a model that always says Blue has recall 1.0 and precision equal to
    # Blue's win rate. `pr_auc` (average precision) is threshold-free, and its
    # chance level is that win rate, not 0.5.
    precision: float = float("nan")
    recall: float = float("nan")
    f1: float = float("nan")
    pr_auc: float = float("nan")

    def row(self) -> str:
        return (f"  {self.name:<22} {self.log_loss:>8.4f} {self.brier:>8.4f} "
                f"{self.auc:>7.3f} {self.accuracy*100:>7.1f}% {self.ece:>7.3f}")


def expected_calibration_error(y, p, bins: int = 10) -> float:
    """Mean gap between predicted probability and observed frequency.

    Binned by prediction. A model claiming 58% on a bucket that actually wins
    52% of the time is miscalibrated by 6 points there, however good its
    ranking is.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        if not m.any():
            continue
        total += m.sum() / len(p) * abs(y[m].mean() - p[m].mean())
    return total


def score(name: str, y, p) -> Scores:
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    # AUC is undefined on a single-class slice; report 0.5 rather than crash.
    try:
        auc = roc_auc_score(y, p)
    except ValueError:
        auc = float("nan")
    called = (p >= 0.5).astype(int)
    # Average precision is undefined with no positives at all.
    pr_auc = float(average_precision_score(y, p)) if y.any() else float("nan")
    return Scores(
        name=name,
        n=len(y),
        log_loss=log_loss(y, p, labels=[0, 1]),
        brier=brier_score_loss(y, p),
        auc=auc,
        accuracy=float((called == y).mean()),
        ece=expected_calibration_error(y, p),
        precision=float(precision_score(y, called, zero_division=0.0)),
        recall=float(recall_score(y, called, zero_division=0.0)),
        f1=float(f1_score(y, called, zero_division=0.0)),
        pr_auc=pr_auc,
    )


def header() -> str:
    return (f"  {'model':<22} {'logloss':>8} {'brier':>8} {'auc':>7} "
            f"{'acc':>8} {'ece':>7}\n  " + "-" * 63)


def confidence_interval(accuracy: float, n: int) -> float:
    """95% half-width on an accuracy estimate.

    Reported alongside every result because at these sample sizes the interval
    is often wider than the effect being claimed.
    """
    return 1.96 * math.sqrt(max(accuracy * (1 - accuracy), 1e-9) / n)


def log_loss_standard_error(y, p) -> float:
    """Standard error of the mean per-sample log loss.

    Model differences here are in the third decimal place. Without knowing the
    noise floor there is no way to say whether 0.6896 genuinely beats 0.6924
    or whether they are the same model wearing different hats.
    """
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    per_sample = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(per_sample.std(ddof=1) / np.sqrt(len(per_sample)))


def reliability_table(y, p, bins: int = 10) -> list[tuple[float, float, int]]:
    """(mean predicted, observed frequency, count) per bin, for the diagram.

    Equal-count bins, not equal-width. Predictions crowd around 0.5, so bins
    spaced evenly between the extremes spent most of the range on a handful of
    outliers: the diagram once plotted points built from 6 and 25 matches,
    which read as calibration failures and were only small samples.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    return [(float(p[chunk].mean()), float(y[chunk].mean()), int(len(chunk)))
            for chunk in np.array_split(order, min(bins, len(p)))
            if len(chunk)]


# --- clustered uncertainty ------------------------------------------------
#
# Matches are not independent draws. The crawler collects a player's matches
# in runs, so one day holds many matches sharing players, parties and the
# same patch; a model that is wrong about one of them tends to be wrong about
# its neighbours. Treating every match as independent gives a standard error
# that is too narrow, and a gap that "clears two standard errors" can be one
# good afternoon. Resampling whole calendar days keeps that dependence inside
# each draw.

DAY = 86400


def day_clusters(started_at) -> np.ndarray:
    """Integer cluster id per row: the UTC calendar day it started on."""
    days = np.asarray(started_at, dtype=np.int64) // DAY
    _, ids = np.unique(days, return_inverse=True)
    return ids


def day_block_mean_se(values, started_at, draws: int = 2000,
                      seed: int = 0) -> tuple[float, int]:
    """Bootstrap SE of the mean of `values`, resampling whole days.

    Returns (standard error, number of day clusters). Each draw resamples the
    days with replacement and takes the pooled mean of every row in them.
    """
    v = np.asarray(values, dtype=float)
    ids = day_clusters(started_at)
    k = int(ids.max()) + 1 if len(ids) else 0
    if k < 2:
        return float("nan"), k
    sums = np.bincount(ids, weights=v, minlength=k)
    counts = np.bincount(ids, minlength=k).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, k, size=(draws, k))
    means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    return float(means.std(ddof=1)), k


def day_block_metric_se(metric, y, p, started_at, draws: int = 500,
                        seed: int = 0) -> tuple[float, int]:
    """Bootstrap SE of any metric(y, p), resampling whole days.

    For metrics that are not a mean of per-row terms (AUC, ECE). Draws that
    leave the metric undefined (one class only) are skipped.
    """
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    ids = day_clusters(started_at)
    k = int(ids.max()) + 1 if len(ids) else 0
    if k < 2:
        return float("nan"), k
    rows = [np.flatnonzero(ids == d) for d in range(k)]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        idx = np.concatenate([rows[d] for d in rng.integers(0, k, size=k)])
        try:
            val = metric(y[idx], p[idx])
        except ValueError:
            continue
        if np.isfinite(val):
            out.append(val)
    return (float(np.std(out, ddof=1)) if len(out) > 1 else float("nan")), k


def per_match_log_loss(y, p) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def moving_block_mean_se(values, started_at, block_days: int = 7,
                         draws: int = 2000, seed: int = 0) -> tuple[float, int]:
    """Bootstrap SE of the mean of `values`, resampling runs of whole days.

    A moving-block bootstrap over the calendar: every run of `block_days`
    consecutive days (empty days included, so a run is a stretch of time, not
    of data) is a block; each draw strings together enough blocks to cover the
    span and takes the pooled mean. Where day effects persist -- a patch, a
    meta that lasts a week -- resampling single days treats correlated days as
    independent and the interval comes out too narrow; blocks keep runs of
    neighbouring days together. Returns (SE, calendar days spanned).
    """
    v = np.asarray(values, dtype=float)
    days = np.asarray(started_at, dtype=np.int64) // DAY
    if len(days) == 0:
        return float("nan"), 0
    pos = days - days.min()
    k = int(pos.max()) + 1
    if k < block_days + 1:
        return float("nan"), k
    sums = np.bincount(pos, weights=v, minlength=k)
    counts = np.bincount(pos, minlength=k).astype(float)
    n_blocks = -(-k // block_days)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, k - block_days + 1, size=(draws, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_days)).reshape(draws, -1)[:, :k]
    c = counts[idx].sum(axis=1)
    ok = c > 0
    means = sums[idx].sum(axis=1)[ok] / c[ok]
    return float(means.std(ddof=1)), k


def cluster_mean_se(values, started_at, draws: int = 2000,
                    seed: int = 0) -> dict:
    """The larger of the day-cluster and 7-day moving-block SEs, and both.

    Used wherever a gap is judged -- train's one-SE band, the acceptance gate,
    the holdout scorer -- so the three cannot disagree about how wide an
    interval is. Taking the larger is deliberate: neither bootstrap is right
    when the dependence structure is unknown, and the narrower one is the one
    that ships noise.
    """
    se_day, n_days = day_block_mean_se(values, started_at, draws=draws, seed=seed)
    se_block, span = moving_block_mean_se(values, started_at, draws=draws, seed=seed)
    both = [s for s in (se_day, se_block) if np.isfinite(s)]
    return {"se": max(both) if both else float("nan"), "se_day": se_day,
            "se_block": se_block, "n_days": n_days, "span_days": span}


def moving_block_metric_se(metric, y, p, started_at, block_days: int = 7,
                           draws: int = 500, seed: int = 0) -> tuple[float, int]:
    """moving_block_mean_se for metrics that are not a mean (AUC, ECE)."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    days = np.asarray(started_at, dtype=np.int64) // DAY
    if len(days) == 0:
        return float("nan"), 0
    pos = days - days.min()
    k = int(pos.max()) + 1
    if k < block_days + 1:
        return float("nan"), k
    rows = [np.flatnonzero(pos == d) for d in range(k)]
    n_blocks = -(-k // block_days)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        starts = rng.integers(0, k - block_days + 1, size=n_blocks)
        picked = (starts[:, None] + np.arange(block_days)).ravel()[:k]
        idx = np.concatenate([rows[d] for d in picked])
        if not len(idx):
            continue
        try:
            val = metric(y[idx], p[idx])
        except ValueError:
            continue
        if np.isfinite(val):
            out.append(val)
    return (float(np.std(out, ddof=1)) if len(out) > 1 else float("nan")), k


def cluster_metric_se(metric, y, p, started_at, draws: int = 500,
                      seed: int = 0) -> float:
    """The larger of the day and 7-day-block bootstrap SEs of metric(y, p)."""
    a, _ = day_block_metric_se(metric, y, p, started_at, draws=draws, seed=seed)
    b, _ = moving_block_metric_se(metric, y, p, started_at, draws=draws, seed=seed)
    both = [s for s in (a, b) if np.isfinite(s)]
    return max(both) if both else float("nan")

