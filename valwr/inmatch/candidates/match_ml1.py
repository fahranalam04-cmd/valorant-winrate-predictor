"""Model A, design ML-1: P(Blue wins the match) at every round start, from
live-visible inputs only (score, side, map, prior, order of round wins).

Prepared for the gate, NOT run through it by its builder. Built by
`tools/inmatch_models.py final --kind match --design ML-1`, which fits on every
train match (started_at < TRAIN_END) and writes the files named below. Design
and inner-validation results: addendum 3 of reports/inmatch_preregistration.md.

`columns` declares live_model.LIVE_COLUMNS and nothing else. The gate withholds
combat columns on that basis but always loads loadout and credits;
test_the_live_model_needs_only_live_columns is what shows they are not read.

Nothing is fitted on validation data. fit() learns only from the inputs it is
handed and opens no file; predict() reads the pickled model on first use.
"""
from __future__ import annotations

import pickle
from pathlib import Path

from valwr.inmatch import gate, live_model
from valwr.model.holdout import TRAIN_END

DESIGN = "ML-1"
STEM = f"match_{DESIGN}"
DIR = Path("D:/valwr/inmatch-candidates")
_model = None


def _predict(x):
    global _model
    if _model is None:
        with open(DIR / f"{STEM}.model.pkl", "rb") as fh:
            _model = pickle.load(fh)
    return _model.predict(x)


def _fit(x, labels):
    return live_model.fit(x, labels, DESIGN).predict


CANDIDATE = gate.Candidate(
    kind="match",
    name=STEM,
    predictions=DIR / f"{STEM}.predictions.parquet",
    predict=_predict,
    fit=_fit,
    train_match_ids=DIR / f"{STEM}.train_ids.txt",
    train_end=TRAIN_END,
    prior={"table": DIR / "prior.parquet", "scheme": "time-forward"},
    columns={"rounds": list(live_model.LIVE_COLUMNS), "events": []},
    artifacts=[DIR / f"{STEM}.model.pkl"],
    notes={"design": DESIGN,
           "prior_manifest": str(DIR / "prior.manifest.json"),
           "round_submodel": "none; trained on match outcomes only",
           "builder": "tools/inmatch_models.py final --kind match --design ML-1"},
)
