"""Model A, design MA-2: P(Blue wins the match) at the start of every round.

Prepared for the gate, NOT run through it by its builder: the coordinator runs
the pre-registered attempts. Built by `tools/inmatch_models.py final --kind
match --design MA-2`, which fits on every train match (started_at < TRAIN_END)
and writes the files named below. Design, inner-validation results and the
prior scheme: docs/INMATCH.md, "The models".

Nothing is fitted on validation data (no `validation_fitted`): B1, the
logistic, and the temperature are all fitted inside train; the temperature's
window is the last 10% of the training matches by start time. The model is
trained on match outcomes only; it has no round sub-model fitted on round
winners.

Surrender: unplayed rounds (a surrender's padding, the moment of surrender
included) are not prediction points. The gate removes them from everything
a candidate gets (gate.PHANTOM_FILTER), and the builder trained and predicted
without them (match_model.played_rounds). match_model._round_economy, which
carries the last usable economy forward over a round with unusable economy,
is kept only as defence in depth; no played round in the data triggers it.

fit() learns only from the inputs it is handed and opens no file. predict()
reads the pickled model on first use and keeps it in `_model`; fit() never
touches `_model`.
"""
from __future__ import annotations

import pickle
from pathlib import Path

from valwr.inmatch import gate, match_model
from valwr.model.holdout import TRAIN_END

DESIGN = "MA-2"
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
    return match_model.fit(x, labels, DESIGN).predict


CANDIDATE = gate.Candidate(
    kind="match",
    name=STEM,
    predictions=DIR / f"{STEM}.predictions.parquet",
    predict=_predict,
    fit=_fit,
    train_match_ids=DIR / f"{STEM}.train_ids.txt",
    train_end=TRAIN_END,
    prior={"table": DIR / "prior.parquet", "scheme": "time-forward"},
    columns={"rounds": list(match_model.ROUND_COLUMNS), "events": []},
    artifacts=[DIR / f"{STEM}.model.pkl"],
    notes={"design": DESIGN,
           "prior_manifest": str(DIR / "prior.manifest.json"),
           "round_submodel": "none; trained on match outcomes only",
           "builder": "tools/inmatch_models.py final --kind match --design MA-2"},
)
