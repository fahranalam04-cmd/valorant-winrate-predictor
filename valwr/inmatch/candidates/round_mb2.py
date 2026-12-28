"""Model B, design MB-2: P(attackers win the round) on the gate's 10 s grid.

OFFLINE ONLY. It reads alive counts, the spike plant and economy, which the
live client integration does not expose (docs/INMATCH.md, "What can be served
live"). It is for replay analysis, never a live feature.

Prepared for the gate, NOT run through it by its builder: the coordinator runs
the pre-registered attempts. Built by `tools/inmatch_models.py final --kind
round --design MB-2`, which fits on every train match (started_at <
TRAIN_END) and writes the files named below. Design and inner-validation
results: docs/INMATCH.md, "The models".

Nothing is fitted on validation data (no `validation_fitted`): the boosted
trees, their early stopping and the Platt scaling are all fitted inside train;
the Platt window is the last 10% of the training matches by start time. fit()
keeps a deterministic third of the states it is handed (round_model.sample_mask),
so a full grid and a pre-sampled one give the same model. Unplayed rounds
(a surrender's padding) are removed from its inputs, by the gate
(gate.PHANTOM_FILTER) and by the builder (round_model.drop_unplayed).

fit() learns only from the inputs it is handed and opens no file. predict()
reads the pickled model on first use and keeps it in `_model`; fit() never
touches `_model`.
"""
from __future__ import annotations

import pickle
from pathlib import Path

from valwr.inmatch import gate, match_model, round_model
from valwr.model.holdout import TRAIN_END

DESIGN = "MB-2"
STEM = f"round_{DESIGN}"
DIR = Path("D:/valwr/inmatch-candidates")
_model = None


def _predict(x):
    global _model
    if _model is None:
        with open(DIR / f"{STEM}.model.pkl", "rb") as fh:
            _model = pickle.load(fh)
    return _model.predict(x)


def _fit(x, labels):
    return round_model.fit(x, labels, DESIGN).predict


CANDIDATE = gate.Candidate(
    kind="round",
    name=STEM,
    predictions=DIR / f"{STEM}.predictions.parquet",
    predict=_predict,
    fit=_fit,
    train_match_ids=DIR / f"{STEM}.train_ids.txt",
    train_end=TRAIN_END,
    columns={"rounds": list(round_model.ROUND_COLUMNS),
             "events": list(round_model.EVENT_COLUMNS)},
    artifacts=[DIR / f"{STEM}.model.pkl"],
    notes={"design": DESIGN, "offline_only": round_model.OFFLINE_ONLY,
           "seed": f"LightGBM seed {match_model.GBM_PARAMS['seed']} fixed inside fit; "
                   f"single thread, deterministic=True, no bagging",
           "builder": "tools/inmatch_models.py final --kind round --design MB-2"},
)
