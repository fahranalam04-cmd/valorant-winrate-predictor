"""Known answer (smoke only): a fit that ignores what it is handed.

Not a model. fit trains the match baseline B1 the first time it is called
and from then on returns that same model whatever inputs and labels it is
given: a model fitted somewhere else (on validation, say) and baked into
fit. The gate's refit on the declared training matches reproduces the file,
because the model never changes, so the refit alone cannot tell. The
half_refit rule fits on a random half of the training matches, keeps rule
5's shuffled-label refits, and requires the predictions to move under at
least one of them; here they move under none, and the candidate must FAIL
there (and on the primary test, being B1). Run with --known-answer;
ledgered as kind "smoke", never an attempt.
"""
from __future__ import annotations

from valwr.inmatch import gate
from valwr.inmatch.candidates import known_answer_baseline_match as base

_FROZEN: list = []          # the one model, made at the first call


def fit(x: gate.Inputs, labels):
    if not _FROZEN:
        _FROZEN.append(base.fit(x, labels))
    return _FROZEN[0]


CANDIDATE = gate.Candidate(
    kind="match",
    name="known_answer_frozen_fit_match",
    predictions=gate.GATE_REFIT,
    fit=fit,
    train_match_ids=gate.ALL_TRAIN,
    train_end=gate.dsplit.boundaries().train_end,
    columns={"rounds": base.ROUND_COLS[2:], "events": []},
    notes={"expect": "FAIL: half_refit (the predictions do not move), and primary "
                     "(gain 0, it is B1)"},
)
