"""Round-start features: a model never sees the round it is predicting."""

from __future__ import annotations

import pandas as pd
import pytest

from valwr.inmatch import baselines as bl
from valwr.inmatch import extract
from valwr.inmatch.features import (ROUND_START_FEATURES, LeakError, check_features,
                                    lag_post, round_start_frame)
from valwr.inmatch.synthetic import build_match


def _rounds(*ids):
    rows = []
    for i, mid in enumerate(ids or ("A",)):
        rows += extract.extract_match(build_match(mid, started_at=1790000000 + i))[1]
    return pd.DataFrame(rows)


def test_asking_for_a_same_round_post_column_raises():
    r = _rounds()
    for col in ("post_winner", "post_result", "post_planted", "post_n_kills",
                "post_blue_afk", "post_first_blood_team"):
        with pytest.raises(LeakError):
            round_start_frame(r, [*ROUND_START_FEATURES, col])


def test_an_unlisted_column_raises_too():
    with pytest.raises(LeakError):
        check_features(["map", "something_new"])


def test_round_start_features_alone_are_accepted():
    r = _rounds()
    x = round_start_frame(r, ROUND_START_FEATURES)
    assert not [c for c in x.columns if c.startswith("post_")]
    assert len(x) == len(r)


def test_a_lagged_post_column_is_the_previous_rounds_value_within_the_match():
    r = _rounds("A", "B")
    lagged = lag_post(r, ["post_winner"], k=1)
    x = round_start_frame(lagged, ["map", "lag1_post_winner"])
    for _mid, g in x.join(lagged[["post_winner"]]).groupby("match_id"):
        g = g.sort_values("round_no")
        assert pd.isna(g["lag1_post_winner"].iloc[0])          # nothing before round 0
        assert list(g["lag1_post_winner"].iloc[1:]) == list(g["post_winner"].iloc[:-1])


def test_a_lag_of_zero_is_the_same_round_and_raises():
    r = _rounds()
    with pytest.raises(LeakError):
        lag_post(r, ["post_winner"], k=0)
    with pytest.raises(LeakError):
        check_features(["lag0_post_winner"])


def test_the_baselines_read_only_round_start_inputs():
    for cols in (bl.SCORE_STATE_INPUTS, bl.ROUND_INPUTS):
        check_features(cols)


def test_a_score_state_whose_match_is_missing_from_the_index_raises():
    m = build_match("A")
    idx, rows, _, _ = extract.extract_match(m)
    other = extract.extract_match(build_match("B"))[0]
    with pytest.raises(ValueError, match="no Blue/Red winner"):
        bl.score_states(pd.DataFrame(rows), pd.DataFrame([other]))
    assert len(bl.score_states(pd.DataFrame(rows), pd.DataFrame([idx]))) == len(rows)
