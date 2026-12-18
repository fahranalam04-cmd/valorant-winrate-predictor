"""Round-start features: a model never sees the round it is predicting.

The builder owns the frame: callers pass feature names to features.load /
features.from_matches and get a RoundFrame back; nothing accepts a frame a
caller assembled.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import zlib

import numpy as np
import pandas as pd
import pytest

from valwr.inmatch import baselines as bl
from valwr.inmatch import extract, features
from valwr.inmatch.features import (KEYS, ROUND_START_FEATURES, DuplicateRoundError,
                                    LeakError, RoundFrame, check_features)
from valwr.inmatch.synthetic import build_match


def _matches(*ids):
    return [build_match(mid, started_at=1790000000 + i)
            for i, mid in enumerate(ids or ("A",))]


def _extracted(tmp_path, matches):
    """A synthetic extraction in tmp; returns its development directory."""
    db = tmp_path / "raw.db"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE raw_response (id INTEGER PRIMARY KEY, endpoint TEXT, "
              "params TEXT, fetched_at INTEGER, status INTEGER, body TEXT)")
    body = zlib.compress(json.dumps({"data": matches}).encode())
    c.execute("INSERT INTO raw_response (endpoint, params, fetched_at, status, body) "
              "VALUES ('/x/matches/y', '{}', 0, 200, ?)", (body,))
    c.commit()
    c.close()
    dev = extract.development_dir(tmp_path / "out")
    extract.run(f"file:{db.as_posix()}?mode=ro", dev, log=lambda *_: None)
    return dev


def test_asking_for_a_same_round_post_column_raises():
    for col in ("post_winner", "post_result", "post_planted", "post_n_kills",
                "post_blue_afk", "post_first_blood_team"):
        with pytest.raises(LeakError):
            features.from_matches(_matches(), [*ROUND_START_FEATURES, col])


def test_an_unlisted_column_raises_too():
    with pytest.raises(LeakError):
        check_features(["map", "something_new"])


def test_round_start_features_alone_are_accepted():
    f = features.from_matches(_matches(), ROUND_START_FEATURES)
    assert list(f.X.columns) == list(ROUND_START_FEATURES)
    assert list(f.keys.columns) == list(KEYS) and f.labels.shape[1] == 0
    assert len(f) == len(build_match()["rounds"])


def test_a_lagged_post_column_is_the_previous_rounds_value_within_the_match():
    f = features.from_matches(_matches("A", "B"), ["map", "lag1_post_winner"],
                              labels=["post_winner"])
    df = pd.concat([f.keys, f.X, f.labels], axis=1)
    for _mid, g in df.groupby("match_id"):
        g = g.sort_values("round_no")
        assert pd.isna(g["lag1_post_winner"].iloc[0])          # nothing before round 0
        assert list(g["lag1_post_winner"].iloc[1:]) == list(g["post_winner"].iloc[:-1])


def test_a_lag_of_zero_is_the_same_round_and_raises():
    with pytest.raises(LeakError):
        check_features(["lag0_post_winner"])
    with pytest.raises(LeakError):
        features.from_matches(_matches(), ["lag0_post_winner"])


def test_lags_and_labels_must_name_real_post_columns():
    with pytest.raises(ValueError, match="unknown post_"):
        features.from_matches(_matches(), ["lag1_post_nonexistent"])
    with pytest.raises(ValueError, match="labels"):
        features.from_matches(_matches(), ["map"], labels=["map"])


def test_the_baselines_read_only_round_start_inputs():
    for cols in (bl.SCORE_STATE_INPUTS, bl.ROUND_INPUTS):
        check_features(cols)


def test_a_score_state_whose_match_is_missing_from_the_index_raises():
    m = build_match("A")
    idx = extract.extract_match(m)[0]
    other = extract.extract_match(build_match("B"))[0]
    f = features.from_matches([m], bl.SCORE_STATE_INPUTS, labels=bl.LABEL_COLS)
    with pytest.raises(ValueError, match="no Blue/Red winner"):
        bl.score_states(f, pd.DataFrame([other]))
    assert len(bl.score_states(f, pd.DataFrame([idx]))) == len(m["rounds"])


# --------------------------------------------------------------------------
# The two evasions the review found


def test_an_assigned_or_renamed_column_cannot_reach_a_model():
    m = build_match("A")
    idx, rows, _, _ = extract.extract_match(m)
    df = pd.DataFrame(rows)
    smuggled = {
        "assigned lag": df.assign(lag1_post_winner=df["post_winner"]),
        "renamed": df.drop(columns="attacker").rename(columns={"post_winner": "attacker"}),
        "overwritten": df.assign(map=df["post_winner"]),
    }
    for frame in smuggled.values():
        with pytest.raises(TypeError):
            bl.score_states(frame, pd.DataFrame([idx]))
        with pytest.raises(TypeError):
            bl.round_rows(frame)
        with pytest.raises(TypeError):
            features.from_matches(frame, ["map"])           # a frame is not matches
    # Nor can a RoundFrame be assembled by hand around one.
    bad = smuggled["assigned lag"]
    with pytest.raises(TypeError):
        RoundFrame(keys=bad[list(KEYS)], X=bad[["map", "lag1_post_winner"]],
                   labels=bad[["post_state_valid"]])
    # What the builder hands back holds only what was asked for, computed by it.
    f = features.from_matches([m], ["map", "lag1_post_winner"], labels=["post_winner"])
    assert list(f.X.columns) == ["map", "lag1_post_winner"]
    same = f.X["lag1_post_winner"].to_numpy() == f.labels["post_winner"].to_numpy()
    assert not same[0] and not same.all()


def test_a_duplicated_match_round_raises_instead_of_lagging_onto_itself():
    m = build_match("A")
    with pytest.raises(DuplicateRoundError):
        features.from_matches([m, m], ["map", "lag1_post_winner"])


def test_a_duplicated_part_file_on_disk_raises(tmp_path):
    dev = _extracted(tmp_path, _matches("A", "B"))
    part = sorted((dev / "rounds").glob("part-*.parquet"))[0]
    shutil.copy(part, part.with_name("part-99998.parquet"))   # no reader needed
    with pytest.raises(DuplicateRoundError):
        features.load(["map", "lag1_post_winner"], base=dev)


def test_load_reads_by_name_through_the_loader_and_matches_the_in_memory_build(tmp_path):
    ms = _matches("A", "B")
    dev = _extracted(tmp_path, ms)
    disk = features.load(bl.ROUND_INPUTS, ["train"], labels=bl.LABEL_COLS, base=dev)
    mem = features.from_matches(ms, bl.ROUND_INPUTS, labels=bl.LABEL_COLS)
    assert list(disk.keys.columns) == [*KEYS, "split"] and set(disk.keys["split"]) == {"train"}
    assert list(disk.X.columns) == list(bl.ROUND_INPUTS)
    assert list(disk.labels.columns) == list(bl.LABEL_COLS)
    for a, b in ((disk.X, mem.X), (disk.labels, mem.labels)):
        for c in a.columns:
            assert np.array_equal(a[c].astype(object).to_numpy(),
                                  b[c].astype(object).to_numpy()), c
