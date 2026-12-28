"""In-match split rules and the loader that guards the holdouts."""

from __future__ import annotations

import json
import sqlite3
import zlib

import pytest

from valwr.inmatch import extract, split
from valwr.inmatch.synthetic import build_match
from valwr.model import holdout

DAY = 86_400
DEV_END = holdout.DEVELOPMENT_END
TRAIN_END, VAL_END = holdout.TRAIN_END, holdout.VAL_END


@pytest.fixture
def extracted(tmp_path):
    """Ten matches in each development slice, then four at or after the
    development end. Returns the development directory."""
    starts = ([TRAIN_END - (10 - i) * DAY for i in range(10)]
              + [TRAIN_END + i * DAY for i in range(10)]
              + [VAL_END + i * 3600 for i in range(10)])
    starts += [DEV_END, DEV_END + DAY, DEV_END + 10 * DAY, DEV_END + 40 * DAY]
    ms = [build_match(f"M{i:02d}", started_at=t) for i, t in enumerate(starts)]
    db = tmp_path / "raw.db"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE raw_response (id INTEGER PRIMARY KEY, endpoint TEXT, "
              "params TEXT, fetched_at INTEGER, status INTEGER, body TEXT)")
    for i in range(0, len(ms), 5):
        body = zlib.compress(json.dumps({"data": ms[i:i + 5]}).encode())
        c.execute("INSERT INTO raw_response (endpoint, params, fetched_at, status, body) "
                  "VALUES ('/x/matches/y', '{}', 0, 200, ?)", (body,))
    c.commit()
    c.close()
    dev = extract.development_dir(tmp_path / "out")
    extract.run(f"file:{db.as_posix()}?mode=ro", dev, log=lambda *_: None)
    return dev


def test_the_loaders_refusal_is_a_holdout_violation():
    assert issubclass(split.HoldoutError, holdout.HoldoutViolation)


def test_extraction_stores_later_rows_flagged_only_as_not_development(extracted):
    idx = split.load("match_index", base=extracted, eligible_only=False)
    assert len(idx) == 30 and idx["development"].all()
    # The four later matches went to the other area (counted, not read)...
    assert extract._sealed_row_counts(extracted)["match_index"] == 4
    # ...and the flag a later match is stored with says only that.
    late = extract.extract_match(build_match("L", started_at=DEV_END))[0]
    assert late["development"] is False
    # No holdout-set label is stored anywhere.
    assert not {"window", "set", "holdout"} & set(idx.columns)


def test_the_loader_refuses_the_extraction_root(extracted):
    with pytest.raises(ValueError, match="development directory"):
        split.load("rounds", base=extracted.parent)


@pytest.mark.parametrize("name", ["confirm", "prospective", "gap", "holdout", "all"])
def test_the_loader_refuses_holdout_outcomes(extracted, name):
    for dataset in ("rounds", "events", "match_index"):
        with pytest.raises(split.HoldoutError):
            split.load(dataset, [name], base=extracted)
        with pytest.raises(split.HoldoutError):
            split.load(dataset, ["train", name], base=extracted)


def test_the_loader_never_returns_a_row_at_or_after_the_holdout_start(extracted):
    for dataset in ("rounds", "events", "match_index"):
        df = split.load(dataset, base=extracted, eligible_only=False)
        assert len(df) and int(df["started_at"].max()) < DEV_END


def test_a_slice_lookup_for_a_holdout_time_raises():
    b = split.boundaries()
    with pytest.raises(split.HoldoutError):
        b.slice_of(DEV_END)
    with pytest.raises(split.HoldoutError):
        b.slices([0, DEV_END + 1])


def test_the_same_match_never_lands_in_two_splits(extracted):
    df = split.load("rounds", base=extracted)
    assert df.groupby("match_id", observed=True)["split"].nunique().max() == 1
    assert set(df["split"]) == {"train", "val", "test"}
    # And the splits are ordered in time: every train match precedes every val.
    by = df.groupby("split")["started_at"]
    assert by.max()["train"] < by.min()["val"] <= by.max()["val"] < by.min()["test"]


def test_the_split_is_the_shared_fixed_calendar_epoch():
    b = split.boundaries()
    assert (b.train_end, b.val_end, b.epoch) == (TRAIN_END, VAL_END, holdout.EPOCH)
    assert b.slice_of(TRAIN_END - 1) == "train" and b.slice_of(TRAIN_END) == "val"
    assert b.slice_of(VAL_END - 1) == "val" and b.slice_of(VAL_END) == "test"
    assert b.slice_of(DEV_END - 1) == "test"


def test_loading_one_split_reads_exactly_that_splits_rows(extracted):
    full = split.load("rounds", base=extracted)
    for sp in ("train", "val", "test"):
        one = split.load("rounds", [sp], base=extracted)
        want = full[full["split"] == sp]
        assert len(one) == len(want) and set(one["split"]) == {sp}
        assert set(one["match_id"].astype(str)) == set(want["match_id"].astype(str))


def test_each_split_gets_exactly_its_calendar_slice(extracted):
    df = split.load("match_index", base=extracted)
    assert df.groupby("split").size().to_dict() == {"train": 10, "val": 10, "test": 10}


def test_the_loader_reads_nothing_outside_the_development_directory(extracted):
    import shutil
    shutil.rmtree(extract._layout(extracted)[2])
    for dataset in ("rounds", "events", "match_index"):
        assert len(split.load(dataset, base=extracted, eligible_only=False))


def test_the_loader_joins_the_dedup_record_onto_the_match_index(extracted):
    df = split.load("match_index", base=extracted)
    assert (df["n_copies"] == 1).all() and not df["later_copy_differs"].any()
    assert (df["kept_raw_id"] == df["raw_id"]).all()
