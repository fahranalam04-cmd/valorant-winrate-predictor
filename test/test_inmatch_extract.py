"""In-match extraction: sides, the future, surrenders, overtime, duplicates.

Every fixture is synthetic (valwr/inmatch/synthetic.py); nothing here opens
the real database. Extracted output is checked only through split.load,
extract.row_counts and the checkpoint -- no Parquet reader here (see
test/test_inmatch_sealed.py) -- plus extract's two counts-only helpers for
the sealed area, allow-listed there.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import sqlite3
import zlib

import pyarrow as pa
import pytest

from valwr.inmatch import extract, split
from valwr.inmatch.synthetic import (build_match, standard_attackers, swap_teams,
                                     truncate_after)


def _attackers(rows):
    return [r["attacker"] for r in rows]


def test_a_known_half_swap_and_overtime_alternation_assign_the_right_attackers():
    # Blue attacks first here -- the opposite of every real match -- so a
    # hardcoded "Red attacks first" would fail.
    winners = ["Blue", "Red"] * 12 + ["Blue", "Red", "Blue", "Blue"]
    expected = ["Blue"] * 12 + ["Red"] * 12 + ["Blue", "Red", "Blue", "Red"]
    m = build_match(winners=winners, attackers=expected)
    idx, rows, _, qc = extract.extract_match(m)
    assert _attackers(rows) == expected
    assert idx["first_attacker"] == "Blue" and idx["side_source"] == "evidence"
    assert idx["overtime"] is True
    assert qc["matches_with_side_violation"] == 0


def test_red_first_matches_get_the_mirror_assignment():
    m = build_match()
    _, rows, _, _ = extract.extract_match(m)
    assert _attackers(rows) == standard_attackers(len(rows), "Red")


def test_a_plant_by_the_wrong_side_is_counted_as_a_violation_not_voted_away():
    m = build_match()
    # Round 4: Red attacks and wins by detonation; make a Blue player the planter.
    r = m["rounds"][4]
    r["plant"] = {"round_time_in_ms": 1, "site": "A",
                  "player": {"puuid": "m1-b0", "team": "Blue"}}
    idx, rows, _, _ = extract.extract_match(m)
    assert idx["plant_violations"] == 1
    assert _attackers(rows) == standard_attackers(len(rows), "Red")


def test_a_match_with_no_side_evidence_falls_back_to_red_and_says_so():
    m = build_match(winners=["Blue", "Red", "Blue"])
    for r in m["rounds"]:
        r.update(result="Elimination", plant=None, defuse=None)
    idx, rows, _, _ = extract.extract_match(m)
    assert idx["side_source"] == "default" and rows[0]["attacker"] == "Red"


def test_rows_up_to_round_r_are_identical_when_the_future_is_deleted():
    m = build_match()
    _, full_rounds, full_events, _ = extract.extract_match(m)
    schemas = extract._schemas()
    for r in range(len(m["rounds"])):
        _, rr, ee, _ = extract.extract_match(truncate_after(m, r))
        want_r = [x for x in full_rounds if x["round_no"] <= r]
        want_e = [x for x in full_events if x["round_no"] <= r]
        assert rr == want_r and ee == want_e
        # And byte for byte once written as Arrow.
        a = pa.Table.from_pylist(rr, schema=schemas["rounds"])
        b = pa.Table.from_pylist(want_r, schema=schemas["rounds"])
        assert a.equals(b)


def test_score_before_a_round_counts_only_earlier_rounds():
    m = build_match()
    _, rows, _, _ = extract.extract_match(m)
    blue = red = 0
    for row, rnd in zip(rows, m["rounds"]):
        assert (row["score_blue_before"], row["score_red_before"]) == (blue, red)
        blue += rnd["winning_team"] == "Blue"
        red += rnd["winning_team"] == "Red"


def test_a_surrendered_match_keeps_phantom_rounds_out_of_the_score():
    winners = ["Red", "Red", "Blue", "Red", "Red", "Red", "Red", "Red",
               "Red", "Red", "Red", "Red", "Red"]
    m = build_match(winners=winners, surrender_from=8)
    idx, rows, _, qc = extract.extract_match(m)
    played = [r for r in rows if r["post_played"]]
    phantom = [r for r in rows if not r["post_played"]]
    assert len(played) == 8 and len(phantom) == 5
    assert all(r["post_result"] == "Surrendered" for r in phantom)
    # Only the moment of surrender is a valid state; later ones are padding.
    assert [r["round_no"] for r in rows if r["post_state_valid"]] == list(range(9))
    assert {(r["score_blue_before"], r["score_red_before"]) for r in phantom} == {(1, 7)}
    assert idx["surrendered"] and not idx["reaches_13"]
    assert idx["score_reconciles_played"] and idx["eligible"]
    assert qc["surrender_rounds"] == 5


def _empty_result_round(plant=False, defuse=False, attacker_deaths=()):
    """Round 3 of a default match (Red attacks, Blue defends and wins) with an
    empty result, an optional plant/defuse, and Red players killed in the
    order given (indices into Red's roster; a repeat is a revive)."""
    m = build_match()
    rn = 3
    r = m["rounds"][rn]
    assert r["winning_team"] == "Blue" and r["result"] == ""
    r["plant"] = ({"round_time_in_ms": 30_000, "site": "A",
                   "player": {"puuid": "m1-r1", "team": "Red"}} if plant else None)
    r["defuse"] = ({"round_time_in_ms": 70_000,
                    "player": {"puuid": "m1-b0", "team": "Blue"}} if defuse else None)
    m["kills"] = [k for k in m["kills"] if k["round"] != rn] + [
        {"time_in_round_in_ms": 1_000 * (j + 1), "time_in_match_in_ms": 1_000 * (j + 1),
         "round": rn, "killer": {"puuid": "m1-b0", "team": "Blue"},
         "victim": {"puuid": f"m1-r{v}", "team": "Red"}, "assistants": [],
         "weapon": {"name": "Vandal"}} for j, v in enumerate(attacker_deaths)]
    _, rows, _, qc = extract.extract_match(m)
    assert rows[rn]["attacker"] == "Red"
    return rows[rn], qc


def test_an_empty_result_with_no_plant_and_survivors_is_a_timeout():
    row, qc = _empty_result_round(attacker_deaths=(0, 1, 2))
    assert row["post_result"] == "TimeExpired" and row["post_result_inferred"]
    assert row["post_result_api"] == "" and row["post_attackers_dead"] == 3
    assert qc["empty_result_inferred_TimeExpired"] >= 1


def test_an_empty_result_after_a_plant_and_defuse_is_a_defuse():
    row, _ = _empty_result_round(plant=True, defuse=True, attacker_deaths=(0,))
    assert row["post_result"] == "Defuse" and row["post_result_inferred"]


def test_an_empty_result_after_a_plant_without_a_defuse_is_left_unknown():
    # Defenders won after a plant with no defuse: the data cannot say how.
    row, qc = _empty_result_round(plant=True, attacker_deaths=(0, 1, 2, 3, 4))
    assert row["post_result"] == "UnknownPostPlant"
    assert qc["empty_result_inferred_UnknownPostPlant"] == 1


def test_an_empty_result_with_every_attacker_dead_is_an_elimination():
    row, qc = _empty_result_round(attacker_deaths=(0, 1, 2, 3, 4))
    assert row["post_result"] == "Elimination" and row["post_attackers_dead"] == 5
    assert qc["empty_result_inferred_Elimination"] == 1


def test_five_attacker_deaths_with_a_revive_are_not_an_elimination():
    # Player 0 dies, is revived, dies again: five kills, four distinct dead.
    row, _ = _empty_result_round(attacker_deaths=(0, 1, 0, 2, 3))
    assert row["post_attackers_dead"] == 4 and row["post_result"] == "TimeExpired"


def test_a_result_the_api_gave_is_kept_and_not_marked_inferred():
    _, rows, _, _ = extract.extract_match(build_match())
    given = [r for r in rows if r["post_result_api"]]
    assert given and all(not r["post_result_inferred"] for r in given)
    assert all(r["post_result"] == r["post_result_api"] for r in given)


def test_every_round_column_is_a_key_a_round_start_feature_or_post():
    from valwr.inmatch.features import KEYS, ROUND_START_FEATURES
    names = {f.name for f in extract._schemas()["rounds"]}
    start = names - {n for n in names if n.startswith("post_")}
    assert start == set(KEYS) | {"round_no"} | set(ROUND_START_FEATURES)
    # The same-round outcome columns the reviewer listed are all post_.
    for n in ("winner", "result", "planted", "first_blood_team", "n_kills",
              "blue_afk", "red_afk", "played", "state_valid"):
        assert n not in names and f"post_{n}" in names


def test_overtime_rounds_are_flagged_and_scores_keep_counting():
    winners = ["Blue", "Red"] * 12 + ["Blue", "Red", "Red", "Red"]
    m = build_match(winners=winners)
    idx, rows, _, _ = extract.extract_match(m)
    assert idx["overtime"] and idx["winner"] == "Red"
    assert (rows[-1]["score_blue_before"], rows[-1]["score_red_before"]) == (13, 14)


def test_a_draw_and_a_short_roster_are_not_eligible():
    draw = build_match(winners=["Blue", "Red"] * 12 + ["Blue", "Red"])
    short = build_match(roster=(4, 6))
    assert not extract.extract_match(draw)[0]["eligible"]
    assert not extract.extract_match(short)[0]["eligible"]
    assert extract.extract_match(build_match())[0]["eligible"]


def test_events_rebuild_alive_counts_and_spike_state():
    m = build_match()
    _, rows, events, _ = extract.extract_match(m)
    r0 = [e for e in events if e["round_no"] == 0]
    kinds = [e["kind"] for e in r0]
    assert kinds[0] == "kill" and [e["seq"] for e in r0] == list(range(len(r0)))
    planted = [e for e in events if e["kind"] == "plant"]
    assert all(e["actor_is_attacker"] for e in planted)
    assert all(e["actor_is_attacker"] is False
               for e in events if e["kind"] == "defuse")


# -------------------------------------------------------------------------
# The streaming run, against a throwaway database


def _db(path, responses):
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE raw_response (id INTEGER PRIMARY KEY, endpoint TEXT, "
              "params TEXT, fetched_at INTEGER, status INTEGER, body TEXT)")
    for i, (endpoint, data) in enumerate(responses, 1):
        body = zlib.compress(json.dumps({"status": 200, "data": data}).encode())
        c.execute("INSERT INTO raw_response VALUES (?,?,?,?,?,?)",
                  (i, endpoint, "{}", 0, 200, body))
    c.commit()
    c.close()
    return f"file:{path.as_posix()}?mode=ro"


def _dev(tmp_path):
    return extract.development_dir(tmp_path / "out")


def _count(dev, name):
    return extract.row_counts(dev)[name]


def test_a_match_in_two_raw_responses_is_extracted_once(tmp_path):
    a, b = build_match("A"), build_match("B", started_at=1790000100)
    uri = _db(tmp_path / "raw.db", [
        ("/valorant/v4/by-puuid/matches/na/pc/x", [a, b]),
        ("/valorant/v4/by-puuid/matches/na/pc/y", [b]),
        ("/valorant/v4/match/na/B", b),                # the single-match shape
    ])
    ck = extract.run(uri, _dev(tmp_path), log=lambda *_: None)
    assert _count(_dev(tmp_path), "match_index") == 2
    assert ck["counters"]["_all"]["duplicate_copies"] == 2
    assert ck["counters"]["_all"]["duplicate_copies_differing"] == 0


def test_an_interrupted_run_resumes_without_duplicating(tmp_path):
    ms = [build_match(f"M{i}", started_at=1790000000 + i) for i in range(6)]
    uri = _db(tmp_path / "raw.db", [("/x/matches/y", [m, ms[0]]) for m in ms])
    out = _dev(tmp_path)
    extract.run(uri, out, stop_after=2, log=lambda *_: None)
    # A crash after writing a part but before the checkpoint leaves an orphan.
    orphan = out / "rounds" / "part-00099.parquet"
    orphan.write_bytes(b"junk")
    extract.run(uri, out, log=lambda *_: None)
    assert not orphan.exists()
    assert _count(out, "match_index") == 6
    assert _count(out, "rounds") == 6 * len(ms[0]["rounds"])


def test_the_extractor_refuses_a_checkpoint_from_another_schema(tmp_path):
    out = _dev(tmp_path)
    out.mkdir(parents=True)
    (out.parent / "_checkpoint.json").write_text(json.dumps({"schema_version": -1}))
    with pytest.raises(RuntimeError):
        extract.load_checkpoint(out)


def test_swapped_team_labels_swap_every_side_and_score():
    m = build_match()
    _, rows, _, _ = extract.extract_match(m)
    _, swapped, _, _ = extract.extract_match(swap_teams(m))
    flip = {"Blue": "Red", "Red": "Blue"}
    for a, b in zip(rows, swapped):
        assert b["attacker"] == flip[a["attacker"]]
        assert (b["score_blue_before"], b["score_red_before"]) == \
            (a["score_red_before"], a["score_blue_before"])
        assert b["blue_loadout"] == a["red_loadout"]


def test_a_later_copy_with_different_round_winners_is_recorded(tmp_path):
    a = build_match("A")
    changed = build_match("A")
    changed["rounds"][3]["winning_team"] = "Red"       # disagrees with copy 1
    same = build_match("A")
    same["rounds"][0]["ceremony"] = "Other"            # differs, but not in content
    uri = _db(tmp_path / "raw.db", [("/x/matches/y", [a]), ("/x/matches/z", [same]),
                                    ("/x/matches/w", [changed])])
    out = _dev(tmp_path)
    ck = extract.run(uri, out, log=lambda *_: None)
    assert ck["counters"]["_all"]["duplicate_copies"] == 2
    assert ck["counters"]["_all"]["duplicate_copies_differing"] == 1
    idx = split.load("match_index", base=out, eligible_only=False)
    assert len(idx) == 1
    row = idx.iloc[0]
    assert (str(row["match_id"]), int(row["started_at"]), int(row["kept_raw_id"]),
            int(row["n_copies"]), int(row["last_raw_id"]), bool(row["later_copy_differs"])) \
        == ("A", 1790000000, 1, 3, 3, True)
    assert int(row["raw_id"]) == 1 and row["content_hash"] == extract.content_hash(a)


def test_the_content_hash_ignores_everything_but_winners_and_final_score():
    a = build_match("A")
    b = build_match("A")
    b["rounds"][2]["result"] = "Elimination"
    b["kills"] = []
    assert extract.content_hash(a) == extract.content_hash(b)
    b["teams"][0]["rounds"]["won"] += 1
    assert extract.content_hash(a) != extract.content_hash(b)


def test_a_match_that_breaks_the_extractor_is_quarantined_and_the_run_goes_on(tmp_path):
    good = [build_match(f"G{i}", started_at=1790000000 + i) for i in range(3)]
    bad = build_match("BAD", started_at=1790000100)
    uri = _db(tmp_path / "raw.db", [("/x/matches/y", [good[0], bad]),
                                    ("/x/matches/y", [good[1]]),
                                    ("/x/matches/y", [good[2]])])
    out = _dev(tmp_path)

    def fragile(m):
        if m["metadata"]["match_id"] == "BAD":
            raise KeyError("something unforeseen")
        return extract.extract_match(m)

    ck = extract.run(uri, out, log=lambda *_: None, extract=fragile)
    assert _count(out, "match_index") == 3
    assert ck["counters"]["_all"]["quarantined"] == 1
    assert ck["last_raw_id"] == 3
    q = [json.loads(x) for x in (out.parent / "quarantine.jsonl").read_text().splitlines()]
    assert q == [{"raw_id": 1, "match_id": "BAD",
                  "error": "KeyError: 'something unforeseen'"}]


def test_rows_of_later_matches_are_written_to_a_separate_area(tmp_path):
    from valwr.model.holdout import DEVELOPMENT_END
    early = build_match("E", started_at=DEVELOPMENT_END - 10)
    late = build_match("L", started_at=DEVELOPMENT_END)
    uri = _db(tmp_path / "raw.db", [("/x/matches/y", [early, late])])
    out = _dev(tmp_path)
    extract.run(uri, out, log=lambda *_: None)
    n_rounds = len(early["rounds"])
    dev = extract.row_counts(out)
    # Exactly the early match in the development directory...
    assert dev["match_index"] == 1 and dev["rounds"] == n_rounds
    # ...and the later one beside it (counted from metadata, never read).
    later = extract._sealed_row_counts(out)
    assert later["match_index"] == 1 and later["rounds"] == n_rounds
    assert list(split.load("match_index", base=out, eligible_only=False)["match_id"]) == ["E"]


def test_the_extractor_takes_a_development_directory_only(tmp_path):
    with pytest.raises(ValueError, match="development directory"):
        extract.run("file:x?mode=ro", tmp_path / "out", log=lambda *_: None)


def _summary_tool():
    path = pathlib.Path(__file__).resolve().parent.parent / "tools" / "inmatch_extract.py"
    spec = importlib.util.spec_from_file_location("inmatch_extract_tool", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_summary_and_the_checkpoint_carry_no_later_match_tallies(tmp_path, capsys):
    from valwr.model.holdout import DEVELOPMENT_END
    early = build_match("E", started_at=DEVELOPMENT_END - 10)
    # Seven later matches, so their totals are distinctive numbers.
    late = [build_match(f"L{i}", started_at=DEVELOPMENT_END + i) for i in range(7)]
    uri = _db(tmp_path / "raw.db", [("/x/matches/y", [early, *late])])
    out = _dev(tmp_path)
    ck = extract.run(uri, out, log=lambda *_: None)
    # The checkpoint holds development and raw-layer counters only, and no
    # total to subtract the development count from.
    assert set(ck["counters"]) == {"development", "_all"}
    assert not {"matches", "match_objects"} & set(ck["counters"]["_all"])
    assert ck["counters"]["development"]["matches"] == 1
    on_disk = json.loads((out.parent / "_checkpoint.json").read_text())
    assert set(on_disk["counters"]) == {"development", "_all"}
    # The later matches' counters were kept, in the sealed directory.
    later = extract._sealed_counters(out)
    assert later["counters"]["later"]["matches"] == 7 and not later["inexact"]
    assert later["counters"]["raw_totals"]["match_objects"] == 8
    later_rows = extract._sealed_row_counts(out)
    assert later_rows["match_index"] == 7

    capsys.readouterr()
    _summary_tool().summary(out)
    text = capsys.readouterr().out
    assert "not_development" not in text and "sealed" not in text.lower()
    dev_rows = extract.row_counts(out)
    for n in (later_rows["rounds"], later_rows["events"],
              later_rows["rounds"] + dev_rows["rounds"],
              later_rows["events"] + dev_rows["events"],
              later["counters"]["later"]["rounds_played"], 8):
        assert not re.search(rf"(?<![\d,]){n:,}(?![\d,])", text), n
    assert "| distinct competitive matches | 1 |" in text


def test_a_legacy_checkpoint_has_its_later_match_counters_moved_out(tmp_path, capsys):
    early = build_match("E")
    uri = _db(tmp_path / "raw.db", [("/x/matches/y", [early])])
    out = _dev(tmp_path)
    out.mkdir(parents=True)
    legacy = {"schema_version": extract.SCHEMA_VERSION, "last_raw_id": 0,
              "next_part": 0, "started": 0,
              "counters": {"_all": {"responses": 5, "matches": 12,
                                    "match_objects": 14},
                           "development": {"matches": 3},
                           "not_development": {"matches": 9, "rounds_played": 171}}}
    (out.parent / "_checkpoint.json").write_text(json.dumps(legacy))
    capsys.readouterr()
    _summary_tool().summary(out)                  # read-only: nothing moved yet...
    text = capsys.readouterr().out
    raw = text.split("Raw layer")[1]
    assert "171" not in text and "12" not in raw and "14" not in raw
    extract.run(uri, out, log=lambda *_: None)      # ...the next run moves it
    ck = json.loads((out.parent / "_checkpoint.json").read_text())
    assert set(ck["counters"]) == {"development", "_all"}
    assert "matches" not in ck["counters"]["_all"]
    assert not {"matches", "match_objects"} & set(ck["counters"]["_all"])
    assert ck["counters"]["development"]["matches"] == 4
    later = extract._sealed_counters(out)["counters"]
    assert later["later"] == {"matches": 9, "rounds_played": 171}
    assert later["raw_totals"] == {"match_objects": 15}     # 14 legacy + 1 new
