"""Reading the running score from the client's presence (valwr/live/score.py)."""

from __future__ import annotations

import base64
import importlib.util
import json
import pathlib

import pytest

from valwr.live import lockfile, score, session

ME, FRIEND = "me-puuid", "friend-puuid"


def _enc(d) -> str:
    return base64.b64encode(json.dumps(d).encode()).decode()


FLAT = {"sessionLoopState": "INGAME", score.ALLY: 7, score.ENEMY: 4}
MIXED = {"matchPresenceData": {"sessionLoopState": "INGAME", "matchMap": "x"},
         score.ALLY: 7, score.ENEMY: 4}
NESTED = {"matchPresenceData": {"sessionLoopState": "INGAME"},
          "partyPresenceData": {score.ALLY: 7, score.ENEMY: 4}}


@pytest.mark.parametrize("data", [FLAT, MIXED, NESTED], ids=["flat", "mixed", "nested"])
def test_the_score_is_found_in_every_layout_seen_in_the_wild(data):
    assert score.parse(data) == score.Score(7, 4)


def test_nil_nil_is_a_score_not_a_missing_one():
    assert score.parse({**FLAT, score.ALLY: 0, score.ENEMY: 0}) == score.Score(0, 0)


@pytest.mark.parametrize("data", [
    None, {}, {score.ALLY: 7, score.ENEMY: 4},
    {**FLAT, "partyOwnerSessionLoopState": "MENUS"},
    {**FLAT, "sessionLoopState": "MENUS"}, {**FLAT, "sessionLoopState": "PREGAME"},
    {"sessionLoopState": "INGAME", score.ALLY: 7},
    {**FLAT, score.ALLY: "7"}, {**FLAT, score.ALLY: -1}, {**FLAT, score.ALLY: True}])
def test_anything_unrecognised_is_no_score(data):
    assert score.parse(data) is None


@pytest.mark.parametrize("private", [None, "", "not base64!", _enc([1, 2]), "/////w=="])
def test_a_payload_that_is_not_a_json_object_decodes_to_none(private):
    assert score.decode(private) is None


class _Lock:
    """A lock whose client answers one canned body and records each request."""
    def __init__(self, body, seen):
        self.body, self.seen = body, seen

    def client(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, url):
        self.seen.append(("GET", url))
        return self

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def test_only_your_own_entry_is_decoded(monkeypatch):
    seen, decoded = [], []
    real = score.decode
    monkeypatch.setattr(score, "decode", lambda p: decoded.append(p) or real(p))
    mine = _enc(FLAT)
    body = {"presences": [
        {"puuid": FRIEND, "product": "valorant", "private": _enc({**FLAT, score.ALLY: 1})},
        {"puuid": ME, "product": "league_of_legends", "private": "x"},
        {"puuid": ME, "product": "valorant", "private": mine}]}
    assert score.current(_Lock(body, seen), ME) == score.Score(7, 4)
    assert decoded == [mine]
    assert seen == [("GET", score.PRESENCES)]


@pytest.mark.parametrize("body", [{}, {"presences": None}, {"presences": []}, []])
def test_no_presence_is_no_score(body):
    assert score.current(_Lock(body, []), ME) is None


def _probe():
    path = pathlib.Path(__file__).resolve().parent.parent / "tools" / "probe_score.py"
    spec = importlib.util.spec_from_file_location("probe_score", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_probe_masks_ids_used_as_keys():
    shape = _probe().shape({"a": {"0f8fad5b-d9cb-469f-a165-70867728950e": 1, "teamId": 2},
                            "123456789": 3})
    assert shape == {"a.<id>": "int", "a.teamId": "int", "<id>": "int"}


def test_the_probe_records_each_change_once_and_no_identity(monkeypatch):
    probe, rows, now = _probe(), [], [0.0]
    secret = {"accountId": "SECRET-ID", "partyId": "SECRET-PARTY"}
    feed = iter([{**FLAT, **secret, score.ALLY: a, score.ENEMY: e}
                 for a, e in ((0, 0), (0, 0), (1, 0), (1, 0), (1, 1))])
    monkeypatch.setattr(lockfile, "game_is_running", lambda *a: True)
    monkeypatch.setattr(lockfile, "read", lambda *a: object())
    monkeypatch.setattr(session, "build", lambda lock: type("S", (), {"puuid": ME})())
    monkeypatch.setattr(score, "own_presence", lambda lock, p: next(feed, None))

    def sleep(s):
        now[0] += s
    n = probe.watch(20 / 3600, rows.append, sleep=sleep, clock=lambda: now[0])
    assert n == 3
    assert [(r["ally"], r["enemy"]) for r in rows if "ally" in r] == [(0, 0), (1, 0), (1, 1)]
    assert sum("fields" in r for r in rows) == 1
    assert "SECRET" not in json.dumps(rows) and ME not in json.dumps(rows)


def test_a_payload_that_is_not_text_is_no_score():
    from valwr.live import score as live_score
    assert live_score.decode(5) is None and live_score.decode({"a": 1}) is None
