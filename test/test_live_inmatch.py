"""The running score turned into a live win probability (valwr/live/inmatch.py)."""

from __future__ import annotations

import importlib.util
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from valwr.inmatch import live_model
from valwr.inmatch.gate import Inputs
from valwr.live import inmatch, lockfile, score, state as ST
from valwr.live.inmatch import Rounds
from valwr.live.roster import LiveMatch, LivePlayer
from valwr.live.score import Score


def _seen(*scores) -> Rounds:
    r = Rounds()
    for a, e in scores:
        r.see(Score(a, e))
    return r


def test_the_order_of_the_rounds_is_rebuilt_from_the_score():
    r = _seen((0, 0), (0, 0), (1, 0), (1, 1), (1, 1), (2, 1), (4, 1))
    assert r.exact and r.won == [True, False, True, True, True]


def test_a_stretch_where_both_scored_unseen_is_not_guessed():
    r = _seen((0, 0), (1, 0), (2, 1), (3, 1))
    assert not r.exact
    assert (sum(r.won), len(r.won)) == (3, 4)


def test_joining_late():
    assert not _seen((5, 3)).exact
    assert _seen((3, 0)).exact                   # one team's wins have one order


def test_the_last_matchs_score_lingering_is_dropped():
    r = _seen((13, 7), (0, 0), (0, 1))
    assert r.exact and r.won == [False]
    assert _seen((13, 7), (1, 0)).won == [True]


@pytest.fixture(scope="module")
def model():
    """ML-1 fitted on random synthetic matches whose priors carry real signal,
    so a prior passed the wrong way round changes the answer."""
    rng = np.random.default_rng(2)
    rows, matches, lab = [], [], []
    for i in range(400):
        mid, b, r, skill = f"S{i}", 0, 0, rng.normal(0, .5)
        p = 1 / (1 + np.exp(-skill))
        while not inmatch.is_over(b, r):
            n, w = b + r, rng.random() < p
            rows.append((mid, n, i, "Ascent", live_model.attacker_of(n), b, r, True,
                         "Blue" if w else "Red"))
            b, r = b + w, r + (not w)
        matches.append((mid, i, "Ascent", p))
        lab.append((mid, int(b > r)))
    rounds = pd.DataFrame(rows, columns=live_model.LIVE_COLUMNS)
    x = Inputs(rounds, pd.DataFrame(),
               pd.DataFrame(matches, columns=["match_id", "started_at", "map", "prior_blue"]),
               rounds[["match_id", "round_no"]])
    m = live_model.fit(x, pd.DataFrame(lab, columns=["match_id", "y"]))
    assert m.fallback_coef[1] > 0.2              # the prior matters here
    return m, x


def test_the_live_number_is_the_models_own_on_the_same_match(model):
    """Replayed as a sequence of scores, every state of real match tables gets
    the probability the trained model gives it -- overtime included, and from
    either side."""
    m, x = model
    want = m.predict(x)
    last = x.rounds.groupby("match_id")["round_no"].max()
    long = last[last >= 26].index[:2]
    assert len(long) == 2
    prior = x.matches.set_index("match_id")["prior_blue"]
    for mid in ("S1", "S2", *long):
        g = x.rounds[x.rounds["match_id"] == mid]
        p = want.loc[want["match_id"] == mid, "p"].to_numpy()
        for own in ("Blue", "Red"):
            r = Rounds()
            for i, row in enumerate(g.itertuples()):
                s = (row.score_blue_before, row.score_red_before)
                r.see(Score(*map(int, s if own == "Blue" else s[::-1])))
                got = inmatch.probability(m, r, own, "Ascent", prior[mid])
                assert got["exact"]
                assert got["own_probability"] == round(p[i] if own == "Blue" else 1 - p[i], 4)


def test_an_unknown_order_uses_the_fallback_and_says_so(model):
    m, _ = model
    got = inmatch.probability(m, _seen((5, 2), (5, 3)), "Red", "Ascent", 0.4)
    assert got == {"ally": 5, "enemy": 3, "exact": False,
                   "own_probability": round(1 - m.fallback(3, 5, "Ascent", 0.4), 4)}


@pytest.mark.parametrize("scores,over", [
    ((13, 0), True), ((13, 11), True), ((12, 13), False), ((13, 12), False),
    ((14, 12), True), ((15, 14), False), ((12, 12), False), ((12, 3), False)])
def test_a_decided_match_has_no_live_number(model, scores, over):
    got = inmatch.probability(model[0], _seen((0, 0), scores), "Blue", "Ascent", 0.5)
    assert (got is None) == over == inmatch.is_over(*scores)


def test_a_score_that_may_be_the_last_matchs_is_not_shown(model):
    """5-3 on the first look may be a surrendered match still lingering."""
    r = _seen((5, 3))
    assert inmatch.probability(model[0], r, "Blue", "Ascent", 0.5) is None
    r.see(Score(5, 4))
    assert inmatch.probability(model[0], r, "Blue", "Ascent", 0.5)["exact"] is False


def test_no_score_no_number(model):
    assert inmatch.probability(model[0], Rounds(), "Blue", "Ascent", 0.5) is None


def test_a_map_the_model_never_saw_still_answers(model):
    got = inmatch.probability(model[0], _seen((0, 0), (1, 0)), "Blue", "Newmap", 0.5)
    assert 0 < got["own_probability"] < 1


def test_it_is_off_until_a_model_is_installed(tmp_path, capsys):
    assert inmatch.load(tmp_path) is None
    path = tmp_path / inmatch.MODEL_FILE
    path.write_bytes(pickle.dumps({"a": 1}))
    assert inmatch.load(tmp_path) == {"a": 1}
    path.write_bytes(b"damaged")
    assert inmatch.load(tmp_path) is None
    assert "live number off" in capsys.readouterr().out


# --- through poll_once ---------------------------------------------------


ME = "me"


def _match(mid="m1", own="Red", phase="coregame", queue="competitive"):
    other = "Blue" if own == "Red" else "Red"
    return LiveMatch(mid, phase, "Ascent", "BombGameMode",
                     [LivePlayer(ME, own, "aid", "Jett"), LivePlayer("x", other, "aid", "Jett")],
                     queue=queue)


@pytest.fixture
def poll(monkeypatch, tmp_path, model):
    """poll(match, score) -> the state, through the real poll_once."""
    from valwr.store import schema
    conn = schema.connect(tmp_path / "p.db")
    schema.create_all(conn)
    now, asked = {}, []
    monkeypatch.setattr(ST, "current_match", lambda ctx: now["match"])
    monkeypatch.setattr(ST, "_player_rows", lambda *a, **k: [])
    monkeypatch.setattr(ST, "parties", lambda *a, **k: [])
    monkeypatch.setattr(ST.R, "resolve", lambda *a, **k: ST.R.Resolution(known=set()))
    monkeypatch.setattr(ST.P, "predict", lambda *a, **k: ST.P.Prediction(
        win_probability=0.7, own_team="Red", own_probability=0.3, coverage=10,
        confidence="high", model="m", factors=[]))
    monkeypatch.setattr(lockfile, "read", lambda *a: "lock")

    def current(lock, puuid):
        asked.append(puuid)
        if isinstance(now["score"], Exception):
            raise now["score"]
        return now["score"]
    monkeypatch.setattr(score, "current", current)
    ctx = ST.LiveContext(conn=conn, bundle={"best": "m"}, index=None,
                         session=SimpleNamespace(puuid=ME), client=None,
                         settings=SimpleNamespace(region="na", platform="pc"),
                         inmatch_model=model[0])

    def run(match, at):
        now.update(match=match, score=at)
        return ST.poll_once(ctx)
    run.ctx, run.asked, run.conn = ctx, asked, conn
    yield run
    conn.close()


def test_a_match_on_red_followed_by_another(poll, model):
    m, first = model[0], _match("m1")
    assert poll(first, Score(0, 0))["live"]["own_probability"] == pytest.approx(0.3)
    got = poll(first, Score(1, 0))["live"]
    r = _seen((0, 0), (1, 0))
    assert got == inmatch.probability(m, r, "Red", "Ascent", 0.7)
    assert got["own_probability"] != inmatch.probability(m, r, "Red", "Ascent", 0.3)[
        "own_probability"]
    # The next match starts clean, and the old score lingering shows nothing.
    second = _match("m2")
    assert poll(second, Score(1, 0))["live"] is None
    assert poll(second, Score(0, 0))["live"]["exact"]
    assert poll.ctx.rounds.won == []


@pytest.mark.parametrize("match", [_match(phase="pregame"), _match(queue="unrated"),
                                   _match(queue=None)], ids=["pregame", "unrated", "unknown"])
def test_only_a_ranked_match_is_asked_about(poll, match):
    assert poll(match, Score(0, 0))["live"] is None
    assert poll.asked == []


def test_with_no_model_the_client_is_not_asked(poll):
    poll.ctx.inmatch_model = None
    assert poll(_match(), Score(0, 0))["live"] is None
    assert poll.asked == []


@pytest.mark.parametrize("error", [lockfile.ClientNotRunning("closed"), ValueError("port")])
def test_trouble_reading_the_score_leaves_the_page_alone(poll, error):
    state = poll(_match(), error)
    assert state["live"] is None and state["prediction"]["own_probability"] == 0.3


def test_trouble_in_the_model_leaves_the_prediction_alone(poll, capsys):
    class Broken:
        def predict(self, x):
            raise RuntimeError("no")
    poll.ctx.inmatch_model = Broken()
    for _ in range(2):
        state = poll(_match(), Score(0, 0))
        assert state["live"] is None and state["prediction"]["own_probability"] == 0.3
    assert capsys.readouterr().out.count("no live number") == 1


def test_the_running_score_is_not_stored_with_the_prediction(poll):
    from valwr.live import outcomes
    state = poll(_match(), Score(0, 0))
    assert state["live"] and outcomes.record(poll.conn, state)
    assert state["live"]                          # the page's copy keeps it
    kept, = poll.conn.execute("SELECT state_json FROM live_predictions").fetchone()
    assert json.loads(kept)["live"] is None


# --- putting a model there -------------------------------------------------


def _installer():
    path = Path(__file__).resolve().parent.parent / "tools" / "install_inmatch.py"
    spec = importlib.util.spec_from_file_location("install_inmatch", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_only_the_files_that_passed_are_installed(tmp_path, monkeypatch, model):
    tool = _installer()
    pkl, ledger, models = tmp_path / "m.pkl", tmp_path / "ledger.jsonl", tmp_path / "models"
    pkl.write_bytes(pickle.dumps(model[0]))
    prior = tmp_path / "prior.parquet"
    tool.gate.prior_manifest_path(prior).write_text("judged")
    models.mkdir()
    cand = SimpleNamespace(name="match_ML-1", artifacts=[pkl], prior={"table": prior})
    monkeypatch.setattr(tool.gate, "load_candidate", lambda p: (cand, b""))
    monkeypatch.setattr(tool.gate, "candidate_digest", lambda c, s: "aaa")

    def attempt(*verdicts, number=2, dirty=False, after=()):
        lines = [{"event": "started", "kind": "match", "run_id": "r", "dirty": dirty}]
        lines += [{"event": "verdict", "kind": "match", "candidate": n, "verdict": v, "run_id": "r",
                   "attempt": number, "candidate_sha256": d, "timestamp": "t"} for n, v, d in verdicts]
        ledger.write_text("\n".join(['{"cut off', *map(json.dumps, lines), *after]), "utf-8")
        return tool.install(Path("x.py"), models, ledger)
    ok = ("match_ML-1", "PASS", "aaa")
    for bad in ([("match_MA-2", "PASS", "aaa")], [("match_ML-1", "FAIL", "aaa")],
                [ok, ("match_ML-1", "ERROR", "aaa")], [("match_ML-1", "PASS", "bbb")]):
        with pytest.raises(tool.Refused):
            attempt(*bad)
        assert not list(models.iterdir())
    for more in ({"number": 4}, {"dirty": True}, {"dirty": None}, {"after": ['{"cut off']},
                 {"after": [json.dumps({"event": "started", "kind": "match", "run_id": "z"})]}):
        with pytest.raises(tool.Refused):
            attempt(ok, **more)
    good = pkl.read_bytes()
    pkl.write_bytes(pickle.dumps(object()))         # passed, but not a live model
    with pytest.raises(tool.Refused, match="cannot run"):
        attempt(ok)
    assert not list(models.iterdir())
    pkl.write_bytes(good)
    attempt(ok)
    assert [f.name for f in models.iterdir()] == [inmatch.MODEL_FILE]
    assert (models / inmatch.MODEL_FILE).read_bytes() == good
    assert (tmp_path / "match_ML-1.prior.manifest.json").read_text() == "judged"
