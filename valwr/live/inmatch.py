"""The live match-win probability: the running score turned into ML-1's inputs.

`live/score.py` says what the score is now. ML-1 (inmatch/live_model.py) also
needs the order the rounds were won in, which nobody reports, so `Rounds`
rebuilds it from watching the score change. Opened mid-match, or after a
missed stretch where both teams scored, the order is unknown and the model's
fallback -- score, side, map and prior -- answers instead; `exact` says which.

Switched off unless models/inmatch.pkl exists. tools/install_inmatch.py writes
it: a copy of the model file the in-match gate passed, never a refit.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from valwr.live.score import Score

MODEL_FILE = "inmatch.pkl"
WIN_AT = 13


def load(models_path: Path):
    """The served in-match model, or None when none has been installed."""
    path = Path(models_path) / MODEL_FILE
    if not path.exists():
        return None
    try:
        with open(path, "rb") as fh:
            return pickle.load(fh)
    except Exception as e:                          # noqa: BLE001
        # An extra. A damaged file must not take the whole page with it.
        print(f"  in-match model unreadable ({type(e).__name__}); live number off")
        return None


def is_over(ally: int, enemy: int) -> bool:
    return max(ally, enemy) >= WIN_AT and abs(ally - enemy) >= 2


@dataclass
class Rounds:
    """Who won each round so far, as far as the score's changes can tell."""
    won: list[bool] = field(default_factory=list)       # True: your team
    last: Score | None = None
    exact: bool = True
    # Is this score certainly this match's? The last match's can linger in the
    # presence for a moment, so nothing is shown until 0-0 or a change.
    confirmed: bool = False

    def see(self, s: Score) -> None:
        if s == self.last:
            return
        self.confirmed |= self.last is not None or s.ally + s.enemy == 0
        a, e = (self.last.ally, self.last.enemy) if self.last else (0, 0)
        up, down = s.ally - a, s.enemy - e
        if up < 0 or down < 0:
            # The score only falls when the old match's presence is replaced
            # by the new one's, so what was seen before is not this match.
            self.won, self.exact = [], True
            up, down = s.ally, s.enemy
        if up and down:
            self.exact = False              # both scored unseen: order unknown
        self.won += [True] * up + [False] * down
        self.last = s


def probability(model, rounds: Rounds, own_team: str, map_name: str,
                prior_blue: float) -> dict | None:
    """What the page shows, or None when there is nothing to say: no score
    known to be this match's yet, or the match is decided. `prior_blue` is
    Blue's chance, whichever team is yours."""
    s = rounds.last
    if s is None or not rounds.confirmed or is_over(s.ally, s.enemy):
        return None
    mine = own_team == "Blue"
    blue, red = (s.ally, s.enemy) if mine else (s.enemy, s.ally)
    if rounds.exact:
        p = _exact(model, [w == mine for w in rounds.won], map_name, prior_blue)
    else:
        p = model.fallback(blue, red, map_name, prior_blue)
    return {"ally": s.ally, "enemy": s.enemy, "exact": rounds.exact,
            "own_probability": round(p if mine else 1 - p, 4)}


def _exact(model, blue_won: list[bool], map_name: str, prior_blue: float) -> float:
    """ML-1 through its own `predict`, on a match table built here -- the
    feature code that trained it, never a second copy."""
    from valwr.inmatch.gate import Inputs
    from valwr.inmatch.live_model import attacker_of
    n = len(blue_won)
    before = [sum(blue_won[:i]) for i in range(n + 1)]
    rounds = pd.DataFrame({
        "match_id": "live", "round_no": range(n + 1), "started_at": 0, "map": map_name,
        "attacker": [attacker_of(i) for i in range(n + 1)],
        "score_blue_before": before,
        "score_red_before": [i - b for i, b in enumerate(before)],
        "post_played": [True] * n + [None],
        "post_winner": ["Blue" if w else "Red" for w in blue_won] + [None]})
    matches = pd.DataFrame({"match_id": ["live"], "started_at": [0], "map": [map_name],
                            "prior_blue": [prior_blue]})
    states = pd.DataFrame({"match_id": ["live"], "round_no": [n]})
    return float(model.predict(Inputs(rounds, pd.DataFrame(), matches, states))["p"].iloc[0])
