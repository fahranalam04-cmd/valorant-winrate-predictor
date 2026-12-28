"""Replay historical matches through the LIVE path, end to end.

Every other check in this project exercises the *training* path: build the
feature matrix, fit, score. That leaves the code you actually run in a match
verified by whatever games you happened to play -- five, in this case.

The model is always named on the command line (`--model`). This tool used to
load the shipped `models/model.joblib` whatever was being studied, so a replay
of a candidate silently measured the incumbent.

Two ways to run it.

**End-to-end agreement (the original behaviour).**

    python tools/backtest_live.py --model models/model.joblib \
        [--matches 500] [--period val|test] [--fallback off|on]

Replays real matches exactly as the live client would deliver them: a roster of
ten puuids, teams and agents, and nothing else. It then asks whether
`predict.predict()` agrees with `features.build.build_match()` on the same
match (a divergence names the feature responsible), and how the two score.
`--fallback off` is the code path before the never-seen-player fallback, and
reproduces earlier runs exactly; by default the live setting
(`predict.LOBBY_FALLBACK`) is used.

**Bracketing replay (`--replay`), validation period only.**

    python tools/backtest_live.py --model M --replay [--matrix PARQUET]
        [--modes no-fetch,enemy-miss,all-fetched] [--draws 5] [--out DIR]

The real resolver fetches never-seen and stale players *before* predicting;
how many fetches land inside its deadline is not knowable offline. So three
modes bracket it (definitions in docs/LIVE-SKEW.md, section 3):

  no-fetch     every slot reads the newest stored row before the match, as
               `predict._roster_rows` does. The end-to-end mode above.
  enemy-miss   one team (a random "own" player's) is fetched, the other is not.
  all-fetched  every slot the resolver would refetch (no stored row in the last
               2 h, or fewer than 5 stored) gets the player's previous
               competitive match: the stored row if one is within 1 h before
               the match, otherwise imputed as the target row minus a one-match
               lag drawn from consecutive training-slice pairs (averaged over
               `--draws` draws). This is an imputation, not a measurement.

Each mode is run with the never-seen-player fallback off and on (the same
`predict.lobby_fallback` the live path calls). For each, the paired per-match
log-loss difference **live minus training** (positive = the live path is
worse) is reported with the day-cluster and 7-day block bootstrap SEs from
`tools/gate.py`'s `paired_decision` (imported, never run: its verdict is not
used), plus fallback on minus off, and a dose-response by known slots.

Only tier, account level and party differ between the live and training paths
for the same database (docs/LIVE-SKEW.md section 1), so each mode's per-slot
values go through `team.build` and the eight affected columns are swapped into
the training-path row. Two known-answer checks guard that shortcut and abort
the run if either fails: the target values rebuild the training row's columns
exactly, and the real `LP.predict` equals the swapped no-fetch row, fallback
off and on, on the first `--check` matches.

The training-path rows come from `--matrix` (read with the bundle's own
identity check, so the matrix was built at that model's norms; the gate's
coverage-filtered population), or are built match by match with `build_match`.

Reads through `holdout.open_development` only, asserts every match is
development data (before the development end), and writes nothing but `--out`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from valwr import config
from valwr.features import build as fb
from valwr.features import team as tf
from valwr.features.player import PlayerFeatures
from valwr.live import predict as LP
from valwr.live import resolve as RS
from valwr.live.roster import LiveMatch, LivePlayer
from valwr.live.resolve import Resolution
from valwr.model import evaluate, serving, split
from valwr.model.holdout import (DEVELOPMENT_END,
                                 assert_development, open_development)
from valwr.store import temporal

# The two paths share build_match, so they should agree to floating-point
# noise. Anything above this is a real difference in how inputs are assembled.
AGREEMENT_TOLERANCE = 1e-9

MODES = ("no-fetch", "enemy-miss", "all-fetched")
STALE = RS.STALE_AFTER_SECONDS      # the resolver refetches past this age
THIN = RS.THIN_HISTORY              # ... or below this many stored matches
P_GAP = 3600                        # a stored row this close before is "P"
LAG_WINDOW = 120 * 86400            # training-slice span the lag is drawn from
AFFECTED = ["tier_mean", "tier_max", "tier_min", "tier_std",
            "account_level_mean", "max_party", "n_parties", "n_grouped"]
DCOLS = [f"d_{c}" for c in AFFECTED]
TEAMS = (fb.TEAM_A, "Red")


def _gate():
    """tools/gate.py as a module, for `paired_decision` only. Importing it
    runs nothing: the gate writes its ledger only from `main()`."""
    if "gate" in sys.modules:
        return sys.modules["gate"]
    spec = importlib.util.spec_from_file_location("gate", ROOT / "tools" / "gate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gate"] = mod           # dataclasses look their module up by name
    spec.loader.exec_module(mod)
    return mod


# ===================================================== end-to-end agreement

def as_live(rows: list[dict], map_name: str) -> LiveMatch:
    """A stored match, in the shape the client would hand over mid-game.

    Deliberately lossy: puuid, team and agent only. Everything the client does
    not expose -- score, tier, party, the outcome -- is dropped, so the replay
    cannot accidentally use something the live path would never have.
    """
    return LiveMatch(
        match_id=rows[0]["match_id"], phase="coregame", map_name=map_name,
        mode="BombGameMode", flow="Matchmaking",
        players=[LivePlayer(puuid=r["puuid"], team=r["team"], agent_id="x",
                            agent=r["agent"] or "?") for r in rows])


def training_path(conn, rows, match_row, bundle) -> tuple[float, dict] | None:
    """What the training pipeline would compute for this match."""
    mf = fb.build_match(conn, dict(match_row), rows, bundle["norms"],
                        bundle["prior_rate"], bundle["roles"],
                        require_outcome=False)
    if mf is None:
        return None
    cols = bundle["columns"]
    est = (bundle["estimators"].get(bundle["best"])
           or bundle["estimators"]["logistic"])
    x = [[mf.values.get(c, 0.0) for c in cols]]
    if not hasattr(est, "predict_proba"):
        return None                     # a fitted baseline; not comparable here
    return float(est.predict_proba(x)[0][1]), mf.values


def agreement(conn, bundle, b, args, fallback: bool | None) -> int:
    lo, hi = ((b.train_end, b.val_end) if args.period == "val"
              else (b.val_end, DEVELOPMENT_END))
    matches = conn.execute(
        "SELECT m.* FROM matches m WHERE m.started_at >= ? AND m.started_at < ? "
        f"AND {split.TARGET_SQL}", (lo, hi)).fetchall()
    print(f"{len(matches):,} resolved matches in the {args.period} period")

    rng = random.Random(args.seed)
    rng.shuffle(matches)

    agree_max = 0.0
    diverged: list[tuple[str, float]] = []
    per_feature: dict[str, float] = defaultdict(float)
    live_p, train_p, labels = [], [], []
    skipped = 0
    started = time.time()

    for m in matches:
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM match_players WHERE match_id = ?",
            (m["match_id"],)).fetchall()]
        if len(rows) != 10:
            skipped += 1
            continue
        as_of = m["started_at"]
        assert_development([as_of], "backtest_live match")

        tp = training_path(conn, rows, m, bundle)
        if tp is None:
            skipped += 1
            continue
        p_train, train_values = tp

        live = as_live(rows, m["map"])
        res = Resolution(known={r["puuid"] for r in rows})
        pred = LP.predict(conn, live, bundle, res, rows[0]["puuid"],
                          as_of=as_of, fallback=fallback)
        if pred is None:
            skipped += 1
            continue

        gap = abs(pred.win_probability - p_train)
        agree_max = max(agree_max, gap)
        if gap > AGREEMENT_TOLERANCE:
            diverged.append((m["match_id"], gap))
            live_values = fb.build_match(
                conn, {**dict(m), "winner": None, "rounds_blue": None,
                       "rounds_red": None, "started_at": as_of},
                LP._roster_rows(live, conn, as_of, fallback), bundle["norms"],
                bundle["prior_rate"], bundle["roles"],
                require_outcome=False)
            if live_values is not None:
                for k, v in live_values.values.items():
                    per_feature[k] = max(per_feature[k],
                                         abs(v - train_values.get(k, 0.0)))

        live_p.append(pred.win_probability)
        train_p.append(p_train)
        labels.append(1 if m["winner"] == "Blue" else 0)
        if len(live_p) >= args.matches:
            break

    if not live_p:
        print("no matches could be replayed")
        return 1

    n = len(live_p)
    print(f"replayed {n:,} matches in {time.time() - started:.0f}s "
          f"({skipped:,} skipped)\n")

    print("=" * 66)
    print("DOES THE LIVE PATH AGREE WITH THE TRAINING PATH?")
    print("=" * 66)
    print(f"  largest probability gap : {agree_max:.2e}")
    print(f"  matches over {AGREEMENT_TOLERANCE:.0e}      : "
          f"{len(diverged):,} of {n:,}")
    if per_feature:
        print("\n  features responsible, worst first:")
        for k, v in sorted(per_feature.items(), key=lambda kv: -kv[1])[:8]:
            if v > 1e-12:
                print(f"    {k:<28} max difference {v:.4g}")
    if not diverged:
        print("\n  identical. The live path is the training path.")

    sl = evaluate.score("live", labels, live_p)
    st = evaluate.score("train", labels, train_p)
    print("\n" + "=" * 66)
    print(f"ACCURACY ON THE SAME {n:,} MATCHES")
    print("=" * 66)
    print(f"  {'path':<10}{'logloss':>10}{'auc':>8}{'acc':>9}")
    for name, sc in (("live", sl), ("training", st)):
        print(f"  {name:<10}{sc.log_loss:>10.4f}{sc.auc:>8.3f}"
              f"{sc.accuracy * 100:>8.1f}%")
    return 0


# ======================================================== bracketing replay

class LagModel:
    """One-match tier and level lag, drawn from consecutive stored pairs.

    Pairs are the same player's matches started at most P_GAP apart, so the
    earlier one is almost certainly the match immediately before. Drawn jointly
    (Δtier, Δlevel), conditioned on the later match's tier (unranked pooled),
    from the TRAINING slice only.
    """

    def __init__(self, conn, lo: int, hi: int):
        assert hi <= DEVELOPMENT_END
        df = pd.read_sql_query(
            "SELECT puuid, started_at, tier, account_level FROM match_players "
            "WHERE started_at >= ? AND started_at < ?", conn, params=(lo, hi))
        df = df.sort_values(["puuid", "started_at"]).reset_index(drop=True)
        g = df.groupby("puuid", sort=False)
        for c in ("started_at", "tier", "account_level"):
            df[f"prev_{c}"] = g[c].shift(1)
        gap = df["started_at"] - df["prev_started_at"]
        cons = df[(gap > 0) & (gap <= P_GAP)]
        dt = (cons["tier"].fillna(0) - cons["prev_tier"].fillna(0)).to_numpy()
        dl = (cons["account_level"].fillna(0)
              - cons["prev_account_level"].fillna(0)).to_numpy()
        keys = cons["tier"].fillna(0).astype(int).to_numpy()
        keys = np.where(keys > 2, keys, 0)
        self.pool = np.column_stack([dt, dl]) if len(cons) else np.zeros((1, 2))
        self.by_tier = {int(k): self.pool[keys == k] for k in np.unique(keys)}
        self.n_pairs = int(len(cons))

    def draw(self, rng, tier) -> tuple[float, float]:
        key = int(tier or 0)
        key = key if key > 2 else 0
        arr = self.by_tier.get(key)
        if arr is None or len(arr) < 30:
            arr = self.pool
        dt, dl = arr[rng.integers(len(arr))]
        return float(dt), float(dl)


def slot_inputs(conn, roster: list[dict], as_of: int) -> list[dict]:
    """Per slot: the target row's values and what the store held before."""
    out = []
    for r in roster:
        last = conn.execute(
            "SELECT tier, account_level, started_at FROM match_players "
            "WHERE puuid = ? AND started_at < ? ORDER BY started_at DESC LIMIT 1",
            (r["puuid"], as_of)).fetchone()
        depth = len(temporal.player_history(conn, r["puuid"], as_of, limit=THIN))
        out.append({
            "puuid": r["puuid"], "team": r["team"], "agent": r["agent"],
            "tier": r["tier"], "level": r["account_level"], "party": r["party_id"],
            "l_tier": last["tier"] if last else None,
            "l_level": last["account_level"] if last else None,
            "gap": (as_of - last["started_at"]) if last else None,
            "depth": depth,
        })
    return out


def _keeps_stored(sl: dict) -> bool:
    """True when the live path would read this slot's stored row as it is:
    the resolver would not refetch it (fresh and deep enough), or the stored
    row already is the previous match."""
    if sl["gap"] is None:
        return False
    return (sl["gap"] <= STALE and sl["depth"] >= THIN) or sl["gap"] <= P_GAP


def mode_rows(mode: str, slots: list[dict], own_team: str, lag: LagModel | None,
              rng) -> list[dict]:
    """Roster rows (`team`, `tier`, `account_level`) the live path would hold
    in `mode`, before any fallback. Party is None for everyone, as live."""
    out = []
    for sl in slots:
        stored = (sl["l_tier"], sl["l_level"])
        fetched = mode == "all-fetched" or (mode == "enemy-miss"
                                            and sl["team"] == own_team)
        if mode == "no-fetch" or not fetched or _keeps_stored(sl):
            t, lv = stored
        else:
            dt, dl = lag.draw(rng, sl["tier"])
            t = None if sl["tier"] is None else max(0, int(sl["tier"] - dt))
            lv = None if sl["level"] is None else max(1, int(sl["level"] - dl))
        out.append({"puuid": sl["puuid"], "team": sl["team"], "tier": t,
                    "account_level": lv, "party_id": None})
    return out


def affected_values(slots: list[dict], rows: list[dict], roles) -> dict:
    """The eight tier / level / party difference columns, via team.build."""
    side = {}
    for team in TEAMS:
        feats, agents, parties = [], [], []
        for sl, r in zip(slots, rows):
            if sl["team"] != team:
                continue
            feats.append(PlayerFeatures(puuid=sl["puuid"], values={
                "tier": float(r["tier"] or 0),
                "account_level": float(r["account_level"] or 0)}))
            agents.append(sl["agent"])
            parties.append(r.get("party_id"))
        side[team] = tf.build(feats, agents, parties, roles)
    return {f"d_{c}": side[TEAMS[0]][c] - side[TEAMS[1]][c] for c in AFFECTED}


def target_rows(slots: list[dict]) -> list[dict]:
    return [{"puuid": s["puuid"], "team": s["team"], "tier": s["tier"],
             "account_level": s["level"], "party_id": s["party"]} for s in slots]


def match_losses(y, p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), evaluate.EPS, 1 - evaluate.EPS)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def population(conn, bundle, b, matrix: str | None, min_coverage: int,
               limit: int | None):
    """(match rows, training-path frame over bundle columns + DCOLS, labels)."""
    lo, hi = b.train_end, b.val_end
    assert hi <= DEVELOPMENT_END
    if matrix:
        df, _ = fb.read_matrix(matrix, expect=fb.expect_for_bundle(bundle))
        df = df[(df["started_at"] >= lo) & (df["started_at"] < hi)]
        df = df.sort_values("started_at").drop_duplicates("match_id", keep="first")
        df = df.reset_index(drop=True)
        if limit:
            df = df.iloc[:limit].reset_index(drop=True)
        mrows = {r["match_id"]: r for r in conn.execute(
            "SELECT m.* FROM matches m WHERE m.started_at >= ? AND m.started_at < ?",
            (lo, hi))}
        matches = [mrows[mid] for mid in df["match_id"]]
        cols = list(dict.fromkeys(list(bundle["columns"]) + DCOLS))
        base = df.reindex(columns=cols, fill_value=0.0).astype(float)
        y = df["target"].astype(int).to_numpy()
    else:
        cand = conn.execute(
            "SELECT m.* FROM matches m WHERE m.started_at >= ? AND m.started_at < ? "
            f"AND {split.TARGET_SQL} ORDER BY m.started_at", (lo, hi)).fetchall()
        matches, recs, y = [], [], []
        for m in cand:
            roster = [dict(r) for r in temporal.match_roster(conn, m["match_id"])]
            if len(roster) != 10:
                continue
            mf = fb.build_match(conn, {**dict(m), "winner": None}, roster,
                                bundle["norms"], bundle["prior_rate"],
                                bundle["roles"], require_outcome=False)
            if mf is None or mf.coverage < min_coverage:
                continue
            matches.append(m)
            recs.append(mf.values)
            y.append(int(m["winner"] == fb.TEAM_A))
            if limit and len(matches) >= limit:
                break
        cols = list(dict.fromkeys(list(bundle["columns"]) + DCOLS))
        base = pd.DataFrame([{c: r.get(c, 0.0) for c in cols} for r in recs],
                            columns=cols).astype(float)
        y = np.asarray(y, int)
    started = np.asarray([m["started_at"] for m in matches], np.int64)
    if len(started):
        assert_development(started, "backtest_live replay match")
        assert int(started.max()) < DEVELOPMENT_END
        assert int(started.min()) >= lo and int(started.max()) < hi
    return matches, base, y, started


def replay(conn, bundle: dict, b, *, matrix: str | None = None,
           modes=MODES, draws: int = 5, seed: int = 7, check: int = 200,
           min_coverage: int | None = None, limit: int | None = None,
           log=print) -> dict:
    """The bracketing replay. Returns per-match losses and the summary."""
    t0 = time.time()
    if min_coverage is None:
        min_coverage = int(bundle.get("min_coverage") or 0)
    matches, base, y, started = population(conn, bundle, b, matrix,
                                           min_coverage, limit)
    n = len(matches)
    log(f"{n:,} validation matches in [{b.train_end}, {b.val_end}) "
        f"({'matrix ' + str(matrix) if matrix else 'built with build_match'})")
    if n == 0:
        return {"n": 0}
    lag = None
    if any(m != "no-fetch" for m in modes):
        lag = LagModel(conn, max(0, b.train_end - LAG_WINDOW), b.train_end)
        log(f"lag model: {lag.n_pairs:,} consecutive training-slice pairs")
    roles = bundle["roles"]
    k_of = {m: (1 if m == "no-fetch" else draws) for m in modes}
    rngs = {(m, k): np.random.default_rng(1000 + k)
            for m in modes for k in range(k_of[m])}
    own_rng = random.Random(seed)
    swap = {(m, fbk, k): np.zeros((n, len(DCOLS)))
            for m in modes for fbk in (False, True) for k in range(k_of[m])}
    meta = []
    t_err = 0.0
    base_d = base[DCOLS].to_numpy()
    for i, m in enumerate(matches):
        roster = [dict(r) for r in temporal.match_roster(conn, m["match_id"])]
        slots = slot_inputs(conn, roster, m["started_at"])
        own_team = slots[own_rng.randrange(len(slots))]["team"]
        tv = affected_values(slots, target_rows(slots), roles)
        t_err = max(t_err, float(np.max(np.abs(
            np.array([tv[c] for c in DCOLS]) - base_d[i]))))
        for mode in modes:
            for k in range(k_of[mode]):
                raw = mode_rows(mode, slots, own_team, lag, rngs[(mode, k)])
                for fbk in (False, True):
                    rows = LP.lobby_fallback(raw) if fbk else raw
                    vals = affected_values(slots, rows, roles)
                    swap[(mode, fbk, k)][i] = [vals[c] for c in DCOLS]
        meta.append({"n_known": sum(s["gap"] is not None for s in slots),
                     "n_unknown_tier": sum(s["l_tier"] is None for s in slots)})
        if (i + 1) % 5000 == 0:
            log(f"  {i + 1:,} / {n:,} matches ({time.time() - t0:.0f}s)")
    log(f"known-answer 1: target values rebuild the training row's affected "
        f"columns, max |diff| {t_err:.3g}")
    if t_err > 1e-9:
        raise SystemExit("known-answer 1 failed: the swap would not be the "
                         "training path; refusing to report")
    checks = {"target_rebuild_max_diff": t_err}

    def probs_for(d_block):
        X = base.copy()
        X[DCOLS] = d_block
        return serving.probabilities(bundle, X)

    # known-answer 2: the real live code equals the swapped no-fetch row
    # Against a training row built now with build_match (not the matrix row,
    # which was built from the database as it was then), so this checks the
    # swap itself; the matrix's own drift is reported separately.
    if "no-fetch" in modes and check:
        cols = list(base.columns)
        built = []
        for m in matches[:check]:
            roster = [dict(r) for r in temporal.match_roster(conn, m["match_id"])]
            mf = fb.build_match(conn, {**dict(m), "winner": None}, roster,
                                bundle["norms"], bundle["prior_rate"],
                                bundle["roles"], require_outcome=False)
            built.append({c: mf.values.get(c, 0.0) for c in cols})
        built = pd.DataFrame(built, columns=cols).astype(float)
        drift = float(np.max(np.abs(serving.probabilities(bundle, built)
                                    - serving.probabilities(bundle, base.iloc[:check]))))
        worst = 0.0
        for fbk in (False, True):
            X = built.copy()
            X[DCOLS] = swap[("no-fetch", fbk, 0)][:check]
            p_sw = serving.probabilities(bundle, X)
            for i, m in enumerate(matches[:check]):
                roster = [dict(r) for r in temporal.match_roster(conn, m["match_id"])]
                pr = LP.predict(conn, as_live(roster, m["map"]), bundle,
                                Resolution(known={r["puuid"] for r in roster}),
                                roster[0]["puuid"], as_of=m["started_at"],
                                fallback=fbk)
                worst = max(worst, abs(pr.win_probability - p_sw[i]))
        log(f"known-answer 2: real LP.predict vs swapped no-fetch row, fallback "
            f"off and on, {min(check, n)} matches: max |dp| {worst:.3g}")
        log(f"  (training row rebuilt now vs the population's row, max |dp| "
            f"{drift:.3g}: database or code drift since the matrix was built)")
        checks.update(live_vs_swap_max_dp=worst, rebuilt_vs_population_max_dp=drift)
        if worst > AGREEMENT_TOLERANCE:
            raise SystemExit("known-answer 2 failed: the swapped rows are not "
                             "what the live code computes; refusing to report")

    gate = _gate()
    window = (b.train_end, b.val_end)
    loss_t = match_losses(y, serving.probabilities(bundle, base))
    out = {"n": n, "days": int(np.unique(started // evaluate.DAY).size),
           "model": bundle["best"], "n_columns": len(bundle["columns"]),
           "train_log_loss": float(loss_t.mean()),
           "fallback_min_same_team": LP.FALLBACK_MIN_SAME_TEAM,
           "draws": draws, "check_matches": min(check, n),
           "known_answer": checks, "modes": {}}
    per_match = {"started_at": started, "y": y, "ll|train": loss_t,
                 **{c: np.array([r[c] for r in meta]) for c in meta[0]}}

    def summarise(d):
        _, c = gate.paired_decision(d, started, window=window)
        return {"diff": c["gain"], "se_match": float(np.std(d, ddof=1) / np.sqrt(len(d)))
                if len(d) > 1 else float("nan"),
                "se_day": c["se_day"], "se_block": c["se_block"], "se": c["se"],
                "n_days": c["n_days"]}

    for mode in modes:
        res = {}
        losses = {}
        for fbk in (False, True):
            ll = np.mean([match_losses(y, probs_for(swap[(mode, fbk, k)]))
                          for k in range(k_of[mode])], axis=0)
            losses[fbk] = ll
            per_match[f"ll|{mode}|{'on' if fbk else 'off'}"] = ll
            res["on" if fbk else "off"] = {"log_loss": float(ll.mean()),
                                           **summarise(ll - loss_t)}
        res["on_minus_off"] = summarise(losses[True] - losses[False])
        known = per_match["n_known"]
        dose = {}
        for lo_, hi_ in ((0, 4), (5, 6), (7, 8), (9, 9), (10, 10)):
            msk = (known >= lo_) & (known <= hi_)
            if msk.sum() > 1:
                dose[f"{lo_}-{hi_}"] = {
                    "n": int(msk.sum()),
                    **{f: {"diff": float((losses[v] - loss_t)[msk].mean()),
                           "se_match": float((losses[v] - loss_t)[msk].std(ddof=1)
                                             / np.sqrt(msk.sum()))}
                       for f, v in (("off", False), ("on", True))}}
        res["dose_by_known_slots"] = dose
        out["modes"][mode] = res
    out["seconds"] = round(time.time() - t0, 1)
    return {"summary": out, "per_match": pd.DataFrame(per_match)}


def print_summary(s: dict, log=print) -> None:
    log(f"\ntraining path log loss {s['train_log_loss']:.4f} on {s['n']:,} matches "
        f"over {s['days']} days ({s['model']}, {s['n_columns']} columns)")
    log("paired difference, live minus training (positive = live worse):")
    log(f"  {'mode':<12}{'fallback':<9}{'logloss':>9}{'diff':>10}{'se_match':>10}"
        f"{'se_day':>9}{'se_blk':>9}")
    for mode, r in s["modes"].items():
        for f in ("off", "on"):
            x = r[f]
            log(f"  {mode:<12}{f:<9}{x['log_loss']:>9.4f}{x['diff']:>+10.4f}"
                f"{x['se_match']:>10.4f}{x['se_day']:>9.4f}{x['se_block']:>9.4f}")
        x = r["on_minus_off"]
        log(f"  {mode:<12}{'on-off':<9}{'':>9}{x['diff']:>+10.4f}"
            f"{x['se_match']:>10.4f}{x['se_day']:>9.4f}{x['se_block']:>9.4f}")
    log("dose-response, diff vs training +- match SE, by slots with any prior row:")
    for mode, r in s["modes"].items():
        for f in ("off", "on"):
            parts = [f"{k}: {v[f]['diff']:+.4f}+-{v[f]['se_match']:.4f} (n={v['n']})"
                     for k, v in r["dose_by_known_slots"].items()]
            log(f"  {mode:<12}{f:<4} " + " | ".join(parts))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="backtest_live")
    ap.add_argument("--model", required=True,
                    help="model bundle to replay (models/model.joblib is the "
                         "shipped one)")
    ap.add_argument("--matches", type=int, default=500)
    ap.add_argument("--period", choices=("val", "test"), default="test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fallback", choices=("off", "on", "setting"),
                    default="setting",
                    help="never-seen-player fallback for the agreement run "
                         "(default: predict.LOBBY_FALLBACK)")
    ap.add_argument("--replay", action="store_true",
                    help="the bracketing replay on the validation period")
    ap.add_argument("--matrix", help="training-path rows from this matrix")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--check", type=int, default=200)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--min-coverage", type=int)
    ap.add_argument("--out", help="directory for summary.json and per_match.parquet")
    args = ap.parse_args(argv)

    s = config.load(require_key=False)
    conn = open_development(s.database_path)
    b = split.compute(conn)
    bundle = joblib.load(args.model)
    print(f"model: {args.model}: {bundle['best']}, {len(bundle['columns'])} "
          f"features, norms {bundle.get('norms_as_of')}")

    if not args.replay:
        fallback = {"off": False, "on": True, "setting": None}[args.fallback]
        return agreement(conn, bundle, b, args, fallback)

    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
    bad = [m for m in modes if m not in MODES]
    if bad:
        ap.error(f"unknown mode(s) {bad}; choose from {MODES}")
    lines = []

    def log(*a):
        line = " ".join(str(x) for x in a)
        print(line, flush=True)
        lines.append(line)

    r = replay(conn, bundle, b, matrix=args.matrix, modes=modes,
               draws=args.draws, seed=7, check=args.check,
               min_coverage=args.min_coverage, limit=args.limit, log=log)
    if not r.get("summary"):
        print("no matches could be replayed")
        return 1
    r["summary"]["bundle"] = str(args.model)
    r["summary"]["matrix"] = args.matrix
    print_summary(r["summary"], log)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(r["summary"], indent=1))
        r["per_match"].to_parquet(out / "per_match.parquet", index=False)
        (out / "replay.log").write_text("\n".join(lines) + "\n")
        print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
