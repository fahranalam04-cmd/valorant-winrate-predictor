"""The old score against the per-role one, on the same teams.

    python tools/compare_role_score.py [--teams 1500] [--index PATH]

Both scores are measured on identical test-period teams, against an identical
definition of "played best" -- the ten-part match rating from rating/rating.py.
Anything else would be comparing two measurements rather than two scores.

The success criteria are fixed in docs/SCORE-SPEC.md, written down before the
per-role score existed so they could not be adjusted afterwards:

  1. overall top-1 must not fall by more than one standard error
  2. Initiator and Controller rho must rise from +0.129 and +0.172
  3. per-role numbers are reported whether or not they are flattering

This tool prints the verdict against those criteria and does not soften it.
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, ".")

from valwr import config
from valwr.model import split
from valwr.model.holdout import DEVELOPMENT_END
from valwr.rating import potential as P
from valwr.rating import role_score as R
from valwr.rating import roleindex, roles
from valwr.rating.normalize import build_norms
from valwr.rating.rating import rate_performance
from valwr.model.holdout import open_development

ROOT = Path(__file__).resolve().parent.parent
TEAM_SIZE = 5

# The baseline this has to beat, from the run recorded in the spec.
BASELINE_RHO = {"Duelist": 0.191, "Sentinel": 0.171,
                "Controller": 0.172, "Initiator": 0.129}


def _harness():
    """`top1`, `spearman` and `role_breakdown` from the validation tool.

    Imported by path rather than duplicated: two copies of a metric drift, and
    the whole point here is that both scores are measured the same way.
    """
    spec = importlib.util.spec_from_file_location(
        "validate_potential", ROOT / "tools" / "validate_potential.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bootstrap(teams, boot: int, seed: int) -> None:
    """Paired standard errors for every comparison the criteria make."""
    import numpy as np
    from scipy.stats import spearmanr

    if boot <= 0:
        return
    rng = np.random.default_rng(seed)
    n = len(teams)
    best = np.array([[p["actual"] for p in t] for t in teams])
    hit_old = np.array([abs(t[max(range(5), key=lambda i: t[i]["raw"])]["actual"]
                            - best[k].max()) < 1e-12 for k, t in enumerate(teams)])
    hit_new = np.array([abs(t[max(range(5), key=lambda i: t[i]["new_raw"])]["actual"]
                            - best[k].max()) < 1e-12 for k, t in enumerate(teams)])
    draws = rng.integers(0, n, size=(boot, n))
    gap = (hit_new[draws].mean(axis=1) - hit_old[draws].mean(axis=1)) * 100
    d = (hit_new.mean() - hit_old.mean()) * 100

    print("\n" + "=" * 68)
    print(f"IS THE GAP BIGGER THAN THE NOISE?   (paired bootstrap, {boot} draws)")
    print("=" * 68)
    print(f"  top-1, per-role minus old: {d:+.1f} points +/- {gap.std():.1f}"
          f"  ({abs(d) / gap.std():.1f} SE)")
    print(f"  {'role':<12}{'rho new':>9}{'new - old':>11}{'SE':>7}"
          f"{'gap/SE':>8}{'new - 0.200':>13}{'SE':>7}")
    print("  " + "-" * 65)
    for role in ("Duelist", "Sentinel", "Controller", "Initiator"):
        # Each player tagged with their team, so a draw of teams carries its
        # players with it: teammates share a match and are not independent.
        rows = [(k, p["raw"], p["new"], p["actual"])
                for k, t in enumerate(teams) for p in t if p["role"] == role]
        if len(rows) < 50:
            continue
        team_of = np.array([r[0] for r in rows])
        old = np.array([r[1] for r in rows])
        new = np.array([r[2] for r in rows])
        act = np.array([r[3] for r in rows])
        by_team = [np.flatnonzero(team_of == k) for k in range(n)]
        rho_old = spearmanr(old, act)[0]
        rho_new = spearmanr(new, act)[0]
        diffs, news = [], []
        for draw in draws[: min(boot, 400)]:
            idx = np.concatenate([by_team[k] for k in draw])
            a = spearmanr(old[idx], act[idx])[0]
            b = spearmanr(new[idx], act[idx])[0]
            diffs.append(b - a)
            news.append(b)
        se_d, se_n = np.std(diffs), np.std(news)
        print(f"  {role:<12}{rho_new:>+9.3f}{rho_new - rho_old:>+11.3f}"
              f"{se_d:>7.3f}{(rho_new - rho_old) / se_d:>+8.1f}"
              f"{rho_new - 0.2:>+13.3f}{se_n:>7.3f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="compare_role_score")
    ap.add_argument("--teams", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--boot", type=int, default=400,
                    help="paired bootstrap draws for the error bars; 0 skips")
    ap.add_argument("--index", default=str(roleindex.index_path()),
                    help="which role index to measure (default: the shipped one)")
    ap.add_argument("--write-index", action="store_true",
                    help="record the measured top-1 rate into the index, so "
                         "the live view quotes the score it is actually using")
    args = ap.parse_args(argv)

    h = _harness()
    s = config.load(require_key=False)
    conn = open_development(s.database_path)
    b = split.compute(conn)
    norms = build_norms(conn, b.train_end)
    old = P.PerfIndex.load()
    index_path = Path(args.index)
    if not index_path.exists():
        print(f"no {index_path}; run tools/build_role_index.py first")
        return 1
    new = roleindex.RoleIndex.load(index_path)
    roles_by_agent = R.roles_by_agent(conn)
    print(f"old index: {old.n:,} samples   new index: {new.n:,} samples")
    print(f"evaluating on the TEST period (after {b.val_end})\n")

    rows = conn.execute(
        "SELECT * FROM match_players WHERE started_at >= ? AND started_at < ? "
        "AND rounds_played > 0", (b.val_end, DEVELOPMENT_END)).fetchall()
    by_team = defaultdict(list)
    for r in rows:
        by_team[(r["match_id"], r["team"])].append(dict(r))
    full = [v for v in by_team.values() if len(v) == TEAM_SIZE]
    rng = random.Random(args.seed)
    rng.shuffle(full)

    started = time.time()
    teams = []
    for squad in full:
        as_of = squad[0]["started_at"]
        scored = []
        for row in squad:
            role = roles_by_agent.get(row["agent"])
            comp_old = P.measure(conn, row["puuid"], as_of, row["map"], norms)
            comp_new = R.measure(conn, row["puuid"], as_of, row["map"], role,
                                 roles_by_agent,
                                 role_means=new.role_means.get(role or "?"),
                                 agent=row["agent"])
            actual = rate_performance(row, norms)
            if comp_old is None or comp_new is None or actual is None:
                break
            raw_new = new.composite(comp_new, roles.weights_for(role, row["agent"]))
            if raw_new is None:
                break
            # The PERCENTILE, not the raw composite. Each role has its own
            # mapping, so raw composites are not comparable across a mixed
            # team -- and the team ranking is the whole measurement. The old
            # score is unaffected either way: one monotone mapping for
            # everybody means ranking by raw and by percentile agree.
            scored.append({"raw": old.composite(comp_old),
                           "new": new.percentile(raw_new, role),
                           "new_raw": raw_new,
                           "acs": comp_old.acs, "actual": actual.value,
                           "role": role or "?"})
        if len(scored) == TEAM_SIZE:
            teams.append(scored)
        if len(teams) >= args.teams:
            break
    if len(teams) < 100:
        print(f"only {len(teams)} fully-known teams; not enough to measure")
        return 1

    flat = [p for t in teams for p in t]
    n = len(teams)
    se = (0.2 * 0.8 / n) ** 0.5 * 100
    print(f"{n:,} teams / {len(flat):,} players ({time.time() - started:.0f}s)\n")

    print("=" * 68)
    print("PICKING THE BEST PLAYER OUT OF FIVE   (chance = 20.0%)")
    print("=" * 68)
    rng2 = random.Random(args.seed + 1)
    results = {}
    for label, key in (("the old score", lambda p: p["raw"]),
                       # As shipped: the lobby is ordered by the cross-role
                       # figure, and the within-role percentile is what the
                       # page displays beside each name.
                       ("the per-role score", lambda p: p["new_raw"]),
                       ("  ...ordered by the percentile", lambda p: p["new"]),
                       ("career ACS alone", lambda p: p["acs"]),
                       ("shuffled (control)", lambda p: rng2.random())):
        acc, _ = h.top1(teams, key)
        results[label] = acc
        print(f"  {label:<24}{acc * 100:>7.1f}%{(acc - 0.2) * 100:>+9.1f} vs chance")
    print(f"\n  standard error on {n:,} teams: +/-{se:.1f} points")

    print("\n" + "=" * 68)
    print("BY ROLE")
    print("=" * 68)
    print(f"  {'role':<12}{'rho old':>9}{'rho new':>9}{'change':>9}"
          f"{'named old':>11}{'named new':>11}")
    print("  " + "-" * 62)
    old_rows = {r["role"]: r for r in h.role_breakdown(teams, flat)}
    new_rows = {r["role"]: r
                for r in h.role_breakdown(teams, flat, key=lambda p: p["new"])}

    verdicts = []
    for role in ("Duelist", "Sentinel", "Controller", "Initiator"):
        a, c = old_rows.get(role), new_rows.get(role)
        if not a or not c:
            continue
        print(f"  {role:<12}{a['rho']:>+9.3f}{c['rho']:>+9.3f}"
              f"{c['rho'] - a['rho']:>+9.3f}"
              f"{a['recall'] * 100:>10.1f}%{c['recall'] * 100:>10.1f}%")
        verdicts.append((role, a["rho"], c["rho"]))

    print("\n" + "=" * 68)
    print("AGAINST THE CRITERIA WRITTEN DOWN BEFOREHAND")
    print("=" * 68)
    drop = (results["the old score"] - results["the per-role score"]) * 100
    ok_overall = drop <= se
    print(f"  1. overall top-1 within one standard error: "
          f"{'PASS' if ok_overall else 'FAIL'}"
          f"  ({results['the old score'] * 100:.1f}% -> "
          f"{results['the per-role score'] * 100:.1f}%, "
          f"tolerance {se:.1f})")
    for role in ("Initiator", "Controller"):
        row = next(((a, c) for r, a, c in verdicts if r == role), None)
        if row is None:
            continue
        was, got = row
        # Against this run's own old-score figure, not the one recorded in the
        # spec. The recorded number came from a different sample of teams --
        # this tool keeps only teams where BOTH scores can be computed -- so
        # comparing across the two would read sampling noise as progress.
        print(f"  2. {role} rho improves and clears +0.200: "
              f"{'PASS' if got > 0.2 and got > was else 'FAIL'}  "
              f"(old {was:+.3f} -> new {got:+.3f} on these teams; "
              f"{BASELINE_RHO[role]:+.3f} recorded on the spec's sample)")
    print("  3. per-role numbers reported above, flattering or not.")

    # The criteria above say pass or fail; they do not say whether a gap of
    # 0.02 in rho is larger than the sampling noise on 3,000 teams. This does,
    # without changing a single verdict: the same teams resampled with
    # replacement, both scores measured on each draw, so the error is on the
    # difference itself.
    _bootstrap(teams, args.boot, args.seed)

    if args.write_index:
        import dataclasses
        updated = dataclasses.replace(
            new, top1_rate=round(results["the per-role score"], 4))
        index_path.write_text(updated.to_json(), encoding="utf-8")
        print(f"\n  wrote top1_rate={updated.top1_rate:.4f} to {index_path}")
        print("  The live view quotes this, so it now states the accuracy"
              " of the score it is actually showing, not the old one's.")

    worse = [r for r, a, c in verdicts if c < a - 0.01]
    if worse:
        print(f"\n  Worse than the old score for: {', '.join(worse)}. That is a"
              "\n  result, not a rounding error -- read it before shipping.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
