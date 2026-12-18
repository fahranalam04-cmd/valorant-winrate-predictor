"""Prove a ledger guard guards: remove the fix, watch the guard fail, restore.

    python tools/mutate_ledger.py              # run every mutation, print results
    python tools/mutate_ledger.py B1 H3        # just these
    python tools/mutate_ledger.py --record     # also write results to the ledger
    python tools/mutate_ledger.py --dry-run    # check each snippet is present

A guard that stays green with its fix removed is not guarding anything, and
the ledger would say "guarded" anyway. Each entry below names one source edit
that undoes (or disables) the recorded fix and the ledger guard that should
catch it.

**Never in the working tree.** The repository (tracked and untracked files,
not ignored ones -- so never .env) is copied to a fresh temporary directory
outside it, and every mutation is applied and tested there; the copy is
deleted at the end. A mutant cannot be left behind in your checkout, whatever
crashes. Pointing --tree at the working tree, or anywhere inside it, is
refused. Before the mutations, the copy is checked: `valwr` must import from
the copy (not the editable install's checkout), and each guard must pass
UNmutated there -- a red only counts against a green control.

The outcome is printed. With --record it is also written to
reports/failure_ledger.json as `mutation_verified` (true only if the guard
FAILED, not if it errored on collection or skipped) and `mutation` (what was
removed), and docs/FAILURES.md is regenerated -- the one write to the working
tree, and only when asked for.

Runs one guard at a time, never in parallel. Uses fixtures only, like the
suite: no mutation touches the real database.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# id -> (file, exact text, replacement, what the mutation removes)
MUTATIONS: dict[str, tuple[str, str, str, str]] = {
    "B1": ("valwr/model/train.py",
           "winner_name, eligible = choose_model(shippable, se)",
           "winner_name, eligible = choose_model([r for r in results if r.name in "
           "{x.name for x in shippable}], se)",
           "selection handed the test-slice scores"),
    "B2": ("valwr/model/split.py",
           "m.winner IN ('Blue','Red') AND m.mode = 'competitive' ",
           "m.winner IN ('Blue','Red') ",
           "competitive-only filter dropped from TARGET_SQL"),
    "B3a": ("valwr/model/train.py",
            'return shuf["sigmas_from_chance"] < 3.0 and shuf["draws_over_threshold"] == 0',
            "return True",
            "shuffled-target check always reported clean"),
    "B3b": ("valwr/model/train.py",
            "            if r.auc > LEAK_CEILING_AUC:",
            "            if r.auc > 1.0:",
            "AUC ceiling comparison disabled"),
    "B4": ("valwr/features/build.py",
           "    off = {k: (meta.get(k), expect.get(k)) for k in MATRIX_IDENTITY\n"
           "           if meta.get(k) != expect.get(k)}",
           "    off = {}",
           "matrix identity comparison removed"),
    "G4": ("valwr/features/build.py",
           '"target_version", "min_coverage")',
           '"target_version")',
           "min_coverage removed from the matrix identity"),
    "B5b": ("valwr/model/train.py",
            "    missing = reference.agents_without_role(conn)\n    if missing:",
            "    missing = reference.agents_without_role(conn)\n    if False:",
            "no-role agent refusal disabled"),
    "B6": ("tools/experiments.py",
           "    if len(t) and int(t.max()) >= val_end:",
           "    if False:",
           "validation-row assertion disabled"),
    "H1": ("valwr/features/build.py",
           'f"SELECT m.* FROM matches m WHERE {TARGET_SQL} AND m.started_at < ? "',
           'f"SELECT m.* FROM matches m WHERE {TARGET_SQL} AND m.started_at < ? + 1e12 "',
           "build_all's development bound lifted"),
    "H2": ("valwr/model/split.py",
           '"AND m.started_at < ?", (DEVELOPMENT_END,)).fetchone()[0]',
           '"AND m.started_at < ? + 1e12", (DEVELOPMENT_END,)).fetchone()[0]',
           "split.compute's development bound lifted"),
    "H3": ("valwr/model/holdout.py",
           '"{t}.match_id AND m.started_at < " + str(DEVELOPMENT_END) + ")")',
           '"{t}.match_id)")',
           "child tables no longer filtered to development matches"),
    "H9": ("tools/score_holdout.py",
           "        out[why] = out.get(why, 0) + 1",
           "        pass",
           "dropped frozen ids no longer counted"),
    "H10": ("valwr/model/holdout.py",
            "            if arg1 in _DENIED:",
            '            if db == "main" and arg1 in _DENIED:',
            "denied tables readable when SQLite names no database (count(*))"),
    "H11": ("valwr/model/holdout.py",
            '    "match_players": ("SELECT * FROM main.match_players mp WHERE "\n'
            '                      + _PARENT_DEV.format(t="mp")),',
            '    "match_players": ("SELECT * FROM main.match_players mp WHERE "\n'
            '                      "mp.started_at < " + str(DEVELOPMENT_END)),',
            "match_players filtered by its own timestamp again"),
    "H12": ("tools/experiments.py",
            "from valwr.model.holdout import open_development\n",
            "from valwr.model.holdout import open_development, open_serving\n",
            "analysis code importing the unrestricted connection"),
    "S1": ("valwr/model/split.py",
           "    return Boundaries(train_end=TRAIN_END, val_end=VAL_END, n_matches=n,",
           "    return Boundaries(train_end=TRAIN_END - n, val_end=VAL_END, n_matches=n,",
           "split boundaries derived from the data again"),
    "G5": ("valwr/model/evaluate.py",
           "    both = [s for s in (se_day, se_block) if np.isfinite(s)]",
           "    both = [s for s in (se_day,) if np.isfinite(s)]",
           "the 7-day block SE dropped from the gate"),
    "G6": ("tools/gate.py",
           "          and positive >= MIN_QUARTERS_POSITIVE)",
           "          )",
           "the quarters requirement removed"),
    "G7": ("tools/gate.py",
           "    drop_c, drop_i = len(va) - len(both), len(inc_va) - len(both)",
           "    drop_c, drop_i = 0, 0",
           "dropped validation ids no longer reported"),
    "G8": ("tools/gate.py",
           '    with open(ledger, "a", encoding="utf-8") as f:',
           '    with open(ledger.with_suffix(".lost"), "a", encoding="utf-8") as f:',
           "gate runs no longer reach the ledger"),
    "T1": ("valwr/model/train.py",
           "        if err < MIRROR_TOLERANCE or r.name in MIRROR_EXEMPT:",
           "        if True:",
           "train's selection ignores the mirror rule"),
    "L1": ("test/test_failure_ledger.py",
           '        if f["status"] in ("guarded", "partial") and got != "passed":',
           "        if False:",
           "guarded-but-red entries no longer caught"),
    "H4": ("tools/improve.py",
           "    conn = open_development(s.database_path)\n",
           "    conn = __import__('valwr.store.schema').store.schema.connect(s.database_path)\n",
           "improve.py opening the database directly"),
    "H6": ("valwr/model/holdout.py",
           "    if ids_digest(ids) != CONFIRMATION_IDS_SHA256:",
           "    if False:",
           "frozen confirmation list no longer checked against its hash"),
    "H7": ("tools/score_holdout.py",
           "    except Exception as e:\n        holdout.append_result(look, {",
           "    except ZeroDivisionError as e:\n        raise\n        holdout.append_result(look, {",
           "exception path no longer ledgered"),
    "H8": ("tools/score_holdout.py",
           "    if not real_ledger and db_path.resolve() == s.database_path.resolve():",
           "    if False:",
           "configured-database ledger check removed"),
    "G1": ("tools/gate.py",
           '    exempt = MIRROR_EXEMPT.get(cand["best"])',
           '    exempt = cand.get("mirror_exempt")',
           "mirror exemption read from the candidate again"),
    "G2": ("valwr/model/train.py",
           'VALIDATION_FITTED = frozenset({"gbm", "margin_link"})',
           'VALIDATION_FITTED = frozenset({"gbm"})',
           "the margin link no longer listed as validation-fitted"),
    "G3": ("tools/gate.py",
           "    if isinstance(owner, FittedBaseline):",
           "    if False:",
           "baseline learner not refitted by the shuffle check"),
    "F16": ("valwr/model/train.py",
            "    method = min(CALIBRATION_METHODS, key=lambda m: oof[m])",
            '    method = "isotonic"',
            "calibration hard-wired to isotonic"),
    "F19": ("valwr/features/build.py",
            "    norms = build_norms(conn, norms_as_of)",
            "    norms = build_norms(conn, norms_as_of + 10 ** 7)",
            "norms fitted past the training cutoff"),
    "F44": ("valwr/dash/server.py",
            'STATIC / "index.html", headers={\n            "Cache-Control": "no-store, max-age=0",',
            'STATIC / "index.html", headers={\n            "Cache-Control": "max-age=3600",',
            "dashboard page cacheable again"),
    "D2": ("tools/audit.py",
           "    if not isinstance(blob, dict):\n        return False",
           "    return False",
           "empty-report detection disabled"),
    "H13": ("valwr/model/holdout.py",
            "        _refuse_cte(sql)\n        return super().execute(sql, *args, **kwargs)",
            "        return super().execute(sql, *args, **kwargs)",
            "the CTE refusal dropped from cursor.execute"),
    "H14": ("valwr/model/holdout.py",
            '    blobopen = _unavailable("blobopen")\n',
            "    # blobopen left available\n",
            "blobopen allowed on the development connection"),
    "H15": ("valwr/model/holdout.py",
            '    if result.get("status") != "scored":',
            "    if False:",
            "the epoch roll's status check removed"),
    "H16": ("valwr/model/holdout.py",
            '    "client_scores": (',
            '    "client_scores_unused": (',
            "client_scores left unshadowed"),
    "H17": ("tools/build_role_index.py",
            "from valwr.model import split\n",
            "from valwr.model import split, train  # noqa: F401\n",
            "a serving module importing training code"),
    "S2": ("tools/score_holdout.py",
           "            why = OTHER\n",
           "            continue\n",
           "unexplained drops no longer counted"),
    "L2": ("test/test_failure_ledger.py",
           "    if conftest.FULL_RUN:\n        wrong += [",
           "    if False:\n        wrong += [",
           "skipped guards on a full run no longer caught"),
    "G9": ("tools/gate.py",
           "    if last is None or last >= lo:",
           "    if False:",
           "the gate's train-slice record check removed"),
    "G10": ("tools/gate.py",
            "    if clash:",
            "    if False:",
            "the gate's target-agreement check removed"),
    "D3": ("tools/gate.py",
           'FALSE_PASS_COUNTS = {"independent days": 7,',
           'FALSE_PASS_COUNTS = {"independent days": 8,',
           "the gate's false-PASS count changed without the doc"),
    "H18": ("valwr/model/holdout.py",
            '    create_function = _unavailable("create_function")\n',
            "    # create_function left available\n",
            "user functions allowed on the development connection"),
    "H19": ("tools/measure_streaks.py",
            "from valwr.model.holdout import DEVELOPMENT_END, open_development  # noqa: E402\n",
            "from valwr.model.holdout import DEVELOPMENT_END, open_development  # noqa: E402\n"
            "import sqlite3  # noqa: E402\n_raw = sqlite3.connect\n",
            "a guarded tool keeping its own sqlite3.connect"),
    "H20": ("valwr/model/holdout.py",
            "        if seq[4] < PROSPECTIVE_END:",
            "        if False:",
            "a new prospective window allowed inside the scored one"),
    "S3": ("tools/score_holdout.py",
           "    cands = candidate_ids(conn, args.set)",
           "    cands = set_ids(conn, args.set)",
           "eligibility (the winner column) read before the look line"),
    "S4": ("valwr/model/holdout.py",
           "        if looks != list(range(len(looks))):",
           "        if False:",
           "look numbers no longer checked before a look is added"),
    "G11": ("tools/gate.py",
            '    if "fitted_on_validation" not in cand:',
            "    if False:",
            "the bundle's fitted_on_validation record ignored"),
    "G12": ("tools/gate.py",
            '        record_run(ledger, args.candidate, args.incumbent, "error",',
            '        (lambda *a: None)(ledger, args.candidate, args.incumbent, "error",',
            "crashed gate runs no longer ledgered"),
    "G13": ("tools/gate.py",
            "    if wrong:\n        return [Requirement(\"slice\"",
            "    if False:\n        return [Requirement(\"slice\"",
            "the matrix's own boundaries trusted again"),
    "L3": ("test/conftest.py",
           '        elif report.skipped or prior == "skipped":',
           '        elif report.skipped and prior is None:',
           "a passing case masking a skipped one again"),
    "I4": ("valwr/inmatch/features.py",
           "    if dup.any():\n        ex =",
           "    if False:\n        ex =",
           "duplicated (match_id, round_no) no longer refused"),
    "S5": ("valwr/model/holdout.py",
           "            except (FileExistsError, PermissionError):\n                # Windows",
           "            except FileExistsError:\n                # Windows",
           "PermissionError on a lock being deleted is an error again"),
    # --- review findings, pre-match --------------------------------------
    "P1": ("valwr/features/build.py",
           '        sides[team] = {**sides[team], **extra[team]}',
           '        sides[team] = {**sides[team], **extra[team], "raw_party_size_mean": '
           'extra[team]["raw_party_size_mean"] + sum(1 for r in _team_rows(rows, team) '
           'if r["party_id"]) / 5}',
           "a candidate column reads the target roster's party ids again"),
    "P2a": ("valwr/model/train.py",
            "                 or args.reports or args.models_dir)",
            "                 or args.models_dir)",
            "--reports alone no longer marks a trial run"),
    "P2b": ("valwr/model/train.py",
            '           else models_out / "reports" if trial else REPORTS)',
            "           else REPORTS)",
            "a trial's results.json written to reports/ again"),
    "P2c": ("valwr/model/train.py",
            "        if want and hashlib.sha256(bundle.read_bytes()).hexdigest() == want:",
            "        if False:",
            "shipped bundle no longer recognised by its manifest sha256"),
    "P2d": ("valwr/model/train.py",
            "            cache.resolve() == shipped_matrix.resolve()):",
            "            False):",
            "a trial may rewrite the shipped feature matrix"),
    "P3": ("valwr/features/candidates.py",
           "            missing = list(want)",
           "            missing = missing",
           "after a cap clear only the previously missing lobbies are refetched"),
    "P4a": ("valwr/features/build.py",
            '             "db": fingerprint,\n',
            "",
            "resume no longer compares the database fingerprint"),
    "P4b": ("valwr/features/build.py",
            '"chunk": int(args.chunk), "code": code_digest(),',
            '"chunk": int(args.chunk),',
            "resume no longer compares the code digest"),
    "P4c": ("valwr/features/build.py",
            '             "fit": fit_digest(norms, prior_rate, roles),\n',
            "",
            "resume no longer compares the fitted norms/prior/roles"),
    "P5": ("valwr/model/train.py",
           "        if matrix_code != fb.code_digest() and not args.allow_code_drift:",
           "        if False:",
           "train accepts a matrix built by other code"),
    "P8a": ("valwr/features/candidates.py",
            '    v["rank_peak_gap"] = float(max(tiers) - tiers[0]) if tiers else 0.0',
            '    v["rank_peak_gap"] = float(max(tiers) - p.values.get("tier", tiers[0])) '
            'if tiers else 0.0',
            "rank reads the target row's own tier"),
    "P8b": ("test/test_candidate_features.py",
            'DEPTH = {"b0": 1, "b1": 4, "b2": 8, "b3": 15, "b4": 24,',
            'DEPTH = {"b0": 24, "b1": 24, "b2": 24, "b3": 24, "b4": 24,',
            "fixture shrunk back to one history depth"),
    "P8c": ("valwr/features/candidates.py",
            "DEPTH_BINS = ((1, 2), (3, 5), (6, 10), (11, 20), (21, None))",
            "DEPTH_BINS = ((1, 2), (3, 5), (6, 10), (11, None), (21, None))",
            "21+ histories binned as 11-20; the 21p columns never filled"),
    # --- review findings, in-match gate ----------------------------------
    "IG1a": ("valwr/inmatch/gate.py",
             '            upd["match_id"] = self._ids_of(df["match_id"])',
             "            pass",
             "match ids no longer disguised in re-runs"),
    "IG1b": ("valwr/inmatch/gate.py",
             '    return _req("refit", "3", err <= TOLERANCE,',
             '    return _req("refit", "3", True,',
             "refit no longer required to reproduce the file"),
    "IG1c": ("valwr/inmatch/gate.py",
             "        if e_id > TOLERANCE:\n",
             "        if False:\n",
             "opening keyed by match id no longer reported"),
    "IG2a": ("valwr/inmatch/gate.py",
             '    _append({"event": "started", "run_id": run_id,',
             '    (lambda e: None)({"event": "started", "run_id": run_id,',
             "started line no longer written ahead"),
    "IG2b": ("valwr/inmatch/gate.py",
             '    tok = _check_access(data, allow=("issued",))',
             "    tok = None",
             "judge no longer needs a run token"),
    "IG3": ("valwr/inmatch/gate.py",
            "    if not any(_under(path, d) for d in CANDIDATE_DIRS):",
            "    if False:",
            "candidate files accepted from anywhere"),
    "IG5": ("valwr/inmatch/gate.py",
            "BUCKET_SE_FLOOR = 2.0",
            "BUCKET_SE_FLOOR = 1.0",
            "bucket floor back at -1 SE"),
    "IG6": ("valwr/inmatch/gate.py",
            "    e_both, m_both = moved(d_both)",
            "    e_both, m_both = moved(_Disguise({m: m for m in all_ids}, 0))",
            "opening re-run undisguised, blind to keying"),
    "IG7a": ("valwr/inmatch/gate.py",
             "    mids = set(ids)",
             '    mids = set(bl._obj(prep.states["train"]["match_id"]))',
             "refit trains on the gate's train set, not the declared ids"),
    "IG7b": ("valwr/inmatch/gate.py",
             "    late = [m for m in train_ids if m in start_of and start_of[m] >= bounds.train_end]",
             "    late = []",
             "late training ids no longer checked against the gate's index"),
    "IG7c": ("valwr/inmatch/gate.py",
             "    inside = int(((ft >= st) | ft.isna()).sum())",
             "    inside = 0",
             "prior fitted_through no longer compared with match start"),
    "IG8": ("valwr/inmatch/gate.py",
            "    return pd.Series(bl._obj(values)).isin(bl._obj(ids)).to_numpy(bool)",
            "    return np.isin(bl._obj(values), bl._obj(ids))",
            "membership via np.isin on object arrays again"),
    "IG9a": ("valwr/inmatch/gate.py",
             "    d = np.where(np.abs(d) < NUMERIC_NOISE, 0.0, d)",
             "    d = d + 0.0",
             "rounding noise counted as gain"),
    "IG9b": ("valwr/inmatch/gate.py",
             "        e_id, m_id = moved(_Disguise(d_both.ids, 0))",
             "        e_id, m_id = moved(d_both)",
             "opening blames the id whenever anything moved"),
    "IG9c": ("valwr/inmatch/gate.py",
             "        ekeep = (rn < r) | ((rn == r) & (et <= t))",
             "        ekeep = rn <= r",
             "in-round truncation keeps later events"),
    "IG10": ("valwr/inmatch/gate.py",
             "    rounds, events, ph, n_rounds = _drop_phantoms(rounds, events, cats)",
             "    ph, n_rounds = np.zeros(0, np.int64), {}",
             "unplayed (phantom) rounds no longer removed"),
    "IG11": ("valwr/inmatch/gate.py",
             "            ids |= set(map(str, m.cat.categories) if isinstance(m.dtype, "
             "pd.CategoricalDtype)",
             "            ids |= set(bl._obj(m) if True",
             "disguise ignores a categorical's unused categories"),
    "IG12": ("valwr/inmatch/gate.py",
             '        s = _match_states(data.frames["train"], eligible)',
             '        s = _match_states(data.frames["train"], '
             'eligible[_isin(eligible["match_id"], keep)])',
             "states built from the declared subset only"),
    "IG13": ("valwr/inmatch/gate.py",
             "    rounds, events, ph, n_rounds = _drop_phantoms(rounds, events, cats)",
             "    ph, n_rounds = np.zeros(0, np.int64), {}",
             "phantom rows reach fit again; red only because the test records, "
             "then asserts"),
    "IM1": ("valwr/inmatch/prior.py",
            '        fit_rows = tr[tr["started_at"] < lo - gap]',
            '        fit_rows = tr[tr["started_at"] < lo]',
            "a fold's prior fitted on matches inside the gap before its cutoff"),
    "X1": ("valwr/extra/fetch.py",
           "        self.min_interval = 60.0 / per_min if per_min else 0.0",
           "        self.min_interval = 0.0",
           "fetcher's own request-rate ceiling removed"),
    "IG8b": ("valwr/inmatch/gate.py",
             "    return pd.Series(bl._obj(values)).isin(bl._obj(ids)).to_numpy(bool)",
             "    return np.isin(bl._obj(values), bl._obj(ids))",
             "membership via np.isin on object arrays again"),
    "IG14": ("valwr/inmatch/gate.py",
             "    rounds, events, ph, n_rounds = _drop_phantoms(rounds, events, cats)",
             "    ph, n_rounds = np.zeros(0, np.int64), {}",
             "unplayed rounds no longer removed (prepare: both kinds' judged inputs)"),
    "IG15": ("valwr/inmatch/gate.py",
             "                events = events[~drop].reset_index(drop=True)",
             "                pass",
             "events of unplayed rounds kept"),
    "IG16a": ("valwr/inmatch/gate.py",
              "    ok = moved >= HALF_MIN_MOVED",
              "    ok = True",
              "half refit no longer required to move the predictions"),
    "IG16b": ("valwr/inmatch/gate.py",
              "    ok = moved >= HALF_MIN_MOVED",
              "    ok = True",
              "half refit no longer required to move the predictions"),
    "IG16c": ("valwr/inmatch/gate.py",
              "    ok = moved >= HALF_MIN_MOVED",
              "    ok = True",
              "half refit no longer required to move the predictions"),
    "IG17": ("valwr/inmatch/gate.py",
             "        one[sp] = np.where(oks, 1.0 / (1.0 + np.exp(-(Xs[:, 0] + Xs[:, 1]))), "
             "prep.base[sp])",
             "        one[sp] = out[sp]",
             "the prior-at-weight-1 baseline built as the fitted-weight one"),
    "IG19": ("valwr/inmatch/gate.py",
             '    if kind == "match":\n        reqs["opening"] = _req("opening", "7",',
             '    if True:\n        reqs["opening"] = _req("opening", "7",',
             "pre-match opening ceiling applied to round models again"),
    "IM2a": ("valwr/inmatch/candidates/match_ma2.py",
             "    return match_model.fit(x, labels, DESIGN).predict",
             "    return _predict",
             "match candidate's fit returns the pickled model from disk"),
    "IM2b": ("valwr/inmatch/candidates/round_mb2.py",
             "    return round_model.fit(x, labels, DESIGN).predict",
             "    return _predict",
             "round candidate's fit returns the pickled model from disk"),
    "IM3": ("valwr/inmatch/prior.py",
            '    fit_rows = full[full["started_at"] < TRAIN_END - gap]',
            "    fit_rows = full",
            "the final prior fitted on validation and dev-test outcomes too"),
    "L4": ("tools/mutate_ledger.py",
           '            "BUCKET_SE_FLOOR = 2.0",\n',
           '            "BUCKET_SE_FLOOR  = 2.0",\n',
           "a registered anchor that no longer matches its file"),
    "IG20": ("valwr/inmatch/gate.py",
             "        ok = ok and ok_oracle",
             "        ok = ok",
             "the validation-fitted prior weight baseline no longer decides"),
    "IG21": ("valwr/inmatch/gate.py",
             "    moved_any = moved_half | moved_shuf",
             "    moved_any = moved_half",
             "shuffled-label refits no longer count as moving"),
    "IG22": ("valwr/inmatch/gate.py",
             "                  '.fillna(True).to_numpy(bool)]')",
             "                  '.to_numpy(bool)]')",
             "documented phantom filter not null-safe on cut inputs"),
    "IM4a": ("valwr/inmatch/candidates/match_ma2.py",
             "    return _model.predict(x)\n",
             '    return _model.predict(x).rename(columns={"p": "prob"})\n',
             "match candidate's predict breaks the output contract (no p column)"),
    "IM4b": ("valwr/inmatch/candidates/round_mb2.py",
             "    return _model.predict(x)\n",
             '    return _model.predict(x).rename(columns={"p": "prob"})\n',
             "round candidate's predict breaks the output contract (no p column)"),
}

# Guard node for an entry whose guard is parametrized, overriding the ledger's.
# Guards that need the copy to be a git checkout (the gate writes the commit
# into a prior's manifest and refuses one without it). For these the fresh
# copy gets a throwaway repository with one empty commit (the copy's files
# stay untracked: only a HEAD is needed) -- never the working tree's .git.
NEEDS_GIT = {"IM4a", "IM4b"}


def remove_copy(tree: Path) -> None:
    """Delete a disposable copy, read-only files included (git makes its
    object files read-only, which a plain rmtree cannot remove on Windows)."""
    import os
    import stat

    def force(func, path, _exc):
        os.chmod(path, stat.S_IWRITE)
        func(path)
    shutil.rmtree(check_tree(tree), onexc=force)


def git_checkout(tree: Path) -> None:
    check_tree(tree)
    for cmd in (["init", "-q"],
                ["-c", "user.name=mutate_ledger", "-c", "user.email=mutate@localhost",
                 "commit", "-q", "--allow-empty", "-m", "disposable copy for mutate_ledger"]):
        subprocess.run(["git", *cmd], cwd=tree, check=True, capture_output=True)


NODES = {"H4": "test/test_holdout.py::test_every_entry_point_opens_the_development_connection"
               "[tools/improve.py]"}


def _ledger_module():
    spec = importlib.util.spec_from_file_location("failure_ledger",
                                                  ROOT / "tools" / "failure_ledger.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class LiveTree(Exception):
    """Asked to mutate files in the working tree."""


def check_tree(tree: Path) -> Path:
    tree = Path(tree).resolve()
    if tree == ROOT or ROOT in tree.parents:
        raise LiveTree(f"{tree} is the working tree (or inside it); mutations "
                       f"run only in a disposable copy")
    return tree


def make_copy() -> Path:
    """Tracked and untracked-but-not-ignored files, copied outside the tree."""
    files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"],
                           cwd=ROOT, capture_output=True, text=True,
                           check=True).stdout.split("\0")
    dest = Path(tempfile.mkdtemp(prefix="valwr-mutate-"))
    for rel in filter(None, files):
        src = ROOT / rel
        if src.is_file():
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / rel)
    return check_tree(dest)


def imports_from(tree: Path) -> Path:
    out = subprocess.run([sys.executable, "-c", "import valwr; print(valwr.__file__)"],
                         cwd=tree, capture_output=True, text=True, check=True)
    return Path(out.stdout.strip()).resolve()


def run_guard(node: str, tree: Path) -> tuple[str, str]:
    """'failed', 'passed', 'skipped' or 'error', and the summary line."""
    check_tree(tree)
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "-x", node], cwd=tree, capture_output=True, text=True,
                       timeout=900)
    tail = (p.stdout.strip().splitlines() or [""])[-1]
    if re.search(r"\b\d+ failed\b", tail):
        return "failed", tail
    if "error" in tail:
        return "error", tail
    if re.search(r"\b\d+ passed\b", tail):
        return "passed", tail
    return "skipped", tail


def mutate(fid: str, guard: str, dry_run: bool, tree: Path) -> tuple[bool, str]:
    rel, old, new, what = MUTATIONS[fid]
    path = check_tree(tree) / rel
    original = path.read_bytes()
    text = original.decode("utf-8")
    if "\r\n" in text:                        # a Windows checkout
        old, new = old.replace("\n", "\r\n"), new.replace("\n", "\r\n")
    n = text.count(old)
    if n == 0:
        return False, f"snippet not found in {rel}"
    if dry_run:
        return True, f"{n} site(s) in {rel}"
    node = NODES.get(fid, guard)
    control, ctail = run_guard(node, tree)
    if control != "passed":
        return False, f"{what} ({rel}): control run not green ({control}) [{ctail}]"
    try:
        path.write_bytes(text.replace(old, new).encode("utf-8"))
        outcome, tail = run_guard(node, tree)
    finally:
        path.write_bytes(original)
    ok = outcome == "failed"
    note = (f"{what} ({rel}): guard {'went red' if ok else outcome} [{tail}]")
    return ok, note


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mutate_ledger")
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--record", action="store_true",
                    help="write the outcomes into reports/failure_ledger.json")
    ap.add_argument("--tree", default=None,
                    help="an existing disposable copy to mutate (default: a "
                         "fresh temporary copy, deleted afterwards)")
    args = ap.parse_args(argv)
    try:
        tree = check_tree(Path(args.tree)) if args.tree else make_copy()
    except LiveTree as e:
        print(f"refused: {e}")
        return 2
    fresh = args.tree is None
    try:
        if fresh and NEEDS_GIT & set(args.ids or MUTATIONS) and not args.dry_run:
            git_checkout(tree)
        where = imports_from(tree)
        if tree not in where.parents:
            print(f"refused: valwr imports from {where}, not the copy at {tree}")
            return 2
        fl = _ledger_module()
        ledger = fl.load(ROOT)
        by = {f["id"]: f for f in ledger["failures"]}
        bad = 0
        for fid in args.ids or list(MUTATIONS):
            ok, note = mutate(fid, by[fid]["guard"], args.dry_run, tree)
            print(f"  {fid:<5} {'OK ' if ok else 'NO '} {note}", flush=True)
            bad += not ok
            if args.record and not args.dry_run:
                by[fid]["mutation_verified"] = ok
                by[fid]["mutation"] = note
        if args.record and not args.dry_run:
            (ROOT / fl.LEDGER).write_text(
                json.dumps(ledger, indent=1, ensure_ascii=False) + "\n",
                encoding="utf-8")
            (ROOT / fl.DOC).write_text(fl.render(fl.load(ROOT)), encoding="utf-8",
                                       newline="\n")
        return 1 if bad else 0
    finally:
        if fresh:
            remove_copy(tree)


if __name__ == "__main__":
    raise SystemExit(main())
