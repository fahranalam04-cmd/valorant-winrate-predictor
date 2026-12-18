"""Assemble the feature matrix.

Two structural decisions worth stating, because both are easy to get wrong in
ways that inflate results.

**Antisymmetry.** The model sees `blue - red` differences, never the two teams
side by side. Swapping the teams therefore negates the vector exactly, and the
model cannot learn "the first team wins more often" -- an artefact of the order
rows were written in, not a fact about VALORANT. Asserted in
test/test_leakage.py rather than assumed.

**Norms.** The rating's z-scores need population statistics, and those are
derived from data. They are fitted once, using only matches before the
train/validation boundary, and then applied everywhere -- the standard
fit-on-train pattern. Within the training period this means a match may be
normalised using statistics that include slightly later training matches. That
is accepted practice for population-level scalers and carries no outcome
information, but it is a real subtlety and it is recorded here rather than
buried.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from valwr.features import candidates as cand
from valwr.features import context as ctx
from valwr.features import player as pf
from valwr.features import team as tf
from valwr.rating.normalize import Norms, build_norms
from valwr.store import reference, temporal

TEAM_A, TEAM_B = "Blue", "Red"


@dataclass
class MatchFeatures:
    match_id: str
    started_at: int
    target: int | None                # 1 if TEAM_A won; None before the match
    margin: int | None                # TEAM_A rounds minus TEAM_B; None live
    values: dict[str, float]
    context: dict[str, str]
    coverage: int                     # players with history, 0-10


def feature_names() -> list[str]:
    return [f"d_{n}" for n in tf.feature_names()]


def _team_rows(rows: list[sqlite3.Row], team: str):
    return [r for r in rows if r["team"] == team]


def build_match(conn, match: dict, rows: list[sqlite3.Row], norms: Norms,
                prior_rate: float, roles: dict[str, str | None],
                *, require_outcome: bool = True,
                cache: dict | None = None) -> MatchFeatures | None:
    """Features for one match, from data strictly before it started.

    `require_outcome=False` is the live path. A match being predicted has not
    finished, so it has no winner and no margin -- but the features themselves
    are identical, and they must be, because a model fed inputs built by a
    different code path is being fed inputs it never saw. Training and
    inference share this function precisely so they cannot drift.
    """
    as_of = match["started_at"]
    winner = match.get("winner")
    if require_outcome and winner not in (TEAM_A, TEAM_B):
        return None                    # draws and unresolved carry no target

    sides, players = {}, {}
    coverage = 0
    for team in (TEAM_A, TEAM_B):
        members = _team_rows(rows, team)
        if not members:
            return None
        feats, agents, parties = [], [], []
        for r in members:
            p = pf.build(conn, r["puuid"], as_of, match["map"], r["agent"],
                         r["tier"], r["account_level"], norms, prior_rate,
                         roles=roles)
            feats.append(p)
            agents.append(r["agent"])
            parties.append(r["party_id"])
            coverage += int(p.has_history)
        sides[team] = tf.build(feats, agents, parties, roles)
        players[team] = feats

    # The candidate families (valwr/features/candidates.py), always computed
    # so every caller -- the live path and the holdout scorer included --
    # holds every column any bundle may select. They are added after the v1
    # features and never change them.
    extra = cand.match_values(conn, as_of, players, norms,
                              {} if cache is None else cache)
    for team in (TEAM_A, TEAM_B):
        clash = set(extra[team]) & set(sides[team])
        if clash:
            raise RuntimeError(f"candidate features shadow v1 features: {sorted(clash)}")
        sides[team] = {**sides[team], **extra[team]}

    a, b = sides[TEAM_A], sides[TEAM_B]
    values = {f"d_{k}": a[k] - b.get(k, 0.0) for k in a}

    # Round margin from TEAM_A's perspective. A far richer target than the
    # binary label: 13-3 and 13-11 are the same bit but very different
    # evidence about which side was stronger.
    ra, rb = match.get("rounds_blue"), match.get("rounds_red")
    margin = int(ra - rb) if ra is not None and rb is not None else None
    target = int(winner == TEAM_A) if winner in (TEAM_A, TEAM_B) else None

    return MatchFeatures(
        match_id=match["match_id"],
        started_at=as_of,
        target=target,
        margin=margin,
        values=values,
        context=ctx.build(match),
        coverage=coverage,
    )


def mirror(mf: MatchFeatures) -> MatchFeatures:
    """Swap the teams. Every difference negates and the target flips.

    Used by the symmetry test, and available for mirror-augmenting training
    data if the difference representation is ever replaced.
    """
    return MatchFeatures(
        match_id=mf.match_id, started_at=mf.started_at,
        target=None if mf.target is None else 1 - mf.target,
        margin=None if mf.margin is None else -mf.margin,
        values={k: -v for k, v in mf.values.items()},
        context=mf.context, coverage=mf.coverage,
    )


def build_all(conn: sqlite3.Connection, *, norms_as_of: int,
              min_coverage: int = 0, limit: int | None = None,
              verbose: bool = True) -> list[MatchFeatures]:
    """Build features for every eligible development match.

    `norms_as_of` is the train/validation boundary. Population norms and the
    shrinkage prior are fitted only on rows strictly before it, then frozen for
    every split. It is deliberately required: defaulting to the latest match
    would fit preprocessing on validation and test data before Phase 5 has even
    split the matrix.

    Targets are `split.TARGET_SQL` (competitive, clean, exactly 5v5) and
    strictly before `holdout.DEVELOPMENT_END`. Because every history query is
    gated `started_at < as_of` and every target here starts before the
    development end, no feature built by this function can read a row inside
    either holdout -- asserted per match below rather than left implied.

    `min_coverage` filters on how many of the ten players have any prior
    history. A match where nobody is known contributes only population means
    and teaches the model nothing.
    """
    prepared = prepare(conn, norms_as_of=norms_as_of, limit=limit,
                       verbose=verbose)
    if prepared is None:
        return []
    matches, norms, prior_rate, roles = prepared
    return build_rows(conn, matches, norms, prior_rate, roles,
                      min_coverage=min_coverage, verbose=verbose)


def prepare(conn: sqlite3.Connection, *, norms_as_of: int,
            limit: int | None = None, verbose: bool = True):
    """(target matches, norms, prior rate, roles) for build_all, or None when
    there are no targets. Split out so a chunked build (main) fits the norms
    once and builds the same targets build_all would."""
    from valwr.model.holdout import DEVELOPMENT_END, assert_development
    from valwr.model.split import TARGET_SQL

    if norms_as_of > DEVELOPMENT_END:
        raise ValueError(
            f"norms_as_of {norms_as_of} is past the development end "
            f"{DEVELOPMENT_END}; norms and priors may not see the holdouts")

    matches = conn.execute(
        f"SELECT m.* FROM matches m WHERE {TARGET_SQL} AND m.started_at < ? "
        "ORDER BY m.started_at" + (" LIMIT ?" if limit else ""),
        (DEVELOPMENT_END, limit) if limit else (DEVELOPMENT_END,),
    ).fetchall()
    if not matches:
        return None
    assert_development([m["started_at"] for m in matches], "target match")

    norms = build_norms(conn, norms_as_of)
    prior_rate = temporal.population_win_rate(conn, norms_as_of)
    roles = reference.agent_roles(conn)
    if verbose:
        print(f"  norms from {norms.rows_used:,} rows, "
              f"population win rate {prior_rate:.3f}")
    return matches, norms, prior_rate, roles


def build_rows(conn: sqlite3.Connection, matches, norms: Norms,
               prior_rate: float, roles: dict[str, str | None], *,
               min_coverage: int = 0, verbose: bool = True,
               cache: dict | None = None) -> list[MatchFeatures]:
    """Features for the given match rows, with norms already fixed.

    Split out of build_all so the holdout scorer builds its rows through the
    same loop, with the bundle's frozen norms, rather than a copy of it.
    `cache` holds per-match lobby summaries the candidate families reuse
    across target matches (see temporal.lobby_summaries); pass one dict to
    share it across calls.
    """
    cache = {} if cache is None else cache
    out, started, skipped = [], time.time(), 0
    for i, m in enumerate(matches, 1):
        rows = temporal.match_roster(conn, m["match_id"])
        mf = build_match(conn, dict(m), rows, norms, prior_rate, roles,
                         cache=cache)
        if mf is None or mf.coverage < min_coverage:
            skipped += 1
            continue
        out.append(mf)
        if verbose and i % 500 == 0:
            rate = i / max(time.time() - started, 1e-9)
            print(f"  {i:,}/{len(matches):,} matches  ({rate:.0f}/s, {len(out):,} kept)")

    if verbose:
        print(f"  built {len(out):,}, skipped {skipped:,} "
              f"(coverage < {min_coverage} or unresolved)")
    return out


# --- the matrix on disk, and what it was built with -----------------------
#
# features.parquet is reused between runs to save a long rebuild, and nothing
# tied it to the norms and split it was built at: a matrix from one build
# could be sliced with another build's boundaries and scored by a model whose
# norms it never saw, and every number would still look plausible. The build
# parameters now travel inside the parquet's own schema metadata, and readers
# refuse a matrix whose parameters are absent or differ from what they expect.

MATRIX_META_KEY = b"valwr.matrix"
# Compared by readers, all of them: a matrix differs if any one differs. The
# coverage sweep's matrix is built at 0 and is read expecting 0.
MATRIX_IDENTITY = ("epoch", "norms_as_of", "train_end", "val_end",
                   "development_end", "feature_set", "target_version", "min_coverage")

# --- feature sets ----------------------------------------------------------
#
# A feature set names which difference columns a matrix holds, and it is part
# of the matrix identity: a candidate's matrix and the incumbent's differ in
# columns, and a reader must not pair a bundle with a matrix holding another
# set. "v1" is the 52 features every model before the candidates used; a
# candidate is "v1+<family>[+<family>...]" with families from
# valwr/features/candidates.py, in FAMILIES order.
#
# build_match always computes every family, whatever the set: the live path
# and the holdout scorer build features without naming a set, and a bundle
# selects its own columns (serving.probabilities), so a shipped candidate is
# never silently served zeros for a family nobody asked to compute. The set
# only selects which columns a written matrix keeps.
BASE_FEATURE_SET = "v1"


def feature_families(feature_set: str) -> tuple[str, ...]:
    """The candidate families a feature-set name adds to v1, validated."""
    from valwr.features.candidates import FAMILIES
    parts = str(feature_set).split("+")
    if parts[0] != BASE_FEATURE_SET:
        raise ValueError(f"feature set {feature_set!r} must start with "
                         f"{BASE_FEATURE_SET!r}")
    fams = tuple(parts[1:])
    unknown = [f for f in fams if f not in FAMILIES]
    if unknown:
        raise ValueError(f"unknown feature families {unknown} in {feature_set!r}; "
                         f"known: {FAMILIES}")
    if list(fams) != [f for f in FAMILIES if f in fams]:
        raise ValueError(f"families in {feature_set!r} must be unique and in the "
                         f"order {FAMILIES}, so one set has one name")
    return fams


def feature_set_columns(feature_set: str) -> list[str]:
    """Every difference column a matrix of this feature set holds, in order."""
    from valwr.features import candidates
    return feature_names() + [f"d_{n}" for n in
                              candidates.feature_names(feature_families(feature_set))]


def select_feature_set(df, feature_set: str):
    """`df` keeping only the difference columns of `feature_set`.

    Raises if one of them is missing: a set that silently lacked a family
    would be labelled as holding it."""
    cols = feature_set_columns(feature_set)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"matrix lacks {len(missing)} column(s) of feature set "
                         f"{feature_set!r}: {missing[:5]}")
    keep = [c for c in df.columns if not c.startswith("d_")] + cols
    return df[keep]


def drop_other_families(df, feature_set: str):
    """`df` without the columns of candidate families outside `feature_set`.

    Lenient where select_feature_set is strict: columns it does not know are
    kept. Training applies it so a v1 model never fits a candidate column a
    matrix happens to carry, while a hand-made matrix keeps its columns.
    A column carrying a candidate family's prefix that the family no longer
    defines (d_raw_party_shift_mean, removed as train/serve skew) is dropped
    too, so an old matrix cannot slip a retired feature into a model."""
    from valwr.features import candidates
    own = set(feature_set_columns(feature_set))
    other = {f"d_{n}" for n in candidates.feature_names()} - own
    prefixes = tuple(f"d_{p}_" for p in CANDIDATE_PREFIXES)
    return df[[c for c in df.columns if c not in other
               and (c in own or not c.startswith(prefixes))]]


# Name prefixes the candidate families use (candidates.feature_names).
CANDIDATE_PREFIXES = ("lobby", "plrel", "rank", "depth", "raw")


class MatrixMismatch(RuntimeError):
    """A feature matrix built with different parameters than its reader's."""


def matrix_meta(*, norms_as_of: int, boundaries, min_coverage: int,
                feature_set: str = BASE_FEATURE_SET) -> dict:
    from valwr.model.holdout import EPOCH
    from valwr.model.split import TARGET_VERSION
    feature_families(feature_set)                 # validates the name
    # code_digest is recorded, not part of MATRIX_IDENTITY: train compares it
    # itself and refuses a matrix built by other code unless told otherwise.
    return {"code_digest": code_digest(),
            "epoch": EPOCH, "norms_as_of": int(norms_as_of),
            "train_end": int(boundaries.train_end),
            "val_end": int(boundaries.val_end),
            "development_end": int(boundaries.development_end),
            "n_matches": int(boundaries.n_matches),
            "feature_set": feature_set,
            "target_version": TARGET_VERSION,
            "min_coverage": int(min_coverage)}


def expect_for_bundle(bundle: dict) -> dict:
    """The matrix identity a bundle was trained on, under today's target and
    development definitions -- so a bundle from before either changed finds
    no matrix it can be scored on, rather than one that silently differs.
    A bundle that records no feature set predates candidate sets: it is v1."""
    from valwr.model.holdout import DEVELOPMENT_END
    from valwr.model.split import TARGET_VERSION
    b = bundle.get("boundaries") or {}
    return {"epoch": bundle.get("epoch"), "norms_as_of": bundle.get("norms_as_of"),
            "train_end": b.get("train_end"), "val_end": b.get("val_end"),
            "development_end": DEVELOPMENT_END,
            "feature_set": bundle.get("feature_set", BASE_FEATURE_SET),
            "target_version": TARGET_VERSION,
            "min_coverage": bundle.get("min_coverage")}


def write_matrix(df, path, meta: dict) -> None:
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq
    if {"match_id", "started_at"} <= set(df.columns) and "train_end" in meta:
        # What each slice actually held: the boundaries are fixed, the
        # matches inside them can grow when older history is backfilled.
        from valwr.model import split
        meta = {**meta, "slices": split.slice_digests(df, split.from_matrix(
            {"n_matches": 0, "development_end": meta.get("development_end"),
             **meta}))}
    table = pa.Table.from_pandas(df, preserve_index=False)
    merged = dict(table.schema.metadata or {})
    merged[MATRIX_META_KEY] = json.dumps(meta, sort_keys=True).encode("utf-8")
    pq.write_table(table.replace_schema_metadata(merged), path)


def read_matrix_meta(path) -> dict | None:
    import json

    import pyarrow.parquet as pq
    raw = (pq.read_schema(path).metadata or {}).get(MATRIX_META_KEY)
    return json.loads(raw) if raw else None


def read_matrix(path, expect: dict):
    """(frame, metadata) for a matrix written by write_matrix.

    Every key in MATRIX_IDENTITY must match `expect`, and a matrix with no
    metadata at all -- one written before this existed -- is refused too.
    `expect` is required: a reader with nothing to compare against is exactly
    the reader that pairs a matrix with the wrong build.
    """
    if not Path(path).exists():
        raise MatrixMismatch(f"{Path(path).name} does not exist; build it first")
    import pandas as pd
    meta = read_matrix_meta(path)
    if meta is None:
        raise MatrixMismatch(
            f"{Path(path).name} records no build parameters; rebuild it "
            f"(python -m valwr.model.train --rebuild)")
    off = {k: (meta.get(k), expect.get(k)) for k in MATRIX_IDENTITY
           if meta.get(k) != expect.get(k)}
    if off:
        detail = ", ".join(f"{k} {a} != expected {b}"
                           for k, (a, b) in off.items())
        raise MatrixMismatch(
            f"{Path(path).name} was built with different parameters "
            f"({detail}); rebuild it (--rebuild)")
    return pd.read_parquet(path), meta


def to_frame(rows: list[MatchFeatures]):
    import pandas as pd
    recs = []
    for r in rows:
        d = {"match_id": r.match_id, "started_at": r.started_at,
             "target": r.target, "margin": r.margin, "coverage": r.coverage}
        d.update(r.context)
        d.update(r.values)
        recs.append(d)
    return pd.DataFrame.from_records(recs)


def main(argv=None) -> int:
    import argparse
    from valwr import config

    ap = argparse.ArgumentParser(prog="valwr.features.build")
    ap.add_argument("--min-coverage", type=int, default=5,
                    help="require at least N of 10 players to have prior history")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--norms-as-of",
        type=int,
        required=True,
        help=("Unix timestamp at the train/validation boundary; population "
              "statistics are fitted only on earlier rows"),
    )
    ap.add_argument(
        "--out",
        default=None,
        help="where to write the matrix (default: beside the database); "
             "with one --feature-set only",
    )
    ap.add_argument(
        "--feature-set", action="append", default=None,
        help=f"feature set to write (repeatable; default {BASE_FEATURE_SET}). "
             "Every family is computed once; each set is a column selection")
    ap.add_argument(
        "--out-dir", default=None,
        help="write features-<set>.parquet here for each --feature-set")
    ap.add_argument(
        "--chunk", type=int, default=0,
        help="build in chunks of N matches, checkpointed under --out-dir, so "
             "an interrupted build resumes instead of starting over and the "
             "whole matrix is never held as Python objects at once")
    args = ap.parse_args(argv)

    from valwr.model import split

    sets = args.feature_set or [BASE_FEATURE_SET]
    for fs in sets:
        feature_families(fs)                      # fail before hours of work
    if args.out and args.out_dir:
        ap.error("--out and --out-dir conflict: give one")
    if args.out and len(sets) > 1:
        ap.error("--out takes one feature set; use --out-dir for several")
    if args.chunk and not args.out_dir:
        ap.error("--chunk checkpoints under --out-dir")

    s = config.load(require_key=False)
    from valwr.model.holdout import open_development
    conn = open_development(s.database_path)
    b = split.compute(conn)
    # Taken before the build: if the crawler writes during it, the next
    # resume (or a reader comparing fingerprints) sees a different database.
    fingerprint = db_fingerprint(conn)
    started = time.time()
    if args.chunk:
        df = _build_chunked(conn, Path(args.out_dir), args, fingerprint)
    else:
        rows = build_all(
            conn,
            norms_as_of=args.norms_as_of,
            min_coverage=args.min_coverage,
            limit=args.limit,
        )
        df = to_frame(rows) if rows else None
    if df is None or not len(df):
        print("no matches met the criteria")
        return 1
    print(f"  built in {(time.time() - started) / 60:.1f} min")

    for fs in sets:
        # --out was accepted and then ignored here, so anyone passing it got
        # the default location and no warning.
        if args.out_dir:
            out = Path(args.out_dir) / f"features-{fs}.parquet"
        else:
            out = Path(args.out) if args.out else s.database_path.parent / "features.parquet"
        part = select_feature_set(df, fs)
        write_matrix(part, out, {**matrix_meta(norms_as_of=args.norms_as_of,
                                               boundaries=b,
                                               min_coverage=args.min_coverage,
                                               feature_set=fs),
                                 "db_fingerprint": fingerprint})
        print(f"\nwrote {out}  {part.shape[0]:,} rows x {part.shape[1]} cols "
              f"(feature set {fs})")
    print(f"target balance: {df['target'].mean():.3f}  (0.5 = balanced)")
    miss = df.isna().mean().sort_values(ascending=False)
    bad = miss[miss > 0]
    print(f"columns with missing values: {len(bad)}")
    for k, v in bad.head(5).items():
        print(f"  {k}: {v:.1%}")
    return 0


# Source every feature value depends on: the feature, rating and store code,
# and the two model modules that decide which rows are targets and what the
# guarded connection lets through.
DIGEST_SOURCES = ("features/*.py", "rating/*.py", "store/*.py",
                  "model/holdout.py", "model/split.py")


def code_digest() -> str:
    """sha256 over DIGEST_SOURCES, so a resumed build never stitches parts
    computed by different code and train can tell a matrix built by other
    code. Line endings are normalised so a checkout's CRLF does not count."""
    import hashlib
    root = Path(__file__).resolve().parent.parent
    h = hashlib.sha256()
    for pattern in DIGEST_SOURCES:
        for f in sorted(root.glob(pattern)):
            h.update(f.relative_to(root).as_posix().encode())
            h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def db_fingerprint(conn) -> dict:
    """What the guarded connection shows of the database, summarised: the
    match count, the latest start and the sum of ingest times. Every write
    path (normalize.upsert_match, with its players in the same transaction)
    stamps ingested_at with the time of the write, so a crawl, a backfill or
    a re-parse of an old match all move the sum. Not a content hash -- one
    over 16 GB of match_players is not affordable -- and it reads matches
    only, which is a cheap scan.
    """
    m = conn.execute("SELECT COUNT(*), MAX(started_at), SUM(ingested_at) "
                     "FROM matches").fetchone()
    return {"matches": int(m[0] or 0), "max_started_at": m[1],
            "sum_ingested_at": m[2]}


def fit_digest(norms: Norms, prior_rate: float, roles: dict) -> str:
    """sha256 of what build_rows is handed besides the matches."""
    import hashlib
    import json

    def cells(d):
        return sorted((json.dumps(k if not isinstance(k, tuple) else list(k)),
                       v.n, repr(v.total), repr(v.total_sq)) for k, v in d.items())
    blob = json.dumps({"glob": cells(norms.glob), "band": cells(norms.by_band),
                       "band_map": cells(norms.by_band_map),
                       "rows": norms.rows_used, "prior": repr(prior_rate),
                       "roles": sorted(roles.items(), key=lambda kv: kv[0])})
    return hashlib.sha256(blob.encode()).hexdigest()


def _build_chunked(conn, out_dir: Path, args, fingerprint: dict):
    """Build in checkpointed chunks under out_dir/parts-<norms>-<cov>/.

    The checkpoint records the code digest, the build parameters, a digest of
    the fitted norms, prior and role map, the database fingerprint and the
    target ids; a resume with any of them changed refuses rather than mixing
    parts. Parts hold every column (all families); sets are selected after.
    """
    import hashlib
    import json

    import pandas as pd

    prepared = prepare(conn, norms_as_of=args.norms_as_of, limit=args.limit)
    if prepared is None:
        return None
    matches, norms, prior_rate, roles = prepared
    ident = {"norms_as_of": int(args.norms_as_of),
             "min_coverage": int(args.min_coverage), "limit": args.limit,
             "chunk": int(args.chunk), "code": code_digest(),
             "fit": fit_digest(norms, prior_rate, roles),
             "db": fingerprint,
             "targets": hashlib.sha256("\n".join(
                 m["match_id"] for m in matches).encode()).hexdigest(),
             "n_targets": len(matches)}
    parts = out_dir / f"parts-{args.norms_as_of}-{args.min_coverage}"
    parts.mkdir(parents=True, exist_ok=True)
    stamp = parts / "checkpoint.json"
    if stamp.exists():
        old = json.loads(stamp.read_text(encoding="utf-8"))
        if old != ident:
            diff = sorted(k for k in ident if old.get(k) != ident[k])
            raise RuntimeError(f"{parts} was built with different {diff}; "
                               f"move it aside to start over")
    else:
        stamp.write_text(json.dumps(ident, indent=1), encoding="utf-8")

    cache: dict = {}
    n_chunks = (len(matches) + args.chunk - 1) // args.chunk
    started = time.time()
    for k in range(n_chunks):
        path = parts / f"part-{k:04d}.parquet"
        if path.exists():
            continue
        chunk = matches[k * args.chunk:(k + 1) * args.chunk]
        rows = build_rows(conn, chunk, norms, prior_rate, roles,
                          min_coverage=args.min_coverage, verbose=False,
                          cache=cache)
        frame = to_frame(rows)
        tmp = path.with_suffix(".tmp")
        frame.to_parquet(tmp, index=False)
        tmp.replace(path)
        done = (k + 1) * args.chunk
        rate = min(done, len(matches)) / max(time.time() - started, 1e-9)
        print(f"  part {k + 1}/{n_chunks}: {len(frame):,} rows "
              f"({rate:.0f} matches/s this run, lobby cache {len(cache):,})",
              flush=True)
    frames = [pd.read_parquet(parts / f"part-{k:04d}.parquet")
              for k in range(n_chunks)]
    return pd.concat([f for f in frames if len(f)], ignore_index=True)


if __name__ == "__main__":
    raise SystemExit(main())
