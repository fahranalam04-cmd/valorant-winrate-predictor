# Live skew: what the served model actually sees

Investigation of 2026-12-18. The investigation itself was read-only; the
serving fix and replay tool that followed it are in "What was changed" near
the end. No gate run, no holdout read, and no API or client call was made.
- **Model scoring** is on development **validation** matches only
  (`train_end` 1793836800 to `val_end` 1795910400), read through
  `holdout.open_development`.
- **Section 3.5** also reads the 46 development-period competitive matches
  the dashboard itself recorded in `live_predictions`. It uses the guarded
  development view and reads coverage and displayed rank only; nothing there
  is scored.
- **Models:** the stamped epoch-1 bundles in
  `D:/valwr/models-epoch1-stamped/{incumbent,cand-rank}`.

## The short answer

**The cause.** The 0.005 gap that `tools/backtest_live.py` reports comes almost
entirely from one thing. **Players the database has never seen are sent tier 0
and account level 0.** Where every player has *some* earlier stored row, the
current live path costs nothing measurable (+0.0002 ± 0.0003 on 7,647
matches), however stale that row is.

**The size of the skew depends on how many never-seen players the resolver
fails to fetch.** The resolver (`valwr/live/resolve.py:179-301`) fetches
unknown players *before* it predicts, but the replay does not imitate that.
Measured on all 32,649 validation matches in the stamped matrix, the skew
falls in a bracket:

| path | incumbent | rank candidate |
|---|---|---|
| training (target row) | 0.6901 | 0.6891 |
| no fetch lands: current backtest path | 0.6921 (**+0.0020** ± 0.0010) | 0.6907 (**+0.0016** ± 0.0009) |
| enemy-side fetches miss, own side fetched | 0.6917 (+0.0015 ± 0.0005) | 0.6904 (+0.0013 ± 0.0005) |
| every fetch lands ("resolver-faithful", **imputed**: see 3) | 0.6904 (**+0.0002** ± 0.0001) | 0.6893 (**+0.0002** ± 0.0001) |
| client gives tier and level, party unknown | 0.6902 (+0.0001 ± 0.0001) | 0.6891 (+0.0000 ± 0.0001) |

In each cell, the bracket is the difference from the training path and the
larger of the match-level and day or 7-day block bootstrap SEs.

**The resolver-faithful row is an imputation, not a measurement.** For a
refetched player it uses the target row's tier minus a sampled one-match lag,
so it sits near the training path by construction. Its SE covers sampling
only.

**Where real play sits in that bracket** is answered, for this dashboard, by
its own recorded matches (3.5).
- **Coverage.** Of 46 development-period competitive predictions, 39 had all
  ten players known when the prediction was made.
- **Rank.** The rank it displayed for a player matched that player's stored
  target-row tier in 86.7% of slots.
- **Estimate.** Reweighting the dose-response by that coverage gives about
  **+0.0002 ± 0.0003**: the low end. That holds for these lobbies, which the
  crawl was seeded from.

**A lobby full of strangers would sit higher.** The HenrikDev basic key
manages about 3 fresh matchlists a minute (`docs/API-NOTES.md:69-88`), not 30,
so a 25 s deadline cannot fetch many never-seen players.

Full tables are in section 3.

- **The rank candidate keeps its edge on every path.** Its paired edge over the
  incumbent is −0.0011 ± 0.0004 on the training path, and the same on the
  resolver-faithful and client paths, and −0.0013 when enemy fetches miss.
  The skew does not eat the edge.
- **What still matters:**
  - **Never-seen players the resolver does not reach in time.** They really
    are sent tier 0 and level 0. On matches where 4-5 slots are like that,
    the cost is about +0.009 (sections 3.3, 3.4).
  - **Partial party information.** Telling the model only your own party is
    worse than telling it nothing (+0.0004 ± 0.0002).
  - **History features.** The live path probably holds more history than the
    training rows for the same players. Replay cannot measure this
    (section 1, last rows).
- **The stored tier is the tier *entering* the match.** This was measured again
  on 193,690 consecutive pairs. So reading tier from the target row is honest
  wherever the live path can see the current tier, which it can with a fetch or
  from the client.

---

## 1. Which fields each feature reads, training vs live

**Training path.** `features/build.py:build_rows` (`:217`) calls
`temporal.match_roster` (`store/temporal.py:364-380`). That returns the target
match's own `match_id, puuid, team, agent, party_id, tier, account_level`.
`build_match` then passes `r["tier"]`, `r["account_level"]` (`build.py:83-85`)
and `r["party_id"]` (`:88`) to the player and team builders.

**Live path.** `live/predict.py:predict` (`:78-118`) calls the same
`build_match`. The roster comes from `_roster_rows` (`:44-75`):
- **tier and account level:** taken from the newest `match_players` row for
  that puuid with `started_at < as_of`, by the query at `:62-65`;
- **party:** always `None` (`:71`).

That query has **no** competitive or non-null-tier filter, unlike
`temporal.current_tier` (`temporal.py:310-327`), so a newest row with a NULL
tier gives 0. The live `as_of` is the poll time (`live/state.py:377`). The
match dict sets `season=None` and `region="na"` (`predict.py:86-95`). The
context fields are not model features: `build.py:115-122` keeps them out of
`values`.

| feature (d_ = Blue − Red) | source in training | source live | can differ? |
|---|---|---|---|
| `d_tier_mean/max/min/std` | target row `match_players.tier` → `player.py:105` `float(tier or 0)` → `team.py:19,48-51` | newest stored row before `as_of`, any tier, `None` → 0 (`predict.py:62-73`). After a resolver fetch, that row is the player's **previous competitive match** | **Yes.** Measured below |
| `d_account_level_mean` | target row `account_level` → `player.py:106` → `team.py:22,53-54` | same newest stored row as tier | **Yes.** Measured below |
| `d_max_party`, `d_n_parties`, `d_n_grouped` | target row `party_id` → `team.py:71-78` | always `None`, so both teams get max_party 1, n_parties 0, n_grouped 0, and all three differences are 0 | **Yes, in 97.1% of validation matches** (at least one premade in the stored roster) |
| `d_games_played_mean`, `d_wr_*`, `d_wr_recent_mean`, `d_rating_*`, `d_rating_n_mean`, `d_acs_*`, `d_adr_*`, `d_kast_*`, `d_fb_rate_mean`, `d_fd_rate_mean`, `d_rating_trend_mean`, `d_days_since_last_mean`, `d_n_with_history` | `temporal.player_history` and `record*`, strictly before `started_at` (`player.py:100-190`), from **the database as it is today**, including rows crawled after the match was played | the same functions, strictly before the poll time, from the database **as it was at that moment, plus whatever the resolver fetched** (the last 10 to 20 competitive matches of each unknown or stale player: `resolve.py:233-243, 253-263`) | **Yes, not measurable by replay.** Live probably holds more history for previously unknown players and less for players the crawl reached only later. Needs real fetch logs |
| `d_wr_map_mean`, `d_games_map_mean`, `d_wr_map_agent_mean`, `d_games_map_agent_mean` | stored `matches.map` | `display_map(MapID codename)` via `ref_maps` (`state.py:129-143`) | Only if the reference table's name differs from the stored map name. Not measured; identical in replay |
| `d_wr_agent_mean`, `d_games_agent_mean`, `d_n_<role>`, `d_has_<role>`, `d_role_balance`, `d_n_off_role` | stored agent name | `agents_by_id(CharacterID)` via `ref_agents`, `"?"` if unmapped (`roster.py:196-208`, `state.py:146-148`) | Only for agents missing from the table or named differently. Not measured; identical in replay |
| rank family: `d_rank_d5_mean`, `d_rank_d20_mean`, `d_rank_peak_gap_mean` | **past rows only** (`candidates.py:129-130, 161-167`). The target tier is never read | same | Only through the history difference above |
| `as_of`-dependent weights (`days_since_last`, recency weights) | match start | poll time, seconds to minutes later | Negligible |

The replay's known-answer checks:
- The stored-roster path rebuilt the stamped matrix's tier, level and party
  columns **exactly** (max |diff| 0) on all 32,649 rows.
- The substituted "current live" features reproduced the real
  `LP.predict` output to 1.4e-16 on 500 matches.
- `LP.predict` with tier, level and party patched in from the target row
  reproduced the training probability to 2.2e-16.

So tier, account level and party are the **only** columns on which the live
code path differs from training, given the same database. The history rows of
the table are the remaining open question.

## 2. What the live path really has at the loading screen

**What the code reads.**
- **Core-game** (`roster.py:145-166`): from each player only `Subject`,
  `TeamID`, `CharacterID` and `IsCoach`, plus `MapID`, `ModeID` and
  `ProvisioningFlowID`.
- **Pre-game** (`roster.py:168-193`): from `AllyTeam.Players` only `Subject`,
  `CharacterID`, `CharacterSelectionState` and `IsCoach`. The enemy side is not
  listed there (comment at `:172-175`; `docs/API-NOTES.md:336-338`).
- **Nothing else.** No other client field reaches the model. Tier and level
  come from the database, and party is hard-coded `None`.
- **Even the card's rank is from the database.** The dashboard's "full rank" on
  a player's card is `temporal.current_tier` (`state.py:280`), a database
  value, not the client's.

**What the payloads carry.** The public community reference the project cites
(<https://valapidocs.techchrism.me/>, `docs/API-NOTES.md:264`) describes:

| field | pre-game match (`/pregame/v1/matches/{id}`) | core-game match (`/core-game/v1/matches/{id}`) | used by this code? |
|---|---|---|---|
| current competitive tier | `CompetitiveTier` (number) on each player object; in practice ally side only | **absent** (only `SeasonalBadgeInfo.Rank`, an act-badge rank, not the current tier) | no |
| account level | `PlayerIdentity.AccountLevel`, plus `HideAccountLevel` and `Incognito` flags | `PlayerIdentity.AccountLevel` for all ten, same flags | no |
| party id | none per player (`IsCaptain` only) | none per player | n/a |

- **Rank for all ten** is not in any match payload the code reads. Two places
  have it:
  - **The MMR endpoint.** `pd.{shard}.a.pvp.net/mmr/v1/players/{puuid}` gives
    `QueueSkills...SeasonalInfoBySeasonID[*].CompetitiveTier` and
    `LatestCompetitiveUpdate.TierAfterUpdate`. It needs the same session
    headers the project already sends to `pd` for match details
    (`tools/probe_client.py:80-85`, `docs/API-NOTES.md:391-416`). It is a
    **remote Riot call per player**, not the local API.
  - **Policy.** It is not on the allow-list in `docs/ETHICS-AND-TOS.md:16-25`.
    Riot's developer policy names pre-match scouting of opponents as an
    unapproved use of its official API. Using it for enemies is a policy
    decision for the user, not a coding one.
  - **Pre-game, for allies.** Pre-game `CompetitiveTier` covers allies only,
    and only if the poll catches agent select.
- **Account level for all ten** is already in the core-game payload the code
  fetches. Using it costs no new request.
  - **Undetermined:** whether `AccountLevel` is zeroed when a player has
    `HideAccountLevel` set. Third-party guides say trackers still see hidden
    levels, which suggests the server sends the value and the client hides it.
    That is unconfirmed.
- **Party.**
  - **Not in the match payloads:** neither match payload has a party id per
    player.
  - **Presences:** the local presences endpoint is documented as friends only.
  - **This project already assumes enemy party is not exposed:**
    `temporal.py:333-335`, `ETHICS-AND-TOS.md:68-70`, `DASHBOARD.md:372-377`.
  - **Others infer it:** tracker.gg's live party indicator works from match
    history.
  - **Confidence.**
    - **High** that no match payload carries party, per the published schemas.
    - **Unverified** that the enemy party cannot be read from the local API.
      That rests on the presences page and this project's own assumption. No
      open-source overlay's source was checked.
    - Your **own** party is available, and section 3 shows that using only
      that is harmful.
- **Undetermined without a captured payload:**
  - whether pre-game `CompetitiveTier` is reliably filled in competitive;
  - whether it equals the stored tier;
  - how hidden levels appear.

  Capturing one real pre-game and one real core-game payload (names and PUUIDs
  stripped, as `probe_client.py` already does) is the first validation step of
  option (a).

**What the live path has today, as built.**
- **The resolver** (`resolve.py:199-206, 233-298`) marks a player known if any
  stored row exists. It refetches page one for:
  - every **unknown** player;
  - every **stale** player: newest stored row older than 2 h (`:50`), or fewer
    than 5 stored (`:54`).

  It stores the result (`normalize.ingest`, `:263`) inside a 25 s deadline,
  ordered own account, then own team, then enemies.
- **How many fetches fit.**
  - `config.py:20` sets 30 requests a minute, and the comment at
    `resolve.py:47-49` reasons from that number.
  - But the measured basic-tier ceiling for *fresh* matchlists is about
    3 a minute, because one costs about 10 of the 30 quota units
    (`docs/API-NOTES.md:69-88`; the module docstring `resolve.py:4-7` says
    the same).
  - A `RateLimited` ends the whole pass (`resolve.py:268-272`).
  - So a 25 s core-game pass can expect only one or two fresh fetches, plus any
    cache hits at about 1 unit. Anyone missed waits for the next poll, after
    the prediction is already recorded.
- **The prediction comes after that.** It is built after `resolve` returns
  (`state.py:396-410, 443`).
- **Only one state is recorded.** That is the first finished core-game state
  (`dash/server.py:457-468`, `live/outcomes.py:72-77`). The partial paints
  during the lookup are not recorded.
- **So for every player fetched in time,** `_roster_rows` reads the player's
  **true previous competitive match**. Its tier is the tier entering that match,
  one match behind the target row.
- **The replay never fetches.** `backtest_live.py:129` hands `predict` a
  `Resolution` that already "knows" everyone and leaves the 25.1% of slots with
  no stored row at tier 0 and level 0.

## 3. A faithful estimate of live skew

Script: `D:/valwr/models-epoch1-stamped/liveskew/liveskew.py`, with
`liveskew2.py` for the extra paths in 3.4. It was run under the bench lock at about 16:31 and 16:45 local.
Log, `results.json` and per-match losses are in
`D:/valwr/models-epoch1-stamped/liveskew/`.

**Method.**
- **What changes between paths.** Only tier, account level and party differ
  between them; section 1 showed nothing else does. Each path's per-slot
  values are run through `team.build` itself to get the 8 affected
  differences, which are swapped into the training-path row.
- **Training-path rows.** For Part A these come from the stamped matrix,
  which reproduces the stamped validation log losses: 0.69014 and 0.68908,
  identical to `compare.log`. For Part B they come from `build_match`.
- **Scoring.** Both models are scored with `serving.probabilities`.
- **Paired differences.** Each path is compared with the training path per
  match.
- **SEs.** Three are reported:
  - **se_match:** the match-level SE, with one row per match, so it is already
    clustered by match;
  - **se_day:** a day-cluster bootstrap over the 24 days;
  - **se_blk:** a 7-day moving-block bootstrap.

  The day and block SEs come from `evaluate.cluster_mean_se`, 2,000 draws.

**Paths.**
- **T (training).** The target row's tier, level and party.
- **L (current backtest).** The newest stored row before the match, `None` → 0,
  party `None`. This is `_roster_rows` exactly.
- **R (resolver-faithful).**
  - **Fresh slots.** A slot the resolver would *not* refetch (newest stored
    row ≤ 2 h old and ≥ 5 stored) keeps its stored row.
  - **Refetched slots.** Every other slot is refetched. Its tier and level
    become those of the player's previous competitive match P:
    - if the database holds a row ≤ 60 min before the target, that row is P;
    - otherwise P is imputed as the target value minus a one-match lag. The
      lag (Δtier, Δlevel) is drawn jointly from 203,080 consecutive pairs
      (start gap ≤ 1 h) in the **training** slice, conditioned on the target
      tier. Results are averaged over 5 draws.
  - **Party** is `None`.
  - **What this assumes, read literally:** "use what the database holds
    strictly before the match" is the current backtest, because
    `_roster_rows` already filters `started_at < as_of`. The database cannot
    show a match it never crawled, so R imputes what a fetch would have
    returned.
  - **R_nolag** sets the lag to 0. It is an upper bound for the resolver.
- **C_tl.** The client supplies tier and level (taken as equal to the target
  row), party `None`.
- **C_t.** The client supplies tier only; level is last-seen.
- **C_tl_own.** C_tl plus party for one randomly chosen player's own party only.
- **C_tlp.** The client supplies tier, level and party. This is the **same as
  T by construction**: the rosters are identical and the difference is exactly
  0, confirmed through the real `LP.predict` above. It is listed so it is not
  mistaken for a result.

### 3.1 All 32,649 validation matches in the stamped matrix (coverage ≥ 5: the gate's population)

| model | path | log loss | AUC | acc | Δ vs T | se_match | se_day | se_blk |
|---|---|---|---|---|---|---|---|---|
| incumbent | T | 0.6901 | 0.547 | 53.4% | — | | | |
| incumbent | L (current backtest) | 0.6921 | 0.544 | 53.3% | **+0.0020** | 0.0004 | 0.0005 | 0.0010 |
| incumbent | R (resolver-faithful) | 0.6904 | 0.546 | 53.4% | **+0.0002** | 0.0001 | 0.0001 | 0.0001 |
| incumbent | R_nolag | 0.6902 | 0.546 | 53.4% | +0.0001 | 0.0001 | 0.0001 | 0.0001 |
| incumbent | C_t | 0.6902 | 0.547 | 53.4% | +0.0000 | 0.0001 | 0.0001 | 0.0001 |
| incumbent | C_tl | 0.6902 | 0.547 | 53.4% | +0.0001 | 0.0001 | 0.0001 | 0.0001 |
| incumbent | C_tl_own | 0.6906 | 0.545 | 53.1% | +0.0004 | 0.0002 | 0.0002 | 0.0002 |
| cand-rank | T | 0.6891 | 0.553 | 54.0% | — | | | |
| cand-rank | L (current backtest) | 0.6907 | 0.551 | 53.8% | **+0.0016** | 0.0004 | 0.0005 | 0.0009 |
| cand-rank | R (resolver-faithful) | 0.6893 | 0.553 | 54.0% | **+0.0002** | 0.0001 | 0.0001 | 0.0001 |
| cand-rank | R_nolag | 0.6891 | 0.553 | 54.1% | +0.0001 | 0.0001 | 0.0001 | 0.0001 |
| cand-rank | C_t | 0.6891 | 0.553 | 54.1% | +0.0000 | 0.0001 | 0.0001 | 0.0001 |
| cand-rank | C_tl | 0.6891 | 0.553 | 54.1% | +0.0000 | 0.0001 | 0.0001 | 0.0001 |
| cand-rank | C_tl_own | 0.6895 | 0.552 | 53.7% | +0.0004 | 0.0002 | 0.0002 | 0.0002 |

Rank minus incumbent, paired, per path:

| path | edge | se_match | se_day | se_blk |
|---|---|---|---|---|
| T | −0.0011 | 0.0003 | 0.0004 | 0.0003 |
| L | −0.0014 | 0.0003 | 0.0004 | 0.0004 |
| R, R_nolag, C_t, C_tl, C_tl_own | −0.0011 each | 0.0003 | 0.0004 | 0.0003 |

### 3.2 The seed-42 2,000 (the backtest's own sample, all coverages)

This reproduces the earlier figures exactly: T 0.6905 / 0.6890 and L
0.6958 / 0.6941.

| model | path | log loss | Δ vs T | se_match | se_day | se_blk |
|---|---|---|---|---|---|---|
| incumbent | T | 0.6905 | — | | | |
| incumbent | L | 0.6958 | +0.0054 | 0.0027 | 0.0037 | 0.0053 |
| incumbent | R | 0.6907 | +0.0002 | 0.0005 | 0.0005 | 0.0004 |
| incumbent | R_nolag | 0.6902 | −0.0002 | 0.0004 | 0.0004 | 0.0004 |
| incumbent | C_tl | 0.6902 | −0.0002 | 0.0004 | 0.0004 | 0.0004 |
| incumbent | C_tl_own | 0.6912 | +0.0007 | 0.0007 | 0.0006 | 0.0010 |
| cand-rank | T | 0.6890 | — | | | |
| cand-rank | L | 0.6941 | +0.0050 | 0.0027 | 0.0038 | 0.0054 |
| cand-rank | R | 0.6893 | +0.0002 | 0.0005 | 0.0005 | 0.0004 |
| cand-rank | R_nolag | 0.6888 | −0.0002 | 0.0004 | 0.0004 | 0.0004 |
| cand-rank | C_tl | 0.6888 | −0.0002 | 0.0004 | 0.0004 | 0.0004 |
| cand-rank | C_tl_own | 0.6898 | +0.0008 | 0.0007 | 0.0006 | 0.0010 |

On the 1,777 of these with coverage ≥ 5:

| model | L | R | C_tl |
|---|---|---|---|
| incumbent | +0.0045 (se_blk 0.0037) | +0.0007 (0.0006) | +0.0001 (0.0006) |
| cand-rank | +0.0041 (se_blk 0.0038) | +0.0007 (0.0006) | +0.0001 (0.0006) |

**The earlier "0.005" was large partly by chance.**
- Its block-bootstrap SE is 0.0053, so it was about one SE from zero on its
  own.
- On all 32,649 coverage-≥5 matches the same path costs +0.0020.
- The 2,000 sample includes 223 matches with coverage < 5, where the
  zero-filled tiers do the most damage.

**The rank edge on these 2,000** is −0.0014 under T and under R (se_day
0.0012), and −0.0018 under L.

### 3.3 Where the current-backtest gap comes from (dose response, Part A)

Paired Δ vs T, ± match-level SE, by how many of the ten slots have **any**
earlier stored row:

| slots with a prior row | n | incumbent L | incumbent R | incumbent C_tl |
|---|---|---|---|---|
| 5-6 | 6,573 | **+0.0092 ± 0.0018** | +0.0003 ± 0.0003 | +0.0002 ± 0.0002 |
| 7-8 | 11,183 | +0.0005 ± 0.0005 | +0.0003 ± 0.0002 | +0.0001 ± 0.0002 |
| 9 | 7,246 | −0.0005 ± 0.0006 | +0.0000 ± 0.0003 | −0.0001 ± 0.0002 |
| 10 | 7,647 | +0.0002 ± 0.0003 | +0.0002 ± 0.0002 | +0.0001 ± 0.0002 |

The rank candidate shows the same pattern: L +0.0084 ± 0.0018 at 5-6 known.

- **Unknown players sent as tier 0 cause the whole gap.** They distort
  `d_tier_min/mean/std` and `d_account_level_mean`. Where everyone is known,
  the current path costs nothing measurable (+0.0002 ± 0.0003).
- **The earlier 406-match figure was noise.** It claimed "+0.0035 even when
  all ten are known", with no SE, and on 7,647 such matches it does not
  survive.
- **Party `None` costs about nothing on aggregate:** C_tl is +0.0001 ± 0.0001.
- **Partial party is worse than none.** Party for one side only (C_tl_own)
  makes the party differences lopsided, and costs +0.0004 ± 0.0002.

### 3.4 When fetches do not land

Part A again (`liveskew2.py --partA`), all 32,649 matches, Δ vs T with
se_match / se_blk. Three extra paths:
- **R_half:** the resolver finished one team (a random "own" side) and the
  deadline left the other team on the database. Its unknowns are sent as 0,
  as today.
- **R_half_cl:** the same, plus account level from the core-game payload for
  all ten.
- **L_cl:** the current backtest plus client account level for all ten.

| path | incumbent | cand-rank |
|---|---|---|
| L (no fetches) | +0.0020 (0.0004 / 0.0010) | +0.0016 (0.0004 / 0.0009) |
| L_cl (no fetches, client level) | +0.0018 (0.0004 / 0.0009) | +0.0016 (0.0004 / 0.0009) |
| R_half (enemy fetches missed) | **+0.0015** (0.0003 / 0.0005) | **+0.0013** (0.0003 / 0.0005) |
| R_half_cl | +0.0014 (0.0003 / 0.0004) | +0.0013 (0.0003 / 0.0004) |
| R (all fetches landed) | +0.0002 (0.0001 / 0.0001) | +0.0002 (0.0001 / 0.0001) |

**What this shows.**
- **Failing one side costs most of the no-fetch penalty.** The zero-filled
  tiers then sit on one team only.
- **Client account level hardly helps.** The damage is the tier sent as 0.
- **Pre-game ally tiers alone do not protect against an enemy-side miss.** The
  protective serving changes are:
  - an enemy tier from a source that needs no history fetch (the MMR endpoint,
    with the policy caveat); or
  - a fallback for a never-seen player that is not 0, such as the mean tier
    of the known players in the lobby. Matchmaking keeps lobbies close in
    rank, and players with *some* stored row already get their latest one.

  Either needs its own offline replay before shipping, because training
  never saw an imputed tier.
- **The rank edge** stays −0.0012 to −0.0014 ± 0.0004 on every one of these
  paths.

### 3.5 What the dashboard actually served (development-period records)

**The records.** The guarded connection exposes the development rows of
`live_predictions` (`holdout.py:292`): 62 recorded predictions, all core-game,
started between 1789448876 and 1794207486. Of these:
- **46** are target competitive matches (`split.TARGET_SQL`): 41 in the
  training period, 5 in validation;
- the rest are Swiftplay, Skirmish, Unrated and Team Deathmatch, which the
  scorecard excludes too.

What was read: coverage, the `fetched` count, and each player's displayed
`rank`. No outcome or prediction was scored.

**Results on the 46:**
- **Coverage when recorded** (players with any stored history, after the
  lookup): 10 in 39 matches, 9 in 4, 8 in 2, 7 in 1.
- **Unknown players the lookup fetched:** 0 to 5 per match, median 3.
- **Displayed rank vs the stored target-row tier,** over 460 slots:

  | outcome | share of slots |
  |---|---|
  | **equal** | **86.7%** |
  | off by one | 8.3% |
  | off by ≥ 2 | 2.6% |
  | target unranked, displayed ranked | 1.3% |
  | unknown | 1.1% |

**Caveats on the rank comparison:**
- The displayed rank is `temporal.current_tier` (`state.py:280`), which skips
  NULL tiers. `_roster_rows` does not, so the model's input can differ from
  the display when a player's newest row has a NULL tier.
- Most of these records were made by older code.

**How close this is to the replay paths.**
- In the crawl-wide validation sample, the last stored row equals the target
  tier in only 56.3% of slots.
- In the user's own served lobbies, it does so in 86.7%. That is close to what
  the resolver-faithful path assumes.

**Served-population estimate.** Weighting the Part A dose-response (3.3,
incumbent L) by this coverage distribution:
(39 × 0.0002 + 4 × −0.0005 + 3 × 0.0005) / 46 ≈ **+0.0002**. The SE is about
0.0003 from the strata, and more for the 46-match weights.

**Why this applies to this dashboard only.** Its lobbies are mostly already in
the database, because the crawl was seeded from this account. A lobby of
strangers would sit nearer the R_half or L rows.

## 4. Is the stored tier the pre-match tier, and is training on it honest?

Measured again, on a larger sample than `docs/MODELING.md:256-278` used.
- **Data:** every `match_players` row in the 120 days before `train_end`,
  training slice only, 844,996 rows.
- **Pairs:** each row paired with the same player's previous row when the
  starts are ≤ 1 h apart, so the earlier row is almost certainly the match
  immediately before. That gives 203,080 pairs, 193,690 with both tiers
  ranked.

| quantity | value |
|---|---|
| P(tier changed), ranked pairs | 9.84% |
| P(\|Δtier\| ≥ 2) | 0.15% |
| corr(Δtier, **previous** match won) | **+0.308** (n = 188,715) |
| corr(Δtier, **target** match won) | **−0.001** |
| among pairs that moved: P(up \| won previous), P(up \| lost previous) | **1.000**, 0.005 |
| corr(Δaccount level, previous won) / (target won) | +0.106 / −0.001 (n = 197,862) |
| P(account level changed) | 9.97% (99th percentile change 1 level) |

**Both values are entering values.**
- **Tier.** `match_players.tier` is the tier **entering** the match. Every
  promotion between consecutive matches follows a win of the earlier match,
  and the change carries no information about the target match's result.
- **Account level.** `account_level` behaves the same way. The level gained
  tracks the previous result, presumably through XP, and not the target's.

**Is training on the target row's tier honest? Yes, given the live path can
see the current tier.**
- **Why.** The current tier at the loading screen is exactly the tier
  entering the match, which is what the row stores. No outcome information
  enters.
- **Where the live path can see it:**
  - pre-game `CompetitiveTier` for allies;
  - the MMR endpoint for anyone, with the policy caveat in section 2;
  - approximately, the resolver's freshly fetched previous match.
- **What trap 7 is right about.** Its "rank at time of match, not current
  rank" is correct for *backfilled* current rank: a rank fetched after the
  match includes it. A rank read **at** the loading screen is the stored
  value.

**Residual mismatch, by serving source:**

| serving source | residual vs the target-row tier | measured cost |
|---|---|---|
| client / MMR current tier | none in principle. Possible source differences: HenrikDev's stored integer vs Riot's (both Riot's 0-27 `competitiveTier` scale), placements and act resets, players whose rank is hidden. **Unverified until one payload is captured** | C_tl: +0.0001 ± 0.0001 |
| resolver's previous match (as built, fetch landed) | one match behind: wrong by one tier in about 9.8% of ranked slots that were refetched, level behind by one in about 10% | R vs R_nolag: about 0.0001; R vs T: +0.0002 ± 0.0001 |
| stored row older than the previous match (fetch failed, or player fresh but not P) | stale by an unknown number of matches; 0 if never seen | L: +0.0020 overall, +0.009 when 4-5 slots are unknown |
| party | the client gives none for enemies; `None` for all | +0.0001 ± 0.0001; own-party-only +0.0004 ± 0.0002 |

## 5. Recommendations (as of the investigation)

The 1st, and the non-zero fallback from the 2nd, are now implemented; see
"What was changed". The file and line references throughout sections 1-5
point at the code as it was during the investigation.

Ranked by expected gain over effort. None of the validation below spends a gate
run (`tools/gate.py` writes `reports/gate_ledger.jsonl` on every invocation,
`:423-454`) or touches the locked holdout. Everything offline runs on
validation matches through `open_development`, as this investigation did.

### 1st: fix the replay so it measures the live path the dashboard runs

This is not one of (a), (b) or (c), but it comes first: every live-skew
statement so far rests on it.

- **Change.** In `tools/backtest_live.py`, give each slot the value the
  resolver would see:
  - **fresh slots:** the stored row, as now;
  - **refetched slots:** the previous competitive match. Use the stored row if
    it is ≤ 1 h before the target. Otherwise impute it as target minus a
    one-match lag drawn from training-slice consecutive pairs.
- **What to report.** Paired differences with `evaluate.cluster_mean_se`, and
  the dose-response by unknown slots.
- **What could go wrong.**
  - The imputation assumes every refetched player has a previous competitive
    match and that the fetch lands within the 25 s deadline. A player on their
    first competitive match, or a missed deadline, breaks it.
  - Report R and the fetch-failure bound together, so neither assumption is
    hidden.
- **Validation.** Known-answer checks as in section 1:
  - T rebuilds the matrix columns exactly;
  - L equals `LP.predict`;
  - target-patched `LP.predict` equals T.
- **Gain.** No model gain.
  - It replaces a single +0.005 headline with a bracket: +0.0002 (every fetch
    lands, imputed) to +0.0020 (none lands).
  - It also adds the served-population figure: +0.0002 ± 0.0003 for this
    dashboard's lobbies.
  - It moves the risk to where it really is: never-seen players left
    unfetched.
- **Also worth logging live.** Record `_roster_rows`' actual tier and level
  per slot in `state_json`, so the next audit compares the model's input
  rather than the displayed rank.

### 2nd: (a) take tier and level from the client, with a fallback order. Small, protective

- **Code (serving only; the model is unchanged):**
  - `live/roster.py:145-193`: parse `PlayerIdentity.AccountLevel` (core-game,
    all ten) and `CompetitiveTier` (pre-game, allies) into new optional
    `LivePlayer` fields, plus the `HideAccountLevel` flag.
  - Carry the pre-game ally tiers across into the core-game `LiveMatch`.
    `resolve_agents` already copies with `dataclasses.replace`.
  - `live/predict.py:_roster_rows`: for each slot, prefer the client tier,
    then a stored row ≤ 2 h old or freshly fetched, then the older stored row.
    Do the same for level. Keep `party_id = None` for **everyone**, and do not
    feed own-party only (+0.0004 measured).
  - **Optional, needs the user's decision:** enemy tier from the `pd` MMR
    endpoint, which is 10 remote calls per match outside the documented
    allow-list.
- **What could go wrong.**
  - **Field semantics.** Pre-game `CompetitiveTier` may be 0 for some
    players, or lag. A hidden level may arrive as 0.
  - **Carry-over.** Core-game has no tier, so ally tiers would be lost on a
    dashboard restarted mid-match.
  - **Act boundaries.** The MMR current-season tier during placements differs
    from what HenrikDev stores.
  - **Mixed sources.** Mixing a client tier for allies with a database tier for
    enemies adds a small asymmetry. It costs at most the R-vs-T gap.
- **Validation without the gate or holdout.**
  1. **Capture.** Take one pre-game and one core-game payload, field names and
     types only, as `probe_client.py` does. Confirm the fields are filled.
  2. **Unit tests.** Write parser tests on recorded fixture payloads.
  3. **Offline replay on validation.** The C_tl path above stands in for the
     new serving path: +0.0001 ± 0.0001 against T. Re-run it with the real
     parser fed synthetic rosters.
  4. **Prospective field audit.** Log the client's tier and level beside the
     resolver's value in `state_json`, with no scoring. After a match settles,
     compare them to the stored target row (expect about 100% equality).
     - **This touches matches after `HOLDOUT_START`.** Every live match played
       now is past the development end, but the audit reads no outcome or
       prediction. Get an explicit ruling on whether a roster-field equality
       check counts as a holdout look before running it.
- **Gain.**
  - **When fetches land:** at most about 0.0002.
  - **When they do not (3.4):** the value depends on which part is built.
    - **Client account level** is worth almost nothing: L_cl vs L is −0.0002.
    - **Pre-game ally tiers** cover only the side the resolver already does
      first.
    - **The protective piece** is a tier for an unresolved **enemy**. That
      means either the MMR endpoint (policy decision) or a never-seen-player
      fallback that is not 0, such as the lobby's known-player mean tier.
    - **Upper bound.** These recover at most the R_half-minus-R gap: about
      0.0013 on matches where the enemy lookups miss.
  - **Cheapest robust version:** the non-zero fallback alone. It needs no new
    request and no policy decision. It is a new serving transform, though, so
    validate it with the corrected replay on validation, comparing it with
    R_half, before shipping.

### 3rd: (b) retrain on serve-consistent features. Not recommended now

- **Code.** A training flag that builds tier and level from the last stored
  row before the match, and party `None`, for every training row.
  `build_match` would take an option, `_roster_rows` would be shared, and the
  matrix identity in `build.MATRIX_IDENTITY` would gain a field.
- **Why not:**
  - **It matches the wrong target.** "Serve-consistent" with today's replay
    means the database's last-seen value. The real resolver serves values
    within one match of the target row, which is what training already uses.
    A last-seen model would teach the model staleness that live does not
    have, unless fetches fail.
  - **Party masking recovers nothing.** Party `None` costs +0.0001 ± 0.0001.
  - **A precedent says it is null.** The 45-feature parity retrain scored
    through the live path came out null: −0.0024 ± 0.0029,
    `docs/MODEL-CHOICE.md:617-622`.
  - **It costs a gate run.** Adopting any retrained model needs a gate run,
    and only 1 of 6 is left.
- **What could go wrong if done anyway.**
  - It would discard rank information the live path does have.
  - It would make every model's tier coefficients depend on crawl freshness,
    which changes as the crawler runs.
- **Validation if ever needed.** Train to a scratch `--models` directory and
  score it on validation through the corrected replay. Compare the paired
  difference against the incumbent's R path, with
  `evaluate.cluster_mean_se`. Do not run the gate.

### 4th: (c) both

No expected gain over (a) alone, for the reasons under (b).

**Expected gains, in order:**
1. The replay fix: measurement, no model risk.
2. (a): protection against fetch failure, about 0.0002 otherwise.
3. (b) and (c): about 0, at the cost of the last gate run.

## 6. What could not be determined

- **How often never-seen players stay unresolved, in general.**
  - Only partly determined. On this dashboard's 46 development-period
    competitive matches, 39 were fully known when recorded (3.5).
  - The fetch ceiling is about 3 fresh matchlists a minute (section 2).
  - Matches after the development end, the user's recent play, were not read,
    by rule.
  - For a lobby of strangers, nothing offline pins the share down. R is the
    optimistic end, and R_half and L are the pessimistic ends.
- **The served model's own tier input.** 3.5 compares the *displayed* rank
  (`current_tier`) with the target row, not the exact `_roster_rows` value fed
  to the model, and account level is not recorded in `state_json`.
- **The history-feature skew** (section 1, history rows). The live database
  plus fetches differs from today's database at the match's start. Measuring it
  needs real fetch payloads; no replay from the database can.
- **Client payload details.** Whether pre-game `CompetitiveTier` and
  core-game `AccountLevel` are filled and equal to the stored values, and how
  `HideAccountLevel` presents. No payload was captured, by design.
- **Enemy party.** Believed unobtainable from the local API, but
  **unverified**.
  - The evidence is one community docs page (presences are friends only), this
    project's own assumption, and tracker.gg's use of history inference.
  - No open-source overlay's source was checked.
  - The same goes for reading `SeasonalBadgeInfo.Rank` as an act badge rather
    than the current tier.
  - Neither changes a recommendation: party `None` costs +0.0001 ± 0.0001.
- **Players whose target match is their first competitive match.** A fetch
  returns nothing for them, while R imputes their target tier minus a lag. They
  are a small share, but it was not counted.

## What was changed (2026-12-18, after the investigation)

Serving only. No model was retrained, and `models/model.joblib` and
`D:/valwr/data/features.parquet` were not touched. Nothing new is requested
from the game client, HenrikDev or Riot: there is no MMR call.

**1. `tools/backtest_live.py` measures what it says.**
- **Explicit model.** `--model PATH` is required. The tool used to load
  `models/model.joblib` whatever was being studied.
- **Old behaviour.** The end-to-end agreement run is still the default.
  `--fallback off` reproduces earlier runs exactly.
- **`--replay`.** Runs the bracketing replay of section 3 on the validation
  period, through `open_development`, asserting development data.
  - **Modes.** `no-fetch` is path L. `enemy-miss` is R_half, averaged over
    `--draws` lag draws instead of one. `all-fetched` is R_lag.
  - **Fallback.** Each mode is run with the fallback off and on.
  - **Output.** The paired per-match difference, live minus training, with
    the day and 7-day block bootstrap SEs from `tools/gate.py`'s
    `paired_decision`. The gate is imported, never run, and its verdict is not
    used. Also on minus off, and the dose-response.
- **Matrix rows.** `--matrix` reads the training-path rows with the bundle's
  own identity check (`fb.read_matrix(..., expect_for_bundle(bundle))`). So
  the incumbent is scored on `features-v1.parquet` and cand-rank on
  `features-v1+rank.parquet`. The investigation used the v1+rank matrix for
  both; the v1 columns are the same.
- **Known-answer checks.** The run aborts unless both hold:
  - the target values rebuild the training row's eight affected columns
    exactly (max |diff| 0 on all 32,649, both models);
  - the real `LP.predict`, fallback off and on, equals the swapped no-fetch
    row (max |dp| 2.2e-16 on 300 matches, both models).

**2. A never-seen-player fallback in the live path** (`valwr/live/predict.py`).
- **The setting.** `LOBBY_FALLBACK`, **on**. `predict(..., fallback=)` and
  `_roster_rows(..., fallback=)` override it per call.
- **The rule** (`lobby_fallback`, pure and deterministic):
  - **Unknown.** A tier or account level that is None: no stored row before
    the match, or a stored NULL. A stored tier of 0 (unranked) is a real value
    and is kept.
  - **Donors.** The other players in the same roster whose value is known and
    above 0. Unranked players are not tier donors, and filled values are never
    donors.
  - **Which donors.** The player's own team if it has at least
    `FALLBACK_MIN_SAME_TEAM` = 2 donors, otherwise the whole lobby.
  - **Value.** The donors' mean, rounded half up to an integer.
  - **Nobody known.** The value stays None, which is 0 as before.
- **Same inputs as before.** The donors' values are the rows `_roster_rows`
  already read, strictly before `as_of`. Tier and level are filled
  independently.
- **Fixed before scoring.** N = 2, the donor rule and the rounding were set
  before any scoring. A 300-match smoke run on validation (incumbent)
  preceded the full runs. Only this one variant was run, and nothing was
  tuned.

**3. The rule applied.** It was not recorded anywhere before the runs, so it
is not a pre-registration. On by default only if, for both models:
- no mode's on-minus-off difference is positive by more than one SE (the
  larger of day and block);
- the mean on-minus-off is ≤ 0 in no-fetch and enemy-miss.

Both held.

### Validation: all 32,649 validation matches (coverage ≥ 5)

Live minus training, paired, ± the larger of the day and 7-day block bootstrap
SEs (match-level SE in brackets).

| mode | fallback | incumbent | cand-rank |
|---|---|---|---|
| training path (log loss) | | 0.6901 | 0.6891 |
| no-fetch | off | +0.0020 ± 0.0010 (0.0004) | +0.0016 ± 0.0009 (0.0004) |
| no-fetch | **on** | **−0.0001 ± 0.0003** (0.0002) | **−0.0003 ± 0.0003** (0.0003) |
| no-fetch | on − off | −0.0021 ± 0.0009 | −0.0019 ± 0.0009 |
| enemy-miss | off | +0.0016 ± 0.0005 (0.0003) | +0.0013 ± 0.0005 (0.0003) |
| enemy-miss | **on** | **+0.0000 ± 0.0002** (0.0002) | **−0.0001 ± 0.0002** (0.0002) |
| enemy-miss | on − off | −0.0016 ± 0.0005 | −0.0014 ± 0.0005 |
| all-fetched (imputed) | off | +0.0002 ± 0.0001 (0.0001) | +0.0002 ± 0.0001 (0.0001) |
| all-fetched (imputed) | on | +0.0002 ± 0.0001 (0.0001) | +0.0002 ± 0.0001 (0.0001) |
| all-fetched (imputed) | on − off | 0.0000 (no slot left unknown) | 0.0000 |

**Fallback off reproduces section 3.** The match is exact for no-fetch and
all-fetched. Enemy-miss is +0.0016 here against +0.0015 there. That is within
SE, and comes from different random draws: five lag draws instead of one, and
a different own-side pick per match, because the population is ordered
differently.

**Dose-response, no-fetch, incumbent,** by slots with any prior row:

| slots with a prior row | off | on |
|---|---|---|
| 5-6 (n 6,573) | +0.0092 ± 0.0018 | +0.0000 ± 0.0007 |
| 7-8 (n 11,183) | +0.0005 ± 0.0005 | +0.0001 ± 0.0005 |
| 9 (n 7,246) | −0.0005 ± 0.0006 | −0.0008 ± 0.0004 |
| 10 (n 7,647) | +0.0002 ± 0.0003 | +0.0002 ± 0.0003 |

The rank candidate shows the same pattern: +0.0084 → −0.0004 at 5-6 known.

### All coverages: 36,908 validation matches, rows built with `build_match`

The table above is the gate's population (coverage ≥ 5). That leaves out the
lobbies where the fallback does the most work, with 0-4 known players. So
both models were also run without `--matrix` and with `--min-coverage 0`.
Same checks: max |diff| 0, and max |dp| ≤ 1.7e-16 on 100 matches.

| mode | fallback | incumbent | cand-rank |
|---|---|---|---|
| training path (log loss) | | 0.6897 | 0.6887 |
| no-fetch | off | +0.0052 ± 0.0020 | +0.0049 ± 0.0021 |
| no-fetch | **on** | **+0.0002 ± 0.0003** | **+0.0000 ± 0.0004** |
| no-fetch | on − off | −0.0050 ± 0.0018 | −0.0049 ± 0.0018 |
| enemy-miss | off | +0.0040 ± 0.0009 | +0.0038 ± 0.0009 |
| enemy-miss | **on** | **+0.0002 ± 0.0002** | **+0.0001 ± 0.0002** |
| enemy-miss | on − off | −0.0037 ± 0.0008 | −0.0037 ± 0.0008 |
| all-fetched (imputed) | off = on | +0.0002 ± 0.0001 | +0.0002 ± 0.0001 |

**In the 4,259 matches with 0-4 known players** (incumbent, ± match SE):
- **no-fetch:** +0.0302 ± 0.0038 off, +0.0027 ± 0.0009 on;
- **enemy-miss:** +0.0223 ± 0.0032 off, +0.0017 ± 0.0008 on.

The rank candidate is the same: +0.0305 → +0.0025 and +0.0225 → +0.0016.

**A small residual cost remains there.** With few donors, the lobby mean is
a rougher guess than the target tier. It is still about a tenth of the
zero-tier cost, so the default holds on this population too.

**The rank edge** (cand-rank minus incumbent, coverage ≥ 5) is:
- −0.0011 on the training path;
- −0.0013 (no-fetch) and −0.0012 (enemy-miss) with the fallback on;
- −0.0011 all-fetched.

Every SE is 0.0004 by day and 0.0003 by block. The fallback does not change
the comparison.

**What this does and does not show.**
- **What it removes.** The fallback takes out the zero-tier damage when
  fetches do not land, the only measured source of live skew. It brings the
  no-fetch and enemy-miss paths back to the training path within one SE.
- **Not a model gain.** The slightly negative "on" cells are within one SE of
  0 and are not claimed as one.
- **Where the truth comes from.** The replay's never-seen players are crawl
  players whose true tier is the target row. Their lobby-mean tier is close
  because matchmaking is. A real stranger's lobby should be similar, but that
  is not measured.
- **Account level.** Still from the store. The core-game payload's
  `PlayerIdentity.AccountLevel` (option (a)) is still unused, and the
  investigation found it worth almost nothing (L_cl vs L, −0.0002).

**Outputs.** In `D:/valwr/models-epoch1-stamped/liveskew/fallback/`:
- `{incumbent,cand-rank}{,-cov0}/summary.json`;
- `per_match.parquet`;
- `replay.log`;
- `*.out`.

Reproduce:

```
bash D:/tools/bin/with-bench-lock.sh .venv/Scripts/python.exe tools/backtest_live.py \
    --model D:/valwr/models-epoch1-stamped/incumbent/model.joblib --replay \
    --matrix D:/valwr/data/epoch1-stamped/features-v1.parquet --check 300 \
    --out D:/valwr/models-epoch1-stamped/liveskew/fallback/incumbent   # about 8 min
```

For cand-rank, use the `cand-rank` bundle with `features-v1+rank.parquet`.

## Reproduction

```
bash D:/tools/bin/with-bench-lock.sh .venv/Scripts/python.exe \
    D:/valwr/models-epoch1-stamped/liveskew/liveskew.py            # parts A and B, about 5 min
bash D:/tools/bin/with-bench-lock.sh .venv/Scripts/python.exe \
    D:/valwr/models-epoch1-stamped/liveskew/liveskew2.py --partA   # section 3.4 paths
```

The scripts read only through `holdout.open_development` and assert that every
match is before `HOLDOUT_START`. Outputs go to
`D:/valwr/models-epoch1-stamped/liveskew/` (`liveskew.log`, `results.json`,
`per_match_A.parquet`; `run2/` for 3.4).

Sources for section 2:
- <https://valapidocs.techchrism.me/endpoint/pre-game-match>
- <https://valapidocs.techchrism.me/endpoint/current-game-match>
- <https://valapidocs.techchrism.me/endpoint/player-mmr>
- <https://valapidocs.techchrism.me/endpoint/presence>
- <https://tracker.gg/valorant/articles/valorant-live-match-party-indicators>
