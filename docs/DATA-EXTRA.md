# Extra data: deeper per-player history, kept apart from the crawl

`tools/fetch_extra.py` and `valwr/extra/` collect per-player history for a
seeded sample of training-slice lobbies, into a store of their own under
`D:/valwr/data/extra/`. Nothing here writes to the crawl database. Whether the
data improves the pre-match model is a separate question, to be answered later
under the project's gate. This document covers what is collected, why, and the
rules for using it.

## Why this data, and not more of the same

Measured on 1,000 random training-slice lobbies (10,000 player slots) through
a read-only connection, counting each player's competitive matches stored
before the lobby's start:

| prior competitive matches in the crawl database | share of player slots |
|---|---|
| 0 | 32.8% |
| 1-4 | 32.6% |
| 5-9 | 14.9% |
| 10-19 | 13.0% |
| 20-49 | 6.3% |
| 50 or more | 0.5% |

The median is 2. In 83% of lobbies at least one player has no stored history
at all. The crawl collects many matches but little *history* for each player
in them, so another crawl of the same kind adds lobbies without adding depth.

## What is fetched

The source is the HenrikDev OpenAPI spec (`https://api.henrikdev.xyz/openapi.json`,
v4.6.0, read 2026-12-17). Two endpoints are used, and both return a player's
whole stored history in one call when `size` is left out:

| kind | endpoint | per item | measured |
|---|---|---|---|
| `stored` | `GET /valorant/v1/by-puuid/stored-matches/{region}/{puuid}?mode=competitive` | match id, `meta.started_at`, map, season, the player's own team, agent, tier, level, score, K/D/A, head/body/leg shots, damage made/received, round score per team | about 1-1.4 quota units per call (the crawler's v4 matchlist costs about 10) |
| `mmr` | `GET /valorant/v2/by-puuid/stored-mmr-history/{region}/{platform}/{puuid}` | match id, `date`, `elo`, `rr`, `last_change`, `tier`, `tier_before_update`, `rr_before_update`, `afk_penalty`, `rr_penalty`, derank protection, placement flag | same |

`date` on an MMR entry is the match's start time. It equals `meta.started_at`
to the second on all 105 entries where both endpoints carried the same match.

The fetcher does not use these:

- **`/v3/by-puuid/mmr` and the other current-rank endpoints.** They describe
  the player today, which is the future of every training match. They are
  useful for the live view only and must never become training features.
- **Deep paging of the v4 matchlist (`start=`).** Pages run backwards from
  today at about 10 quota units each. A training target from August 2026
  would first need every match the player has played since, paid page by page.
  That is infeasible at this key's quota.
- **Non-stored `/v2/by-puuid/mmr-history`.** It fans out to Riot and holds only
  recent entries.

### Coverage, from the first 12 pilot lobbies (121 players; indicative only)

Items dated before each player's earliest target in the plan:

| kind | median per player | 50 or more | none |
|---|---|---|---|
| `stored` | 135 | 61% | 0.8% |
| `mmr` | 20 | 36% | 46% |

- **`stored` reaches far back.** Per-lobby medians ran from 14 to 2,878. In
  6 of the 12 lobbies every player had 50 or more. Even the thinnest lobby's
  median, 14, is far above the crawl database's median of 2.
- **`mmr` is uneven.** For many players Henrik's stored MMR history starts in
  October 2026, so it holds nothing before an August or September target. 94%
  of the pilot's targets fall before 2026-10-15. Other players have hundreds
  of earlier entries. So MMR history is fetched only where it can reach
  before the target: every validation lobby, and training lobbies starting on
  or after 2026-10-01 (`plan.MMR_FROM`). The pilot's first night also fetched
  it for its first 100 lobbies, to measure this; those records are kept.

`python tools/fetch_extra.py status` reports the current coverage: the median
number of items before each player's target, and the shares with 50 or more
and with none.

## Rules for building features from it

1. **Strictly earlier items only.** Use an item only if its own date
   (`started_at` for `stored`, `date` for `mmr`) is strictly before the target
   match's start.
2. **Never use the target's own MMR entry.** An entry's `rr`, `elo`, `tier`
   and `last_change` are values *after* its match, and `last_change` gives
   away the result. Exclude the target's `match_id` as well as applying rule 1.
   The rank entering the target is the post-match `rr`/`elo`/`tier` of the
   player's previous entry, which is also what the live path can see. Do not
   read the target entry's `rr_before_update`, even though it is pre-match: it
   lives on a row that holds the result.
3. **No current-state values.** The store holds none, and none may be added.
4. **Keep it out of the crawl database.** This is a different sampling
   process. The prospective holdout is defined by what the normal crawl
   collects, and the fingerprints of builds in progress depend on the crawl
   tables. Join extra data in at feature-build time, from its own files.
5. **Per target, strictly before.** A player stored for several lobbies is
   stored once, cut at the latest of them. Build each target's features from
   that player's items dated strictly before *that* target's start; the
   journal line's `targets` and `export`'s `targets.parquet` list every
   (lobby, start) per player.

## The queue

The fetcher works through the plans in `queue.json`, in order, lobby by lobby:

1. **`plan.json`, the training pilot.** 2,000 lobbies before `TRAIN_END`
   (seed 20261217).
2. **`plan-validation.json`, the validation plan.** 3,000 lobbies from
   [`TRAIN_END`, `VAL_END`), 125 from each of the 24 days (seed 20261218).
   It is chosen without reading any result. The only columns read are match
   id, start time and mode from `matches`, and match id, puuid and team from
   `match_players` (`plan.VALIDATION_COLUMNS`). Each read is bounded in SQL
   to one day inside the slice. A lobby qualifies if it is competitive with a
   five-a-side roster. Lobbies the gate later finds ineligible, for example
   with no winner or a quality flag, simply go unused.
   `test_the_validation_read_touches_only_the_allowed_columns` checks every
   statement SQLite ran, with its bound values.
3. **`plan-train-batch-NNNN.json`, further training lobbies.** 2,000 at a
   time, in one seeded order (seed 20261219), skipping every lobby already
   planned. When the queue is done, the fetcher queues the validation plan if
   it is missing, else the next batch, and carries on until the slice runs
   out.

`tools/fetch_extra.py queue-validation` adds the validation plan by hand. A
player claimed by an earlier lobby is fetched there, but with the cut of their
latest planned lobby. A player whose stored cut is earlier than a newly queued
lobby needs is fetched again.

## Pruned per lobby, before anything is written

A player's history runs up to the day it is fetched, so it carries results of
matches after their planned lobbies, including validation, test and holdout
matches. Each body is pruned before anything is written, raw bodies included.
Only items dated strictly before the player's cut survive. The cut is the
start of the player's latest planned lobby. Nothing dated at or after
`VAL_END` can be written whatever a plan says: `store.prune` refuses a cut
past `HARD_CUT`. The lobby the cut is set at is also dropped by match id,
whatever its date. This is a second guard: on the pilot's first night, every
target's own item, 534 `stored` and 110 `mmr`, was dated exactly at the
lobby's start. If a refetch for a later lobby fails, the journal line keeps
the earlier body (`previous_ok`), which is still valid for the earlier
lobbies. The journal keeps only counts (`n_dropped_late`). So the
pack bodies are the API's JSON minus those items, not byte-for-byte
responses. Undated items are dropped too. `iter_items` asserts the cut again
on read.

The pilot's first night was written with the older rule, cut at `TRAIN_END`.
The first run of this version re-prunes those records to each player's own
cut from the stored bytes, without sending a request, and journals the new
record (`repruned_from`). The superseded bytes, all from before `TRAIN_END`,
stay in their pack until `tools/fetch_extra.py compact` copies the live
records to fresh packs. `compact` moves the old packs and journal aside, to
`packs-superseded-*` and `checkpoint-superseded-*.jsonl`, for the owner to
delete. It deletes nothing itself.

## Store layout

```
D:/valwr/data/extra/
  plan.json            the training pilot: match id, start, ten puuids. No results.
  plan-validation.json the validation plan (same fields)
  plan-train-batch-NNNN.json  further training batches
  queue.json           the plans in fetch order, and the next batch number
  checkpoint.jsonl     one line per finished request (cut, targets, counts); the resumable state
  packs/raw-NNNN.pack  length-prefixed zlib JSON, pruned; rotated at ~256 MB
  fetch.log            progress, one line per lobby
  fetch.lock           pid of the running fetcher
  items/               parquet parts from `export` (stored/, mmr/, targets.parquet)
```

The store is plain files rather than SQLite. `test/test_holdout.py` fails any
module that opens a database outside its guarded and exempt lists, and only
the owner can add an exemption. Every plan is chosen through
`holdout.open_development` (read-only), bounded again in SQL: training plans
by `started_at < TRAIN_END`, the validation plan by one day of
[`TRAIN_END`, `VAL_END`) per read.

## Running it

```
python tools/fetch_extra.py prepare --lobbies 2000   # once; refuses to overwrite a plan
python tools/fetch_extra.py queue-validation         # add the validation plan (else queued automatically)
python tools/fetch_extra.py run --dry-run            # every guard, no request, nothing written
python tools/fetch_extra.py run                      # fetch the queue; resumes from the journal
python tools/fetch_extra.py status                   # per-plan progress, coverage, running pid, last log line
python tools/fetch_extra.py export                   # parquet parts under items/
python tools/fetch_extra.py compact                  # only while no run holds the lock
```

To run it detached without a console window:

```
Start-Process .venv\Scripts\pythonw.exe -ArgumentList '-u','tools/fetch_extra.py','run' -WindowStyle Hidden
```

**Status in one line** (PowerShell, from anywhere):

```
& "C:\Users\Fahran\projects\valorant-winrate-predictor\.venv\Scripts\python.exe" "C:\Users\Fahran\projects\valorant-winrate-predictor\tools\fetch_extra.py" status
```

### The scheduled task

The task named "valwr extra fetch" starts the same self-stopping run daily at
08:35 and at logon. It uses a hidden window (pythonw), below-normal priority
and a single instance (`IgnoreNew`; the lock file also refuses a second
copy). A start inside 01:30 to 08:30, or while another valwr fetcher runs, is
refused and exits. It does not touch "valwr nightly crawl". Register it from
a PowerShell prompt as the owner:

```
$repo = "C:\Users\Fahran\projects\valorant-winrate-predictor"
$action = New-ScheduledTaskAction -Execute "$repo\.venv\Scripts\pythonw.exe" -Argument "-u tools\fetch_extra.py run" -WorkingDirectory $repo
$triggers = @((New-ScheduledTaskTrigger -Daily -At 08:35), (New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"))
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable -Priority 7 -ExecutionTimeLimit (New-TimeSpan -Hours 18) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName "valwr extra fetch" -Action $action -Trigger $triggers -Settings $settings -Description "valwr extra history fetch (docs/DATA-EXTRA.md); stops itself by 01:27, never runs 01:30-08:30"
```

Check it, and confirm the crawler's task is untouched:

```
Get-ScheduledTask -TaskName "valwr extra fetch", "valwr nightly crawl" | Get-ScheduledTaskInfo
```

Remove it:

```
Unregister-ScheduledTask -TaskName "valwr extra fetch" -Confirm:$false
```

Task Scheduler priority 7 is below normal. The fetcher also lowers its own
priority on start.

**Stopping.** Create `D:/valwr/data/extra/STOP`. The fetcher stops before its
next request, and the file must be deleted before the next run. Killing the
process is also safe: the journal is written after each body, so the request
in flight is simply fetched again.

### Guards

- **Quiet hours.** It refuses to start between 01:30 and 08:30 local time,
  when the nightly crawler owns the key. It stops itself at 01:27.
  `--until HH:MM` can only bring the stop earlier.
- **Other fetchers.** It refuses to start, and stops, if any other valwr
  process that fetches is running: `valwr.collect`, `valwr.dash`, `valwr.live`,
  `valwr.check`, `replay_mine`, or another live `fetch_extra run`. `status`,
  `export`, `queue-validation` and `--dry-run` are safe to run alongside it.
  A scheduled start refused this way waits for the next 08:35 or logon. The process list is
  re-read every two minutes. If the list cannot be read, it stops.
- **The game.** It stands aside while VALORANT runs, as the crawler does, so
  the dashboard has the quota.
- **Rate.** Requests go through the project's `HenrikClient` and `TokenBucket`.
  The fetcher also adds a ceiling of the limiter's `effective_per_minute`
  (27/min on the basic tier, 90% of the configured 30). The server's window
  for this key reported 60 a minute, and these cheap calls would otherwise have
  run at about 40 a minute. On a 429 it penalises the limiter for
  `Retry-After` and retries the same item. It stops after 3 consecutive 429s,
  5 consecutive network failures, or 10 consecutive failed requests. A 404
  (nothing stored for that player) is final. Other errors are retried up to 3
  attempts across runs.
- **The desktop.** It runs as one process at below-normal priority, using
  about 60 MB.

## Unused fields already in the crawl's raw responses

Option (c) costs no requests: these fields are already in `raw_response` and
need a re-parse, not a fetch. Rates below come from 205 competitive matches in
24 pre-boundary responses spread across the raw table:

| field | present | signal |
|---|---|---|
| `players[].behavior.afk_rounds` | 100% | above zero for 0.8% of players; 7.3% of matches have at least one AFK player |
| `players[].behavior.rounds_in_spawn` | 100% | above zero for 1.3% of players |
| `players[].behavior.friendly_fire` | 100% | none seen in the sample |
| `rounds[].stats[].was_afk / received_penalty / stayed_in_spawn` | 100% | per round |
| `players[].session_playtime_in_ms` | 100% | session length; a tilt or fatigue proxy |
| `players[].economy.spent / loadout_value` | 100% | |
| `metadata.party_rr_penaltys[]` | 100% | non-zero in 5.9% of matches |
| `players[].performance` (score, breakdown, grade) | only in the newest responses | none in the 24-response sample; seen in one November response |
| `metadata.premier` | null in every sampled match | |

A player's AFK and penalty record from *earlier* matches is a legitimate
pre-match feature. The AFK flags of the target match itself are post-match
information and must not be used. MMR entries also carry `afk_penalty` per
match.
