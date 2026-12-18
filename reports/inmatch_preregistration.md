# In-match gate: pre-registration of real attempts

Written 2026-12-18, before any real (non-smoke) gate attempt on either model
kind. Every line of `reports/inmatch_gate_ledger.jsonl` up to this point is
kind `smoke`: known-answer candidates and baseline-only runs.

## What will be judged

| kind | candidate | file | baseline it must beat |
|---|---|---|---|
| match | MA-2 | `valwr/inmatch/candidates/match_ma2.py` | B1 + declared prior, fitted by the gate |
| round | MB-2 | `valwr/inmatch/candidates/round_mb2.py` | the gate's round baseline |

Both were chosen on an inner validation window carved out of training data
(see "The models" in `docs/INMATCH.md`). Neither has been scored on the gate's
validation split.

## Budget

- At most **3 real attempts per model kind**, ever, for this epoch. A crashed or
  unfinished run counts as an attempt.
- Attempt 1 of each kind is the candidate named above, unchanged.
- A later attempt is allowed only for a candidate whose change was decided
  without looking at any gate validation figure other than the verdict lines
  the gate prints. Each later attempt gets an addendum to this file, written
  before it runs.
- The orchestrating session runs the attempts. Builders do not.

## What counts as success

The gate's verdict, nothing else: PASS on every rule of kind A as documented in
`docs/INMATCH.md` at the commit the attempt records. No rule is waived after
the fact, and no figure from a FAIL run is quoted as a result.

## What a PASS does and does not mean

- A PASS says the candidate beats its baseline on development validation data
  under the gate's rules. The simulated false-PASS rate is 3.8% with
  independent days and 16.0% with strongly correlated days (AR 0.7).
- It is not a claim about the sealed data. That needs the separate sealed
  scorer and its own pre-registration.
- MA-2 needs per-round economy and stats that the live game client does not
  expose mid-match; a PASS is an offline result. MB-2 is offline only.

## A rule that changed after a candidate was seen to fail it

Disclosed so the change cannot be mistaken for moving the goalposts.

- A review found that a rejected design (MA-3) read the all-zero economy of
  unplayed "phantom" rounds after a surrender as a match-over flag (average
  winner probability 0.974 at those states against 0.891 once fixed).
- The first guard overwrote the phantom round's economy and required
  predictions not to move. On a synthetic world MA-2, which is honest but reads
  round-start economy, moved in 3.6% of random overwrites, about a 58% chance
  of failing per run. No model can pass that test without reading the
  same-round `post_played` column, which it is not allowed to read.
- The rule was therefore replaced, before any real attempt, by removal: the
  gate drops every unplayed round from candidate inputs and from the judged
  states (`gate.PHANTOM_FILTER`). MA-2 was refitted on played rounds only. Its
  inner-validation gain over B1 + prior was +3.72 ± 0.46 (×10⁻³ log loss, close
  states) before the change and +3.71 ± 0.46 after.

## Conditions for running an attempt

1. Working tree clean; the ledger line records the true commit.
2. Full test suite green at that commit: 0 failed, 0 unexplained skips.
3. The prior manifest regenerated at that commit and not `dirty`.
4. Refit-and-reproduce rehearsal for the candidate passes against the gate's
   current `training_inputs` and `disguise`.
5. Outside 02:00–08:30; round-kind attempts with nothing else heavy running.
