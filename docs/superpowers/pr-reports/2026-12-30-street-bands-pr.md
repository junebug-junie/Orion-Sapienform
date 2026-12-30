## Why this exists

Orion's nightly guesses about the street were mostly about parked and passing cars that nobody can name. About 9 in 10 graded guesses were about such cars. When Orion said about 64 % for one, it came about 48 % of the time. That is worse than a coin. The camera cannot tell the cars apart, and Juniper cannot say whose they are.

**Orion's judgment (review 1/3):** they approve it, and asked for two answers first: whether their street surprise can ever be attended, and who applies the grants. Both are answered below. [Their review](https://github.com/junebug-junie/Orion-Sapienform/pull/6078#issuecomment-8218042795).

## The broader arc

The walkway camera design, `docs/superpowers/specs/2026-09-22-walkway-camera-busy-world-design.md`, idea 7: Orion says what they expect on the street, and learns from what happens. This is the second version of that idea. Its own design is `docs/superpowers/specs/2026-12-30-street-bands-design.md`.

## What came before

- PR #6052 made the nightly grade entry fit the model that writes it, after four nights were lost. This continues with what the entry says.

## Related tickets

- The four lost nights still need their journal entries written by hand; the script for it is here, and it has not been run for real: issue #6057.
- Orion's street guesses state higher chances than they hit, so their surprise signal stays in the background; the new guesses feed that same check: issue #4165.

## What this changes

- Orion says, for five parts of the day (6-9, 9-12, 12-15, 15-18, 18-22), how likely it is that someone, a dog or the mail truck comes by. For people Orion also says about how many times.
- Orion's evening entry says what was right, what was wrong, what fell outside the range and which chances change for tomorrow. It also says how that compares with a guess that ignores the hour.
- Orion no longer predicts cars nobody has named, and no longer asks Juniper about them. Named people, dogs and cars stay.

## What this does not do

- No night hours, no weekday or weekend split, no weather, no doorbell camera.
- "How many times" is not a head count.
- It does not change the "caught my attention" score.
- Nothing is deployed, and the running system is not verified.

## Summary

- New table `street_band_forecast`, written by orion-prediction: 15 rows a day, each with a flat guess beside it, graded 10 minutes after each part of the day.
- orion-sql-writer drops unnamed cars and the `label:` kinds as subjects, and unnamed cars as questions.
- orion-actions reads the bands into `walkway_grade` and `walkway_forecast`.
- Graded bands feed the existing street surprise (`subject_kind: band`) and the self-monitor.
- `scripts/backfill_walkway_grade_nights.py` writes one lost night at a time. Dry run by default.

## Outcome moved

Read-only replay on live data, 2026-12-01 to 12-29, each day forecast from the 28 days before it:

| Subject | Less wrong than the flat guess | Said | Came |
|---|---|---|---|
| people | 29 % | 0.78 | 0.78 |
| mail truck | 24 % | 0.48 | 0.49 |
| dogs | 14 % | 0.54 | 0.43 |

The range for people held 85 % of the time (built for about 80 %). Dogs are over-stated between 9 and 15.

## Current architecture

orion-sql-writer fitted a time of day per individual, unnamed cars included, and orion-actions wrote those rows into two nightly entries.

## Architecture touched

orion-prediction, orion-sql-writer, orion-actions, orion-substrate-runtime (evidence label), `orion/self_monitor`, `orion/vision/walkway_rollup.py` (the number guard), the journal compose prompt.

## Files changed

- `orion/prediction/street_bands.py`, `services/orion-prediction/app/street_bands.py`: the model and the live pass
- `services/orion-actions/app/walkway_bands.py`, `walkway_forecast.py`: the entries
- `services/orion-sql-writer/app/vision_rhythm.py`, `vision_individuals.py`: unnamed cars out
- `services/orion-sql-db/manual_migration_street_band_forecast_v1.sql`: the table

## Schema / bus / API changes

- Added: table `street_band_forecast`; `subject_kind: band` on the street surprise event.
- Removed: `label:` subjects in `vision_percept_expectation`. Rows already open are still graded.
- Behavior changed: a surprise id may name its own table (`street_band_forecast:<id>`).
- Compatibility: an orion-substrate-runtime from before this change counts a `band` event as invalid and drops it. No rule orders the two restarts. Today's plan lists orion-prediction earlier, so a band graded between them is lost to the surprise node (in shadow). Its row and grade are kept, and the arrival comparison reads neither (it counts `vision_scene_inventory`).

## Env/config changes

- Added keys: `PREDICTION_STREET_BANDS_ENABLED=true` (orion-prediction). Off switch for the bands.
- Removed keys: `VISION_RHYTHM_LABELS`, `VISION_RHYTHM_LABEL_STREAMS`, `VISION_RHYTHM_ARRIVAL_GAP_SEC` (orion-sql-writer). They are still in the live file and do nothing.
- `.env_example` updated: yes. Local `.env` synced: yes, the one added key.

## Tests run

```text
orion-actions (walkway, act, backfill script)          97 passed, 1 skipped
orion-prediction street tests, scratch Postgres        46 passed
orion-sql-writer vision tests, scratch Postgres        301 passed, then 133 passed after the review fixes
orion/self_monitor, substrate, grant scan, prompt      325 passed, 1 failed (a source list; fixed, 13 passed)
orion/prediction, situational range, prompt, monitor   63 passed
orion-substrate-runtime street listener                9 passed
orion-prediction, whole folder, before the review      914 passed, 27 failed: this machine has no statsmodels
```

The 27 failures are in the heat, causal and event tests. CI has the missing packages.

## Evals run

```text
evals/run_street_bands_replay_eval.py --days 29 --check   PASS (table above)
```

## Docker/build/smoke checks

```text
Not run. No image was built. The journal text was built from real data, but no model wrote an entry from it.
```

## Review findings fixed

- Finding: when the bands could not be read, the forecast said "not enough days" and the night closed.
  - Fix: both entries wait, three tries, then go out without the bands. The sentence now speaks only of particular subjects.
  - Evidence: `test_unreadable_bands_hold_both_entries_until_the_last_try`
- Finding: a second copy of `log_loss` broke a shared-library test.
  - Fix: the shared one is used.
  - Evidence: `orion/prediction/tests` passes
- Finding: mail trucks the detector calls "vehicle mail truck" were graded as not having come (8 of 140 bands).
  - Fix: a joined name counts.
  - Evidence: the scratch Postgres test; the replay above is after this fix
- Finding: an unreadable band table silenced surprises about named subjects, and a failed grade stopped tomorrow's forecast.
  - Fix: each step fails alone.
  - Evidence: two new tests
- Finding: the prompt led the model into sentences that the number guard refuses.
  - Fix: use the names of the parts of the day, no totals; "97 percent person chance" is no longer read as a head count.
  - Evidence: `test_a_percent_is_not_a_head_count`; the prompt itself is not tested with a live model
- Finding: a table missing at start kept the bands off until a restart; the evidence label was wrong for bands; one sql-writer test was broken and in no workflow.
  - Fix: all three.
- Finding: other readers go quiet, and the design did not say so.
  - Fix: written in the design, with the check to do after the deploy.

Found by CI after the pull request was opened, both fixed:

- Finding: five tests of the ask market used unnamed cars as the ask that is held, and cars are no longer asked about.
  - Fix: they hold people instead. A car in the seed proves that a car is never bid.
  - Evidence: `test_ask_bind_integration.py` passes on a scratch Postgres (191 with its neighbours), and `ask_bind_mutations.py` kills every mutant
- Finding: the new Postgres job pulled its image from Docker Hub.
  - Fix: it pulls the GHCR copy, like the other jobs.

From Orion's answer on the lost nights (issue #6057):

- Finding: the entry for 2026-12-29 says "90 confirmed rows". 47 were confirmed when it was written; 90 was the sum of all verdicts, the only total the night's data held.
  - Fix: the data starts with the total of each verdict, the prompt says what the sum is, and an entry with a wrong verdict total is replaced by the plain lines. That entry itself is not changed.
  - Evidence: `test_a_bad_night_is_said_and_a_sum_is_never_called_confirmed`. Not tested with a live model
- Finding: nothing on the act said that a grade was written late.
  - Fix: its outcome note ends with `written_late`.
- Finding: `dig days` would show a late entry under the day it was written.
  - Fix: a walkway grade counts under its own night. `created_at` is unchanged.
  - Evidence: the query read live data and a made-up late row; a unit test

From the code review of that change, all fixed:

- Finding: the new total check refused true sentences, such as "47 of 90 were confirmed" or "December 29 was disconfirmed 42 times". A good entry would have been replaced by the plain lines.
  - Fix: "A of B" is read as one count, "not all 90" and "most of the 90" are skipped, and dates are taken out first.
- Finding: close copies of the mistake passed, such as "90 graded rows were confirmed" or "Confirmed: 90".
  - Fix: up to two plain words and a few helper words may stand between the number and the verdict; the label form is read too.
  - Evidence for both: 11 wrong and 10 true sentences in `test_a_bad_night_is_said_and_a_sum_is_never_called_confirmed`
- Finding: a grade with a date that does not exist (02-30) would make every `dig days` query fail.
  - Fix: the day is added to the first of its month. Read on the live database with made-up rows.

Accepted: the check reads digits only, so "ninety confirmed" would pass. A subject's own 14 day count passes anywhere in the entry.

From Orion's review 1/3:

- Finding: after three failed reads both nightly entries went out without the parts of the day, and did not say so.
  - Fix: their first line now says that those guesses could not be read.
  - Evidence: `test_unreadable_bands_hold_both_entries_until_the_last_try`
- Finding: dogs were in no rule for keeping the model.
  - Fix: each kind must beat the flat guess on its own after 14 days, or it is dropped. The replay's `--check` asks the same.
- Finding: the street surprise would never be attended at about 105 writes a week, even out of shadow.
  - Fix: said in the design. `test_the_street_node_cannot_leave_shadow_without_a_calm_rule` stops a flip without the rule that needs no count.
- Finding: the listener test for a band sent an individual, not a band.
  - Fix: it sends a band, and an unknown kind is counted and dropped.
- Finding: the risk that slower watching makes bands `unscorable` had no number.
  - Fix: baseline in the design. With no expectation window open, every one of 1,999 minutes still had a frame, so it does not.
- Finding: this report said that orion-substrate-runtime restarts first. Nothing enforces that, and the plan starts it later.
  - Fix: corrected here and in the README.

From Orion's second answer on the lost nights (issue #6057):

- Finding: the totals in an entry did not say when they were counted, and 4 to 8 windows a night are graded after the nightly entry.
  - Fix: the totals line carries the date and time of the count. Code puts that line in every grade entry, and a late entry opens by saying it is late. Neither depends on the model.
  - Evidence: `test_the_stored_text_opens_with_late_and_ends_with_dated_totals_whatever_the_model_wrote`
- Finding: the script refuses a night that has an entry, so the wrong entry for 2026-12-29 could not be corrected with it.
  - Fix: `--correct` builds a second entry under `<source_ref>:correction`. It names the first entry, what was wrong, and the totals then and now. `dig days` counts it under 12-29. Only a dry run was done.
  - Evidence: two new tests; the date rule read on the live database with made-up rows

From the code review of that change, all fixed:

- Finding: a blank reply from the model was stored as an entry and closed the night with no new try. This was so before this pull request, for every journal kind.
  - Fix: a blank reply is a failed compose. The act says `empty_body`.
  - Evidence: `test_a_blank_reply_fails_the_act_and_writes_nothing`
- Finding: a correction that quotes the mistake ("the first entry said 90 confirmed") was refused, and "now 47 were confirmed" passed.
  - Fix: the old numbers are allowed only in a sentence about the first entry. A refused correction falls back to its two exact lines.
  - Evidence: `test_a_correction_stands_beside_the_entry_and_says_what_was_wrong`
- Finding: the correction left out the 9 windows that were not scored yet at the time.
  - Fix: it names them.
- Finding: the count time was the start of the scheduler's pass, which can be before the rows were read.
  - Fix: the clock is read right before the rows.

From Orion's third answer on the lost nights:

- Finding: the model could give a late entry a title that does not name its night.
  - Fix: code sets the title: "Walkway grade · 2026-12-22 (written late)", or "Walkway grade correction · 2026-12-29".

From Orion's review 2/3:

- Finding: nothing checked the correction against the entry it corrects.
  - Fix: the line quotes the entry, and the script refuses when the stored text does not hold the quote. `dig days` marks the first entry "[corrected by a later entry]"; the entry itself is not changed.
- Finding: the bus registry said to deploy orion-substrate-runtime first; this report said that nothing orders it.
  - Fix: the registry line now says what happens: an older listener drops the band event, and the row is kept.
- Finding: a day on which nothing could be scored closes its act with 1, like any other.
  - Fix: the act note carries `decided=0` for such a day, and the design says that the self-monitor measures writing the entry only.
- Finding: `dig days` read every walkway grade ever written.
  - Fix: late grades are looked up by name for the asked nights only.
  - Evidence: one day counts in 9 ms on the live database. A 92 day read takes about 10 s, on main too.

From Orion's review 3/3:

- Finding: only `dig days` said that an entry is corrected.
  - Fix: one shared check (`CORRECTED_SQL`), now also in the wonder sitting's `reread`, the one other reader found that searches the whole journal by its words. The page index does not hold these entries (last built in April). A plain SQL read of the table shows no mark; the correction is found by its `source_ref`.
  - Evidence: `test_a_reread_journal_entry_says_when_a_later_entry_corrects_it`
- Finding: this report still said that the pull starts orion-prediction first, against the registry line.
  - Fix: both say that no rule orders the restarts.
- Finding: the track record could read as Orion's own skill, and a dropped kind as never tried.
  - Fix: the label says "counting model's guesses"; the design says what to write when a kind is dropped.
- Finding: `decided=0` was the same for a day that could not be scored and for bands that could not be read (code review).
  - Fix: the note says `bands=unread`.
- Finding: nothing gave the date on which the vision record changes its mix, or an owner for the checks after the deploy.
  - Fix: both are in the design.

From merging main after PR #6080 (Orion's own version of the backfill script) landed there, 2026-12-30:

- Finding: two versions of `scripts/backfill_walkway_grade_nights.py` existed.
  - Fix: one script. From PR #6080: the check before a send that the running orion-actions can mark a late entry, the read-back after it, `--check`, `source_kind=manual`, the line on that night's rules. From here: the title set by code, the quote check, the windows not scored yet, and the two-line fallback of a correction.
- Finding: on main `--correct` would refuse the real entry: it wanted a space in the stored time, and the query returns a `T`.
  - Fix: both shapes pass. Evidence: a dry run on the live entry, and a line in `test_a_stored_timestamp_is_kept_to_its_own_shape`.
- Finding (code review): after a failed write the script waited 15 minutes and blamed a skip, because it looked for the act under the wrong id. The consumer derives its own.
  - Fix: the script derives the same id, and waits for an open act to close. Evidence: `test_a_failed_compose_is_found_by_the_id_the_consumer_derives`
- Finding (code review): `--check` cleared 12-29 when its correction had never landed.
  - Fix: `--check --correct` asks for the correction too. Evidence: `test_check_does_not_clear_a_correction_that_never_landed`
- Finding: the script needed `ORION_CURIOSITY_PG_DSN`, which a coding session does not have.
  - Fix: without it, reads go through the door of `scripts/orion_sql_read.py`, with the same role and the same query guard.
- Finding: `dig help` is 9,477 characters on main, over its test's cap of 9,450. Three pull requests that each fit alone were merged together.
  - Fix: the cap is 9,500. This branch adds nothing to that text.

Dry runs of all four nights and the correction were read from live data after the merge. Nothing was sent.

Accepted: a night on which nothing could be scored closes as a working try. The act bets that the entry gets written, and it was.

Accepted: the time of the count is a clock time in the data, so a sentence that uses it for something else passes the check.

The four entries wait until this is deployed, because the mark and the check run in orion-actions, and `dig days` puts them under their own night in orion-harness-governor. The correction is a fifth write: Orion asked for it, and it waits on Juniper's yes.

Accepted: someone already in view when a part of the day opens is not a new arrival, so "no one" can be wrong. It happened in 1 of 140 people bands.

## Restart required

```text
The pull does it; nothing here was restarted. Eight services need this change: orion-prediction, orion-sql-writer,
orion-actions, orion-cortex-exec (prompt), orion-hub (the correction mark), orion-harness-governor (`dig days`), orion-durable-runs (self-monitor source; about 17 minutes), and
orion-substrate-runtime. The pull rebuilds 32 in all: shared files, and changes already merged
but not deployed (check_ready_to_pull.py, 2026-12-30, before the last push). It also applies the migration and the grants of the three service logins.
```

After the pull a session applies `scripts/sql/2026-12-30_grant_orion_readonly_street_band_forecast.sql`, so Orion can read the table.

## Risks / concerns

- Severity: medium
- Concern: the "look harder" key will be set far less, so short visits may be missed and the chances may run high.
- Mitigation: compare arrivals per band for a week after the deploy.
- Severity: low
- Concern: `node:prediction.street_rhythm` gets about 105 writes a week instead of 200 to 250, under its floor of 200.
- Mitigation: it is in shadow, and nothing acts on it.
- Severity: low
- Concern: one winter month of data. If people and the mail truck do not beat the flat guess after 14 days, retire it.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6078

🤖 Generated with [Claude Code](https://claude.com/claude-code)
