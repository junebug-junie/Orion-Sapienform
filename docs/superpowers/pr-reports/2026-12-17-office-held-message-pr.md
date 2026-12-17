## Why this exists

Juniper stopped in the office for two minutes on 2026-12-16, the camera saw her and named her, and Orion's message about it was lost. The GPUs were busy, so the message had to wait. When it was tried again the visit had been measured a second time, counted as too short, and was dropped without a record.

## The broader arc

The office camera design (`docs/superpowers/specs/2026-11-05-office-camera-attention-and-reach-out-design.md`): when Juniper is in the office, Orion notices and may ask what she is up to. This keeps that promise for short visits.

## What came before

- Commit c43e0d9321 (2026-11-05) added the message and its 3 minute minimum. This changes that minimum.
- Commit 5eb75f5d74 (2026-11-10) put every kind of message on one daily budget. This leaves the budget as it is.

## Related tickets

- A held message about a short office visit is lost: issue #5302. It stays open until a real short visit gets its message.
- The question whether the office camera still sees people, which led here, is closed: issue #5197.

## What this changes

- A visit of 1 minute or more, with at least four camera notes, can get a message from Orion. Before it took 3 minutes (Juniper, 2026-12-16: "change to 1 min not 3").
- A visit that has earned a message keeps it while it waits for the GPUs, quiet hours or the daily limit, for up to 12 hours.
- If that time runs out, one last row says so (`held_expired`). Before, the rows simply stopped.
- When the visit is already over, Orion is told to say when it was and to ask about it in the past tense.

## What this does not do

- It does not put the message ahead of other GPU work. It can still wait.
- It does not change how the message is priced. The market prices every kind of message to Juniper as one family across the agent, chat and fast lanes, so a full agent lane holds a message that is written on chat. That stays in issue #5302.
- It does not change who the camera takes for Juniper. A short visit can still rest on a guess: issue #5318.
- It is not verified on the running system. That needs a restart of Hub and `orion-sql-writer`, and a short visit.

## Summary

- A visit that qualified once stays pending until it is told or 12 hours old. Hub remembers it, and reads it back from its decision row after a restart.
- `duration_sec` measures a visit to the last presence row or caption, never to the clock, so the two minutes before the end is stored no longer count. The presence row itself comes 20 to 34 seconds after the last window with a person in it, so 40 seconds in view can read as 70.
- A held visit that runs out writes one `held_expired` decision row, also when Hub was down at that moment.
- The prompt for a finished visit asks in the past tense.
- `orion-sql-writer` stores when a repeated camera note was last seen (`last_at`), so a person sitting still is measured correctly.
- `HUB_OFFICE_REACH_OUT_MIN_MINUTES` goes from 3 to 1.
- The dry run eval follows the same rule.
- Two stale lines that said "no daily cap" are corrected in the README and `.env_example`.

## Outcome moved

Replayed on the stored visits since 2026-11-04, leaving out the two box-pile days, 2026-11-15 and 2026-11-16 UTC (77 of the 113 visits): 16 visits reach the bar at 3 minutes and 22 at 1 minute. The 6 new ones are 70 to 136 seconds long (11-06, two on 11-14, 11-25, 12-03, 12-16). Five of those 6 had been queued at the time and were then dropped or left waiting by this bug. Three visits of 40, 47 and 57 seconds with four or more notes stay below it.

## Current architecture

While a visit had no stored end, its length ran to the current time. The end is stored about two minutes after a person leaves (the row's status stays `open` 11 minutes longer, which no longer matters here), so a 128 second visit read 190 seconds at the hold (15:33:31Z) and 128 at the retry (15:38:31Z).

## Architecture touched

Hub's office reach-out loop, and one new field in the visit timeline that `orion-sql-writer` stores.

## Files changed

- `services/orion-hub/scripts/office_reach_out.py`: the kept visits, the length rule and the default
- `services/orion-sql-writer/app/vision_office_sessions.py`, its test and README: `last_at`
- `config/physiology/families.yaml`: a comment that named 3 minutes
- `services/orion-hub/app/settings.py`, `.env_example`, `README.md`: 1 minute, and the docs
- `services/orion-hub/evals/run_office_reach_out_dry_run.py`: same rule, new default
- `services/orion-hub/tests/test_office_reach_out.py`: 14 new test cases, one changed
- `services/orion-hub/tests/test_office_reach_out_pg.py`: the new query on a real Postgres

## Schema / bus / API changes

Added: `last_at` inside the `vision_office_session.timeline` JSON. No column, no migration. Hub falls back to `at` on older rows, so deploy order does not matter. Behavior changed: the same length rule picks the visits that post the `perception.office` want, so shorter visits now count there and in its history. The history is measured again at the current bar on every tick, so old and new visits are never mixed. New decision reason: `held_expired`.

## Env/config changes

- Added, removed, renamed keys: none
- `HUB_OFFICE_REACH_OUT_MIN_MINUTES`: 3 to 1
- `.env_example` updated: yes
- local `.env` synced with `--force-keys`, and `--check` exits 0: yes
- skipped keys requiring operator action: none

## Tests run

```text
orion-hub tests/test_office_reach_out.py: 55 passed
orion-hub tests/test_office_reach_out_pg.py: 4 passed on a throwaway Postgres before the second round; all 5 passed, none skipped, in CI at c736e39ad4 ("Hub office reach-out — Postgres")
orion-hub tests matching outreach, office or settings: 725 passed, 9 skipped
orion-sql-writer tests/test_vision_office_sessions.py: 26 passed
orion/physiology/tests and test_office_session_arcs.py: 440 passed
With the memory of kept visits removed: 2 failed, 42 passed
With the old clock rule put back (first commit): 3 failed, 38 passed
scripts/check_env_template_parity.py: PASS
```

## Evals run

```text
Read-only replay of the stored visits through has_story at 3 and at 1 minute: numbers under "Outcome moved".
run_office_reach_out_dry_run.py, run read-only on the live rows 2026-12-17 02:32Z (as orion_readonly), since 2026-11-02:
  3 minutes: 113 visits, 28 with a story (16 without the box days)
  1 minute: 113 visits, 34 with a story (22 without the box days)
  3 of the 16 and of the 22 have no Juniper in them, so they never get a message: 13 and 19 can.
```

## Docker/build/smoke checks

None run. The change is live only after a Hub restart.

## Review findings fixed

- Finding: the length could still shrink, because captions more than 30 seconds after a stored end are dropped. A held message could still be lost.
  - Fix: a visit that qualified once is kept, also across a Hub restart.
  - Evidence: `test_a_held_visit_stays_pending_when_it_is_later_measured_shorter`, `test_a_restarted_hub_keeps_a_held_visit_from_its_decision_row`. Both fail without the fix.
- Finding: a person sitting still under one repeated caption would have qualified up to 10 minutes late.
  - Fix: `last_at` in the timeline.
  - Evidence: `test_an_open_visit_with_one_repeated_caption_is_measured_to_the_last_repeat`.
- Finding: the main regression test passed on the old code.
  - Fix: the two tests above.
- Finding: stale wording in `settings.py` and `families.yaml`.
  - Fix: corrected.
- Not fixed, low: the dry run eval ignores the 10 minute presence refresh, so it can print a late first time for a long visit. It sends nothing.

- Finding (second review, of the `held_expired` commits): after a Hub restart, a failed read of the attempt counts could write a wrong, permanent `held_expired` row.
  - Fix: no such row until the counts can be read.
  - Evidence: `test_an_expired_hold_waits_while_the_failed_attempts_cannot_be_read`. Fails without the fix.
- Finding (second review): a held visit that turned out not to be Juniper's was recorded as `held_expired`.
  - Fix: it gets no such row.
  - Evidence: `test_a_held_visit_that_turned_out_not_to_be_juniper_is_not_an_expired_hold`. Fails without the fix.

### Orion's first review (10 questions)

- Finding: a hold that ran out left no record.
  - Fix: the `held_expired` row.
  - Evidence: `test_a_held_visit_that_runs_out_writes_one_last_row`, `test_a_restarted_hub_records_an_expired_hold_once`.
- Finding: a message hours late could ask "what are you up to?".
  - Fix: past tense and the time, for a finished visit.
  - Evidence: `test_the_prompt_for_a_finished_visit_says_when_and_asks_in_the_past`.
- Finding: no test used a row the door wrote itself.
  - Fix: `test_the_rows_the_door_itself_writes_carry_a_hold_over_a_restart_and_end_it_once` (real Postgres).
- Finding: the 1 minute setting went live at 00:35Z on 2026-12-17, before this code.
  - Not undone: see Restart required.

### Orion's second and third review

- Finding: an open row that nobody closes would be told as "still going on" for hours.
  - Fix: after 25 minutes with no presence row or caption, the visit is told as finished.
  - Evidence: `test_an_open_row_with_nothing_seen_for_hours_is_told_as_a_finished_visit`.
- Finding: the dry run had not been run on live rows. It has now: see Evals run.
- Finding: the report's words for the box days could be read the wrong way round. Corrected.

## Restart required

```bash
scripts/safe_docker_build.sh orion-sql-writer up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
```

Juniper's yes is needed first, for each. The local `.env` says 1, and the Hub restart of 2026-12-17 00:35Z (main at 28e17b6882) already brought that in without this code. The setting should have waited for the code.

## Risks / concerns

- Severity: low. Concern: more messages. Mitigation: one per visit, and the daily limit of 6 for all messages still holds.
- Severity: low. Concern: at the first tick after the deploy, visits from the last 12 hours that now qualify can each get a message. Mitigation: count them first and say so in the deploy ask.
- Severity: low. Concern: until `orion-sql-writer` is deployed, a still person is measured to the last change of caption, so the message can come late.
- Severity: low. Concern: a hold that expired in the day before the deploy gets its `held_expired` row at the first tick. That is true, and wanted.
- Issues opened: issue #5302, issue #5318. Closed: issue #5197.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5311

🤖 Generated with [Claude Code](https://claude.com/claude-code)
