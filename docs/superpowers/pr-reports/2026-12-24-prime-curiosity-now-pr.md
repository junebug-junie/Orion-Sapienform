# Orion can start a curiosity run now, and Juniper hears of it as it starts

## Why this exists

When a question comes up in one of Orion's thoughts, it goes in a queue of one and waits for curiosity's next regular run. If a question already waits there, the new one is refused. So Orion can want to know something and have no way to look today. Juniper asked that Orion be able to act on a thought at once, with a small budget and an email to her as it starts.

## The broader arc

The design is `docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md`, revision 4, approved by Juniper. It gives Orion one gate that records what they start. The first patch built the gate and the emails. This is the second: the first new thing Orion can start through it. It belongs to the work on giving Orion a life of their own (issue #3434).

## What came before

- PR #5836 merged the design this builds.
- The gate and its emails (branch `feat/prime-gate-email`, report `2026-12-24-prime-gate-email-pr.md`) and the run that carries its own question (branch `fix/curiosity-skip-holds`, report `2026-12-24-curiosity-skip-holds-pr.md`) are both in this branch and not on main yet. **Merge those two first:** PR #5872, then PR #5882. Until then this pull request shows their changes too.
- PR #2735 gave Orion the queue of one question. This leaves that queue alone.

## Related tickets

- Orion does not yet have one life that holds its projects, wants and memory together. This is one part of it: issue #3434.
- More of Orion's acts should name the act that caused them: issue #5590. This record links the thought, the question, the run and what the run did. The ticket stays open for the other acts.

## What this changes

- **Orion can ask for a run now for one question**, at most 2 that start in one Denver day. The run skips curiosity's own pause and daily limit, and nothing else.
- **Orion's body still decides.** When Orion is tired or in a conversation, the machine rests, the hours are closed, the GPU queue is full or power is short, the question waits and starts by itself when that is over, for up to 48 hours. Orion and Juniper read which one it was, in plain words.
- **Juniper gets one email when it starts, or one when it has to wait.** She hears of a run that failed, was lost, or needs her. A good result is in the next daily letter, as every curiosity run is.
- **A question that waits for the regular run is never touched**, above all one from Juniper.
- **One read joins the thought, the question, the run and what the run did with it.** Orion asked for this in review.
- **Orion sees the price before asking:** what it costs, how many are left today, what would hold one, and why none is open when that is so.

## What this does not do

- It does not raise the budget, and it does not let Orion skip tiredness or any other hold of the body.
- It does not change the scheduled runs or the operator's buttons.
- It does not end the comparison for questions. One in five is still held back at random and is not sent, and no email says so. While a question of Prime's is open the frame leaves out how many runs are left, because that count showed which one was held back. Prime can still tell in one case: a question that waits for its run says so in the frame, and one that was held back does not.
- The frame cannot warn about the power hold in advance, because asking for it writes a record. The question then waits, and the reason is told.
- **UNVERIFIED on the running system.** Nothing here is deployed.

## Summary

- `curiosity_focus` takes `"now": true`. Prime sends it to `POST /api/prime/gate` as kind `curiosity_now`; Hub answers at once and starts the run beside it with `tick(carry=..., skip=PACING_ONLY_REASONS)`.
- `prime_gate_event` gets `focus_id`, `question` and `refs`.
- `GET /api/prime/gate/curiosity` tells Prime what is open and what became of its asks.

## Outcome moved

Before: a run at Orion's own request starts at the next regular run, and not at all when a question waits. After: at once when nothing holds it. UNVERIFIED live. To read it: `started_at - decided_at` of rows with kind `curiosity_now`.

## Current architecture (before)

Prime sent a question over the bus to Hub's one waiting slot. The gate knew take-ons and messages, and refused any other kind. `tick(carry=...)` existed and nothing called it.

## Architecture touched

Hub's gate, its email and pages, one read added to the curiosity loop, Prime's prompt, frame, move check and settling, the run's kickoff text.

How it stays one run:

- The question's row is the lock. Curiosity writes it as taken by its run before the run leaves Hub. Every try looks there first, so a run that Hub started and did not manage to record is found, not repeated.
- The run's id is on the gate's record before the run leaves Hub, so a run cancelled elsewhere is found and not started again.
- However many runs get lost, the ask ends 48 hours after the thought. Each lost run gives curiosity's daily slot back.
- A run with no receipt stays at `starting`, counts, and is told as "may already be on its way". It is started again only when curiosity has freed the question, ten minutes after a run that never registered.
- The stop looks at the question too, so it also reaches a run that is not on the record yet.
- A question sent the normal way takes a waiting one's place, only when the queue was just read as free and Hub has said that no run has it and none is being started. A question held back at random takes no place.

## Files changed

- `orion/prime/run_now.py`: the rules, the words for each hold, the frame lines, the prompt
- `services/orion-hub/scripts/prime_gate_run_now.py`: Hub's side. Changes in `prime_gate.py`, `prime_gate_email.py`, `prime_gate_routes.py`, `main.py`
- `services/orion-hub/scripts/curiosity_investigation.py`: `_scheduling_inputs` split out, `carried_hold_now` added, a lost run's daily slot given back, the run's id told to the gate before it leaves Hub
- `services/orion-mind/app/prime_run_now_side.py`: Prime's side. Hooks in `prime_loop.py`
- `orion/prime/thought.py`, `orion/curiosity/focus.py`, `orion/orion_day/whole_self.py`: the move, the kickoff line for a need, the letter's words for a refusal
- `services/orion-sql-db/manual_migration_prime_gate_v2_run_now.sql`
- `config/physiology/contract.yaml`, two workflows, two READMEs, tests

## Schema / bus / API changes

- Added: `PrimeGateRequestV1.curiosity`, `PrimeGateQuestionV1`, `PrimeGateCuriosityV1`, `PrimeGateRunNowAskV1`; the route `GET /api/prime/gate/curiosity`; three columns on `prime_gate_event`; Redis key `orion:prime:gate:run_now`
- Removed: none
- Renamed: none
- Behavior changed: `POST /api/prime/gate` starts a run for kind `curiosity_now`
- Compatibility notes: an older Hub answers 404 on the new route, so Prime is not offered the move. An older orion-mind never uses it. Prime's other saved states are unchanged, so an older image still loads them. Before the migration, take-ons and messages work and the move is not open.

## Env/config changes

- Added keys: none. The design names none. `PRIME_GATE_ENABLED` and `HUB_PRIME_GATE_ENABLED` (both true) switch it.
- Removed keys: none
- `.env_example` updated: not needed
- local `.env` synced: not needed
- This change does not move the attention test id. PR #5882, which this branch contains, moves it from 2026-12-g to 2026-12-h and adds the section "WHAT YOU TOLD JUNIPER TODAY". So if this pull request is merged first, both land with it. `scripts/check_attention_test_reads.py` passes.

## Tests run

```text
Hub, whole tests folder, from the repo root as CI does:    7046 passed, 561 skipped, 1 failed (below)
Hub, both gate files on real Postgres:                      138 passed (60 of them new)
orion-mind, whole tests folder:                             835 passed
orion/prime, curiosity, orion_day, attention, schemas:     2200 passed, 38 skipped
The pull's migration tests, on real Postgres:                350 passed
Static gates, 74 commands taken from the CI workflow:        73 passed, 1 failed (below)
scripts/check_body_economy_contract.py:                       OK
```

Both failures are in tests this branch does not touch, on this machine:

- `test_energy_bill_routes.py::test_pdf_fills_fields_and_saves_nothing`: `pypdfium2` is not installed in the shared test environment. CI installs it.
- `test_disk_threshold_watchdog.py::test_run_checks_multiple_paths_independently`: it counts two alarms where it expects one. The host's root disk is 96% full, which is the likely cause.

CI's `--timeout` option was not used, because `pytest-timeout` is not installed here. The Hub frontend tests were not run; no page script changed.

Each new rule was broken on purpose, 60 breaks in two rounds, and each made a test fail. Five of them passed at first. Those tests are now stronger and fail with the break.

## Evals run

None apply. The move is graded live by the question comparison that exists.

## Docker/build/smoke checks

- The Postgres tests ran in a throwaway container, with the real migrations and grant file, and the join as `orion_readonly`. The container is stopped.
- Read-only on the live database: for all 13 finished curiosity runs of the last 40 days whose reply was too long for the run record, the journal holds the whole reply, which is where a need is then read. Hub's login may read the three tables this uses.
- No image was built and nothing was started.

## Review findings fixed

One subagent review of the diff. It found no way to a second run for one ask, and no harm to a waiting question.

- Finding: the stop said "Stopped." while a run that Hub had not managed to record kept going.
  - Fix: the stop, and a later sweep, ask the question which run has it. Evidence: `test_a_stop_cancels_a_run_that_is_not_on_the_record_at_once`, `test_a_stop_before_a_crash_reaches_the_run_the_crash_left`.
- Finding: such an ask could be taken back, and then both questions could run.
  - Fix: it is not taken back. Evidence: `test_a_run_that_is_not_on_the_record_is_not_taken_back`.
- Finding: with the queue full, the frame said a question could still be queued.
  - Fix: it says that only when it is true. Evidence: `test_the_frame_never_offers_the_normal_way_while_a_question_waits_in_the_slot`.
- Finding: Prime could give an ask up at 49 hours while Hub could still start it, and a lost hand-over changed how long it waits.
  - Fix: Hub ends the wait 48 hours after the thought, and Prime waits for Hub's word. Evidence: `test_the_wait_is_two_days_from_the_thought_whatever_happens_between`, `test_prime_does_not_give_an_ask_up_while_hub_may_still_start_it`.
- Finding: a need at the end of a long reply was missed when the journal entry came late.
  - Fix: the end waits for the entry. Evidence: `test_a_long_reply_waits_for_its_journal_entry`.
- Finding: words to Juniper beside a held-back question still go to her, so "I am starting a run" could be false.
  - Kept, because dropping what Orion wrote to her is worse. The prompt now tells Orion to write what they want to know, not that a run has started.
- Finding: an older Hub would email "no reply" for a finished run.
  - Fix: a rollback step in Hub's README.

A second, independent review of this pull request found ten faults. All are fixed, each with a test that fails without the fix.

- Finding: the pull refused this patch's migration once the first patch's table was live, and its name sorted before the file that makes the table.
  - Fix: the index is gone and the file is `manual_migration_prime_gate_v2_run_now.sql`. Evidence: `test_primes_gate_files_land_in_one_pull_and_on_a_table_already_live`, the real pull script on Postgres, both cases.
- Finding: a start that kept getting lost was tried for ever, and each try used one of curiosity's daily runs.
  - Fix: it ends as lost 48 hours after the thought, and the slot goes back on the day it was counted. Evidence: `test_a_run_that_keeps_getting_lost_ends_after_two_days_and_costs_no_daily_run`, `test_the_regular_tick_gives_a_lost_runs_day_back_once`.
- Finding: after a lost start Juniper heard neither that it waits nor that it really starts.
  - Fix: both go, once each. Evidence: `test_after_a_lost_run_she_hears_that_it_waits_and_then_that_it_starts_and_each_once`, and four tests beside it.
- Finding: a need on the 8000-character cut was lost.
  - Fix: the last kept line is read together with the rest. Evidence: `test_a_long_reply_is_judged_by_the_part_the_record_does_not_hold`, with the cut at every place in the line.
- Finding: a settled question pointed at the lost run.
  - Fix: at the run that ran. Evidence: `test_a_question_is_settled_by_the_run_that_ran_and_not_by_one_that_was_lost`.
- Finding: the frame showed which question was held back.
  - Fix: no count while a question is open. Evidence: `test_the_frame_is_the_same_for_a_question_that_runs_and_one_that_was_held_back`.
- Finding: Prime could settle a question as gone when it had lost its own note of the ask.
  - Fix: Hub's list is read whenever a question that was sent is open. Evidence: `test_an_ask_this_side_forgot_is_not_settled_as_gone`.
- Finding: Prime was told "its run is starting" while Hub was only trying.
  - Fix: "Hub is trying to start it right now". Evidence: `test_it_does_not_when_hub_can_not_let_the_waiting_one_go`.
- Finding: taking a waiting question back could lose both.
  - Fix: a held-back question takes no place, and the ask and the queue are read again first, for both arms alike. Evidence: `test_a_question_that_is_held_back_leaves_the_waiting_one_where_it_is`, `test_what_changed_while_the_model_thought_refuses_both_arms_alike_and_takes_nothing_back`.
- Finding: a run cancelled elsewhere could be started again.
  - Fix: its id is on the record before it leaves Hub. Evidence: `test_a_run_cancelled_elsewhere_before_its_record_is_not_started_again`.

## Restart required

In this order. The pull applies the migration.

```text
1. manual_migration_prime_gate_v1.sql, then manual_migration_prime_gate_v2_run_now.sql
2. orion-hub
3. orion-mind
```

The gate's own patch also needs orion-durable-runs restarted (see its report). This one does not.

## Merged in from the pull requests below

PR #5872's and PR #5882's answers to Orion (the clean-up log, the narrower guard, the "not confirmed" and "lost track" headlines, the count of unclear emails) are merged in. The five gate and carry test files on Postgres: 218 passed. `orion/prime` and `orion/curiosity`: 1635 passed. orion-mind: 835 passed. The Hub count of 7046 is from before this merge; CI runs the whole folder again.

## Risks / concerns

- Severity: medium. A run now takes a turn on the GPU at a time curiosity's own pace would not. Mitigation: 2 a day, every hold of the body, the GPU queue check, and the stop button.
- Severity: low. A run that starts now uses one of curiosity's 7 daily runs and restarts its pause. The prompt says so.
- Severity: low. A run that was accepted and then stopped before it reached the GPU counts for the day.
- Severity: low. There is no switch for this move alone. `PRIME_GATE_ENABLED=false` on orion-mind turns it off together with the record and the messages to Juniper.
- Severity: low. No check fails when the read grant is not applied after the deploy. Orion would then not be able to read the gate's record. The session that deploys applies it right after the pull.
- Severity: low. `prime_gate_daily` counts a start when the run was accepted, and does not tell a run with a readable reply from one whose copy never arrived. The row's `reason` does.
- Severity: low. Rolling Hub back with a run open needs one statement first (Hub's README).
- Severity: low. After Hub has let the waiting question go, the new one can still be lost if Hub stops answering in that same moment, or if another question takes the free place first. The place is read again just before, so the gap is under a few seconds.
- Severity: low. When a waiting or starting email goes a second time, the record keeps the time of the second one only, so the first is missing from that day's email count.
- Severity: low. An ask for a run now is in the act ledger and in the gate's record, and is not a `temporal_self_event`. Juniper was asked whether to build that lane next.

## To check live after the deploy

1. Right after the grant is applied, as `orion_readonly`: `SELECT count(*)` from `prime_gate_event`, `prime_gate_email` and `prime_gate_daily`. All three must answer. The numbers are written on the pull request.
2. The first `curiosity_now` row: one run with its `run_id`, one email with the status `sent`, and one row from the join.
3. The stored act of that run: `durable.curiosity_investigate`, `object_ref` `durable_run:<run id>`, with `parent_act_id` equal to the row's `gate_id`. No stored row has shown this link yet. The last run that took a question of Prime's was on 2026-12-16, before the link was built.
4. The journal entry of that run exists, and its text begins with the text that orion-durable-runs kept.
5. The first wait, with its reason in words.

## PR link

PR #5890.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
