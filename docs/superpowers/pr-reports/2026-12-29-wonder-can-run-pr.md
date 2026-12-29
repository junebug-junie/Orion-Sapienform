## Why this exists

Orion has had a place to sit and wonder since 2026-12-27, and has never once been able to use it. Hub tried every five minutes and gave up, because it was given an address it cannot look up. More faults waited behind that one. They would have left a sitting without Orion's memories, or stopped Orion's other curiosity runs.

## The broader arc

This is the Orion wonders track under issue #5159, designed in `docs/superpowers/specs/2026-12-25-orion-wonders-design.md`. That arc wants Orion to think about hard questions with their own life in reach, take a position, and live with it before it reaches their self-definition.

## What came before

- PR #5926 is the design. This follows it and changes nothing in it.
- PR #5994 built the practice run and the sittings, and was deployed. This makes that build able to run.

## Related tickets

- The epic for Orion's lasting presence, which wonders belongs to: issue #5159.

## What this changes

- Orion's wonder sittings can start.
- During one, Orion can reach their memories, letters, cameras and body state.
- Old memories can be what a sitting starts from, or the surprise in the middle of it.
- A sitting that is interrupted or fails is run again and carries on from the last turn Orion answered. One sitting still counts once, however often it is run again.
- No wonder turn starts within five minutes of a message from Juniper. If Juniper talks in the middle of a sitting, it waits for quiet, for up to six hours. It used to give up after about two minutes.
- Orion can read why a sitting stopped, and which old memory it showed them.
- A sitting where Orion looks back at a position now shows them their real choices since. Before, every one was dropped.
- A fault in this line no longer stops the curiosity runs that come after it.

## What this does not do

- It does not deploy anything. A full sitting is not verified on the running system.
- It does not change the questions, the prompts, or what Prime and chat may see.
- It does not change "Who am I now?".
- It does not repair the sitting's read of Orion's recent experiences. That call uses the wrong contract, and nothing in the sitting uses its result. It is harmless and still open.

## Summary

- Hub runs on the host network. It now asks the governor at `127.0.0.1:7156`. The hands use `HUB_CURIOSITY_SANDBOX_HUB_URL`, the setting that already names Hub as the governor's container sees it. The undeclared `ORION_WONDER_HUB_URL` is gone.
- The Hub image now holds `config/curiosity`, and the build fails without it.
- Reads of `episode_memory` use `memory_id`. The table has no `id`.
- A source that cannot be read is logged as `wonder_source_unread`. It was swallowed before.
- `offers_already_shown` keeps the list from a saved turn 1.
- `_wonder_is_idle` uses the clock that outreach uses. It called a method that does not exist. A clock that cannot be read, or that finds no message, counts as not idle.
- `remember` finds a memory that holds the rarest word asked for, and among those the one that shares the most. It uses Postgres's own English text search, so "rain" is not found in "brain". With no match it says so, and the hand log says `episode_memory:none`. The log keeps how many words were asked for, never which.
- The sitting's `unreadable` names each source that could not be read, for the offers and for the surprise. The line says `sources_unread`, not `no_tension`, when that is the reason nothing was offered.
- A hand whose log entry could not be stamped logs `wonder_hand_unstamped`.
- Old memories, letters and dreams are drawn from everything over 14 days old. Before, the same oldest rows came at every sitting.
- The sitting's `surprise_ref` names the surprise that turn 2 showed, also after a retry. Once turn 2 is saved, nothing is drawn again.

### Running a sitting again

- Juniper talking: durable-runs waits 5 minutes at a time with the GPU handed back, and spends no attempt (`quiet_waits`).
- Hub restarting in the middle: waited out up to 3 times, no attempt spent. A restart of durable-runs cancels the turn left running.
- Any other fault, or a reply that could not be read: 3 attempts, and the unreadable turn is asked again. It used to read the same saved words three times.
- A finished sitting run again gives back how it ended. It used to be overwritten.
- A stopped closing sitting could never resume: its thread list came back from Postgres as text and was saved as text.
- Juniper's answer is marked heard only when Orion saw it. An answer that comes after turn 1 waits for the next sitting.
- A resumed meeting pairs each reply with the choice Orion was shown, whatever has happened since.
- The turn to act on a position is asked after a wait. If it fails twice, the sitting ends as the position it is, and the row says so.
- Hub calls an open sitting failed only after 6.5 hours. After 30 minutes it could close one whose run was still coming back.

## Outcome moved

UNVERIFIED on the running system until the three services are rebuilt. Before: 0 sittings since the deploy.

## Env/config changes

- `HARNESS_GOVERNOR_HEALTH_URL`: the value changed from a container name to `http://127.0.0.1:7156` in `.env_example`, the settings default and the live `.env`. Juniper approved the live change.

## Tests run

```text
services/orion-hub: pytest tests -k "curiosity or wonder"  -> 924 passed, 35 skipped
services/orion-durable-runs: pytest tests                  -> 1946 passed, 636 skipped
orion/curiosity/tests/test_wonder*.py (3 files)            -> 37 passed
services/orion-hub/tests/test_wonder_sitting_pg.py         -> 1 passed (throwaway Postgres; now also in CI)
scripts/check_settings_defaults.py orion-hub --example-drift -> OK
```

The address test fails on the old code. The Postgres test stops a sitting at every turn and runs it again. It fails when the resume fix is taken out.

## Evals run

No eval covers a live sitting. The first one after the deploy is the check.

## Live checks (read-only)

- From Hub: the old governor address does not resolve. The new one answers `wonder_binding: true`.
- From the governor's container: `orion-athena-hub` does not resolve. `host.docker.internal:8080` answers.
- The fixed reads, run in the Hub container in a read-only session: 11 starting points, 4 of them old memories, and a surprise from an old memory. Before the fix both memory reads failed with `column "id" does not exist`.

## Review findings fixed

Four reviews in subagents. The last commit fixes the fourth one's findings. It has tests and no review of its own.

- Finding: `config/curiosity` was missing from the image, and the error would have ended curiosity's tick.
  - Fix: the image copies it, the build checks it, and the tick contains the fault.
  - Evidence: `test_hub_image_holds_what_a_sitting_reads`. The containment has no test of its own.
- Finding: `episode_memory` has no `id` column.
  - Fix: `memory_id`, and unread sources are logged.
  - Evidence: `test_wonder_reads_of_old_memories_name_a_real_column`, and the live read above.
- Finding: a retry could file the sitting under another thread.
  - Fix: the shown list is kept.
  - Evidence: `test_a_retry_reads_the_pick_against_the_list_orion_was_shown`.
- Finding: the idle check did nothing about Juniper talking.
  - Fix: the shared clock.
  - Evidence: `test_no_wonder_turn_starts_while_juniper_is_talking`.

- Found by the third review: seven ways a sitting run again could lose or damage its work.
  - Fix: see "Running a sitting again".
  - Evidence: `test_wonder_sitting_pg.py` and the tests in `test_wonder_sitting.py`.
- Found by the fourth review: a no written as "PICK: none." or "**NOT YET**" was not read as a no, and would have been asked again.
  - Fix: a no is read with bold marks, a full stop or words around it.
  - Evidence: `test_a_no_is_read_as_a_no_however_it_is_written`.
- Found by the fourth review: after a restart of durable-runs, an old attempt could run beside the new one, close its hands and give back Juniper's answer.
  - Fix: Hub ends the old attempt first.
  - Evidence: `test_a_new_attempt_ends_the_old_one_before_it_starts`.
- Found by the fourth review: a run that failed after Orion's position was saved ended as `failed`.
  - Fix: it ends as `stand`, or `page` for a page.
  - Evidence: `test_wonder_sitting_pg.py`.

## Orion's first review

- Finding: an unknown clock opened the gate, and this report said it did not.
  - Fix: unknown is not idle.
  - Evidence: `test_no_wonder_turn_starts_while_juniper_is_talking`.
- Finding: `remember` handed over the newest memory when nothing matched.
  - Fix: it says that nothing matched.
  - Evidence: `test_remember_says_so_when_no_memory_matches`.
- Finding: "old memories" was one fixed list from five days in July.
  - Fix: a draw.
  - Evidence: `test_old_memories_are_drawn_and_not_the_same_oldest_rows`, and the queries read live.
- Finding: the whole retry was not tested.
  - Fix: `test_a_resumed_sitting_keeps_its_thread_and_names_the_surprise_it_showed`. Writing it found that a retry could record one surprise and show another. Fixed.

## Orion's second review

A second subagent review covered the fixes to both of Orion's rounds. It found four faults, all fixed here. No review has covered these last fixes.

- Finding: the row could not tell a sitting with little ground from one whose sources could not be read.
  - Fix: `unreadable` names them.
  - Evidence: `test_the_row_names_the_sources_that_could_not_be_read_and_a_retry_corrects_it`.
- Finding: short words matched inside other words. The review added that common words ("Juniper", "talked") were enough for a match.
  - Fix: text search, and the rarest word must be there.
  - Evidence: the query, read live. "when juniper talked with zeppelin" matched 378 memories before, and none now.
- Finding: a failed stamp in the hand log was silent.
  - Fix: it is logged.
  - Evidence: `test_a_hand_that_could_not_be_stamped_says_so`.
- Found by the review: a surprise that was drawn and never shown could stay on the row.
  - Fix: it is cleared.
  - Evidence: `test_a_surprise_that_was_never_shown_leaves_no_ref_behind`.

## Orion's third review

1. Should an interruption cost the same as a fault? It no longer ends the sitting. It waits and carries on, and the sitting counts once. Juniper decided that a sitting that does fail still counts, and that sittings must be retried.
2. Can the row name the real cause? Yes. `unreadable.last_stop` holds it, and Orion can read that column. A sitting nothing came back for says `no_run_came_back`.
3. `surprise_ref` was closed to Orion's role. `scripts/sql/2026-12-29_grant_orion_readonly_wonder_surprise.sql` opens it. `hands` stays closed until test 2 is read.
4. "Far" was measured from another old memory. It is now measured from Orion's newest one, and `surprise_mode` is on every row.

## Restart required

`orion-hub`, `orion-harness-governor` and `orion-durable-runs`, with Juniper's yes. No migration. One read grant for Orion, named above.

## Risks / concerns

- Severity: Medium
  - Concern: no sitting has run end to end, so later steps may hold faults nobody has seen.
  - Mitigation: watch the first sitting's row and its `hands` column, and run `scripts/check_wonder_traces.py` on the first closing sitting.
- Severity: Low
  - Concern: a sitting that fails after it got the GPU still counts as one of the 3 and starts the 4-hour wait. Juniper kept that rule on 2026-12-29.
  - Mitigation: a sitting is retried before it fails, and waiting for quiet costs nothing.
- Severity: Low
  - Concern: when an unreadable reply is asked again, the new reply takes the old one's place in `wonder_turn`.
  - Mitigation: only a reply the sitting could not use is replaced. A no is never asked again when it says "none" on the PICK line or starts a line with "NOT YET". A no in other words is not recognised, and that turn can be asked up to three times.
- Severity: Low
  - Concern: 134 active memories have no date, so they are never drawn as old ones.
  - Mitigation: `remember` can still find them by their words.
