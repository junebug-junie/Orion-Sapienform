## Why this exists

When Juniper or Orion says something while the memory service is restarting, Orion never remembers it, and nothing says so. The message is saved in the chat log, but the bus delivers it to the memory service once and never again. A later step scored such a message, which made it look finished, but never put it into a conversation to be remembered. Orion's own unprompted messages were not looked for at all.

## The broader arc

The memory episode redesign (`docs/superpowers/specs/2026-09-30-memory-episode-redesign-design.md`): chat is grouped into episodes, and each closed episode is distilled into memories. This closes a hole at the front of it, where a message never reaches an episode.

## What came before

- PR #5182 restored the database access that had stopped chat windows becoming memories from 12-12 to 12-15. Checking what that outage lost is how this separate bug was found.
- The July-September backfill (issue #3537) wrote the tools for putting old chat into episodes. The restore script here reuses them.

## Related tickets

- issue #5194: a chat turn missed during a memory-consolidation restart is scored later but never becomes a memory.
- issue #5152: no chat window became a memory since 12-12. This PR does not touch it; its cause was missing database access.

## What this changes

A message missed by a restart is found within a few minutes, put into the right conversation, and remembered with it. That includes Orion's own messages. Each find writes a warning with the message ids, so a miss is no longer silent.

## What this does not do

- It looks back three days. Older messages need `scripts/restore_missed_turns.py`.
- It does not put these messages into the older "consolidation windows", which are being retired.
- It does not prove that restarts caused the four known misses. That is likely, not proven.
- It is not verified on the running system. That needs a merge and a restart of two services.

## Summary

- New `app/missed_turns.py`: every two minutes, find saved turns that no episode holds. One still missing on the next pass is placed.
- `EpisodeShadowStore.place_missed_turns` uses the live boundary rule. It inserts into the open episode, splits it when the turn starts something new, or writes a separate closed episode when the one beside it has already closed.
- A database lock keeps the live path and this loop from writing episodes at the same time.
- orion-durable-runs skips the supersede check for these late episodes, so an old statement cannot retire a newer one.
- `scripts/restore_missed_turns.py` restores named turns. Like the service, it writes them with today's `created_at`, so Orion's temporal self reads them, and dates them from the chat when the distiller gives no date.
- A turn over an hour old is placed on the first pass, so a service that keeps crashing still places it.

## Outcome moved

Chat turns in no episode. Since 2026-11-23 there are four (2 on 12-04, 2 on 12-14). The new query, run read-only on the live database, finds exactly those four plus six Claude-room rows that the live rule also leaves out.

## Current architecture

orion-sql-writer publishes each saved turn once on `orion:memory:turn:persisted`. orion-memory-consolidation scores it, adds it to a window, and gives it to the episode tracker. `retry_degraded_classifies.py` re-scored turns with no score, but only updated turns already in a window.

## Architecture touched

orion-memory-consolidation (episode tracker and retry loop), orion-durable-runs (episode distill graph, one branch), one shared constant in `orion/schemas/memory_episode.py`.

## Files changed

- `services/orion-memory-consolidation/app/missed_turns.py`: finds missed turns
- `services/orion-memory-consolidation/app/episode_shadow.py`: places them; the write steps are now shared with the live path
- `services/orion-memory-consolidation/app/worker.py`, `retry_degraded_classifies.py`, `main.py`: wiring
- `services/orion-durable-runs/app/episode_distill_graph.py`: no supersede check for late episodes
- `orion/situational/conversation_clock.py`: the conversation clock, moved out of `context.py` so a small image can use it
- `scripts/restore_missed_turns.py`: one-time restore
- tests beside each, and the memory-consolidation README

## Schema / bus / API changes

- Added: `close_reason` value `late:missed_turn` on `memory.episode.closed.v1` (a free-text field)
- Removed: none
- Renamed: none
- Behavior changed: `closing_turn_id` is empty on those events (it was already optional)
- Compatibility notes: deploy orion-durable-runs first. An older one still distills these episodes, but with the supersede check on.

## Env/config changes

None. The existing `MEMORY_EPISODE_SHADOW_ENABLED` switches this off with the tracker.

## Tests run

```text
services/orion-memory-consolidation/tests: 382 passed, 3 skipped (they need a Falkor server; CI has one)
with its evals and orion/memory/episode/tests: 936 passed, 4 skipped, 1 failed; the failure was a wrong
  assertion in a new test, fixed, and it passes in the 382 above
services/orion-durable-runs episode distill tests: 22 passed, 1 skipped
test_restore_missed_turns_pg.py and test_restore_missed_turns_script.py: 8 passed
Postgres-backed tests ran on a throwaway Postgres 16.
```

## Evals run

```text
services/orion-memory-consolidation/evals: included in the run above
```

## Docker/build/smoke checks

```text
The whole service imported inside the running image (orion-memory-consolidation-memory-consolidation) with this
branch's code mounted read-only: it loads. The query was run read-only on the live database: 22 ms.
```

## Review findings fixed

- Finding: when only Orion's message was missed, it got an episode of its own, which is never distilled.
  - Fix: it goes in front of Juniper's reply.
  - Evidence: `test_orions_missed_message_joins_the_reply_that_was_seen_live`
- Finding: a missed first message of the day was put in the middle of yesterday's episode.
  - Fix: the episode is split there.
  - Evidence: `test_a_missed_first_message_of_the_day_splits_the_episode_it_falls_inside`
- Finding: a memory distilled late could retire a newer one.
  - Fix: no supersede check for late episodes.
  - Evidence: `test_an_episode_of_missed_turns_is_never_checked_for_supersede`
- Finding: the restore script and the service could both place the same turn.
  - Fix: `run` refuses a turn held by another episode. The check and the write share one transaction under the service's own lock, and give up after 5 seconds. Tested on a real Postgres with the script's own driver (`test_claim_waits_on_the_services_lock_and_gives_up`).
  - Evidence: `test_run_refuses_a_turn_the_service_already_placed`
- Finding (CI): the new code imported `orion.situational.context`, which needs sqlalchemy. The service's image does not have it, so the service would not have started.
  - Fix: the clock function moved, unchanged, to `orion/situational/conversation_clock.py`.
  - Evidence: the image check above
- Finding (Orion's review): the live path could wait without limit on the new lock if a session got stuck holding it.
  - Fix: it gives up after 5 seconds, and the missed-turn loop places the turn later.
  - Evidence: `test_a_stuck_lock_holder_does_not_block_the_live_path_forever`
- Finding (Orion's second review): restored memories would have been written with an old `created_at`, behind the point Orion's temporal self has already read, so they would never reach it.
  - Fix: `created_at` is the write time; an undated memory gets the time of its chat.
  - Evidence: `test_memories_are_written_now_and_dated_from_the_chat`
- Smaller ones: a slow turn taken for a missed one (now two passes), one bad row blocking the rest, duplicate rows, blank replies, close times in the past.

## Restart required

Ask Juniper first. From the primary `main` checkout, in this order:

```bash
scripts/safe_docker_build.sh orion-durable-runs up -d --build
scripts/safe_docker_build.sh orion-memory-consolidation up -d --build
```

## Risks / concerns

- Severity: low
- Concern: a memory from a missed turn has a late `created_at` (the write time), up to three days after the chat. Its `occurred_at` is the time of the chat, when the distiller dates it (1,801 of 1,935 live memories have one).
- Mitigation: the supersede check is off for them, so the late date cannot retire anything.
- Issues: opened issue #5203 (no alert for turns too old to place) and issue #5204 (Orion cannot read the episode table). Orion's second review opened issue #5208 (the temporal self has not read memories written before 2026-11-15), issue #5209 (should side conversations with Claude become memories) and issue #5210 (the hand-run supersede pass trusts the write time). Closes none yet. issue #5194 closes after the live check (a turn sent while the service is stopped lands in an episode) and the restore of the four turns.
