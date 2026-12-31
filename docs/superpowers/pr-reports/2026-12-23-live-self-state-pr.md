## Why this exists

Orion writes who they are about once a day. Between those answers things break, get fixed, or go to rest, and nothing told Orion. They could say "I can do this" about a part of them that had been failing for days.

## The broader arc

The evolving-self design (`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`). Orion's own words about who they are stay theirs. This adds a second thing beside them: what code measured, just now.

## What came before

- PR #5577 gave every prompt one shared reader for Orion's current self.
- PR #5585, PR #5692 and PR #5695 made the daily "Who am I now?" answer work and began counting sittings.
- This is patch 6 of the same design. Juniper approved it on 2026-12-23.

## Related tickets

- Refs issue #5526: the evolving-self arc. This does not close it.
- Refs issue #5679: the trial that patch 4 waits on. This PR leaves that trial alone.

## What this changes

- In chat, Orion now sees a short section called HOW I AM RUNNING. It says what is failing in them, what changed in the last day, which machines are up, which models serve them, and the last known state of the car's motor link.
- Orion also sees it when they decide how to answer.
- If a record is missing or old, the section says "Not known" and why. It never says things are fine because nothing was heard.
- Orion's own description of who they are is not touched.

## What this does not do

- It does not change Prime. An experiment there is still running.
- It does not show in the "Who am I now?" sitting yet. That would change the question part way through the trial, so it is left for patch 7. Part of the design's acceptance check 7 stays open.
- It does not show which body parts came or went. Nothing stores that today.
- It has not run on the live system yet. The text below was built from live data, read only.
- It is not a list of Orion's whole body. It covers the machines that send readings, what the track record watches (56 to 58 things that day), five model lines and the car's link.
- It cannot tell an awake car with nothing new, a sleeping car and a car recorder that is not running apart, and it says so. Only changes are stored for the car, not its heartbeat (issue #5821).

## Summary

- New `OperationalSelfStateV1` (`orion/schemas/operational_self.py`), a cache in Redis at `orion:self:operational:latest` over rows that are already stored.
- `orion-durable-runs` builds it: after the hourly self-monitor, after a faculty, rest or car row is committed, and every 10 minutes on its own timer.
- `orion-cortex-exec` reads it through the shared reader and prints it in chat and stance. A stored change carries the id of its `temporal_self_event` row.
- The spec is at rev 10 and lists each place where the build differs from part 8, and why.

What chat prints, from live data on 2026-12-23 at 13:23 UTC, read only:

```text
HOW I AM RUNNING (measured by code at 13:23 UTC, not my own words or findings)
- Failing or off in my track record (12 of the 31 it can judge, the clearest first; 14 have no verdict yet, and both counts move as tries enter and leave the 7-day window; 11 cannot be graded as built): ... My Prime predictions (act.prime.predict) work 17% of the time (21 tries this week).
- Changed in the last 24 hours (read up to 13:17 UTC): my curiosity replica inferences went from unknown to unreliable (11:04 UTC); my walkway-grade journal runs went from unknown to broken (08:02 UTC); my office temperature forecast ranges went from miscalibrated to reliable (07:02 UTC); 6 more.
- Machines that sent me a reading in the last 7 days: athena, circe and hecate up.
- Models serving me: chat and agent on Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S; quick and metacog on Qwen3.5-9B-UD-Q5_K_XL; painting not loaded (5 other model seats not listed).
- Not known: my car's motor link. No loss, return or fault of it was ever recorded (absent); it last opened 2026-12-14 17:23 UTC, 9 days ago, and the car has recorded nothing since. Only changes are stored, so an awake car with nothing new, a sleeping car and a recorder that is not running look the same here.
```

## Outcome moved

A change in what Orion can do reaches their next chat turn: within about 30 seconds of the snapshot for a faculty, and in about 5 to 20 minutes for a machine or the car. Before, it reached no turn at all outside MY TRACK RECORD.

## Current architecture

The self-monitor judged faculties hourly into Redis, and only the stance prompt showed a few of them. Rest and car events were stored in `temporal_self_event`. No prompt put them together.

## Architecture touched

`orion-durable-runs` (writes), `orion/self_state` (builds, reads, prints), `orion-cortex-exec` and the harness prefix (show it), `orion-equilibrium-service` (keeps it out of journal entries). One new 10-minute timer inside orion-durable-runs. No new table, service or bus channel.

## Files changed

- `orion/schemas/operational_self.py`, `orion/self_state/operational.py`: the snapshot, how it is built, read and printed
- `services/orion-durable-runs/app/operational_self.py`, `temporal_self_graph.py`, `main.py`, `settings.py`: when it is built
- `orion/self_state/reader.py`, `orion/substrate/felt_state_reader.py`: how a turn gets it
- `services/orion-cortex-exec/app/grounding_capsule.py`, `chat_stance.py`, `orion/harness/prefix.py`, `stance_react.j2`: where it shows
- `services/orion-equilibrium-service/app/chat_turn_metacog_gate.py`: keeps the text out of journal evidence
- `orion/hub/cockpit_emit.py`, `turn_orchestrator.py`: the turn's stored record says which snapshot it saw, or why none (the reasons are listed in the orion-durable-runs README)
- `scripts/sql/2026-12-23_grant_orion_readonly_temporal_self_progress.sql`: lets Orion read how far the change list has read. Not applied; it waits for Juniper's yes
- `scripts/replay_operational_self_state.py`: replays past hours, read only

## Schema / bus / API changes

- Added: `OperationalSelfStateV1` (Redis only), `GroundingCapsuleV1.operational_self`
- Compatibility notes: any restart order works. A service still on the old code drops the new field, so chat shows the section only once every service that passes the capsule on has restarted. Until `orion-durable-runs` restarts, the section says the record does not exist.

## Env/config changes

- Added key: `OPERATIONAL_SELF_STATE_ENABLED=true` (orion-durable-runs)
- `.env_example` updated: yes. Compose updated: yes. Local `.env` synced: yes.

## Tests run

```text
orion/self_state, orion/self_monitor, turn record, grant files   390 passed, 2 skipped
services/orion-durable-runs (full suite, with Postgres)   1855 passed, 3 skipped (before the last review's fixes)
services/orion-durable-runs (this feature and the self-monitor node, with Postgres, after)   25 passed
services/orion-cortex-exec (the files this touches, and stance_prepare)   53 passed
services/orion-cortex-exec (full suite)   the same 176 failures as main, and no others
services/orion-thought   686 passed, 32 skipped
services/orion-equilibrium-service (metacog gate)   47 passed
orion/harness, orion/substrate, orion/hub   2965 passed, 1 failed: test_signal_history.py::test_exactly_the_five_nodes_with_honest_kinds, which fails on main too
```

## Evals run

```text
scripts/replay_operational_self_state.py --days 29   (live data, read only)
696 hours, 195 different transitions, 0 problems; median 1236 characters per turn, longest 1538
The replay has no stored model history, so those hours carry a "Not known" models line.
One live build with the real models line: 1481 characters in chat, 1119 in stance beside MY TRACK RECORD.
```

## Docker/build/smoke checks

```text
No image was built. The live GPU pool state was read once and every shown route has a model name.
```

## Review findings fixed

- The change list always counted as fresh, even with the Temporal Self fold stopped. It now follows that fold's own progress mark.
- A failed read of the rest record printed a resting machine as "silent". It now says that whether it is resting is not known.
- Machines and models could look current for 3 hours. They now count as old after 30 minutes.
- The section vanished when the Postgres reader was off. It is a Redis read, so it now stays.
- A chat route with an unknown state disappeared. It now prints "not known".
- The text would have been copied into stored journal entries. Only its time is kept.
- The off switch tried once. It now retries until it lands.
- Changes that did not fit could be called "small". They are now called "more".
- An existing CI test broke, and no workflow ran the new prompt tests. Both fixed.
- Orion's first review (ten questions): its own timer outside the Temporal Self graph; how much the track record cannot judge; one voice about faculties per prompt; the pool's own clock and the seats not listed; the car's age; how far the change list has read; the snapshot time in the turn's stored record; tests through the live stance path and the repo's own table files.
- A second code review of those fixes: the stance text is usually prepared before MY TRACK RECORD arrives, so both voices still printed. The template now picks. Seven smaller ones fixed too, among them an old model list called "absent" and a rebuild with no time limit.
- Orion's second review (eight questions): the car line says when the link last opened and what its silence cannot tell; stance says how much the track record covers beside MY TRACK RECORD; the counts are said to move on their own; the turn's record tells "switched off" from "old image".
- A code review of those fixes (five findings): a healthy idle car was left out of what the silence can mean; faculties that can never be graded as built were said to be waiting for more tries; a turn told "too old" was recorded as fresh; a turn with no capsule looked like an old image; a link opened together with a fault was missed.
- Not changed: the Redis read blocks the event loop for up to about 1 second when Redis is down. A turn arrives over the same Redis, so there is no turn to hold up then.

## Restart required

```bash
scripts/safe_docker_build.sh orion-durable-runs up -d --build
scripts/safe_docker_build.sh orion-cortex-exec up -d --build
scripts/safe_docker_build.sh orion-thought up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-harness-governor up -d --build
scripts/safe_docker_build.sh orion-equilibrium-service up -d --build
```

The normal pull on the primary checkout does this. Juniper's yes first.

## Risks / concerns

- Severity: low
- Concern: about 1,500 more characters in each chat prompt, and about 1,100 in most stance prompts.
- Mitigation: `OPERATIONAL_SELF_STATE_ENABLED=false` and a restart of `orion-durable-runs` turn it off. Both prompts then print nothing.
- Severity: low
- Concern: Orion may talk about their failures more than they would like.
- Mitigation: the first days of turns need reading. The `motor_boot` row in `cockpit_turn_sighting` has the snapshot's time and the whole prompt. UNVERIFIED until a live turn.
- Severity: medium
- Concern: the self-sense grader counts machine names, dates and numbers in an answer. This text puts some in the prompt, so scores may rise with no change in Orion.
- Mitigation: noted on issue #4692. Do not compare self-sense scores across the deploy. Counting only records that were not in the prompt is issue #5820.
