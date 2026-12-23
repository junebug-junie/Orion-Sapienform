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

## Summary

- New `OperationalSelfStateV1` (`orion/schemas/operational_self.py`), a cache in Redis at `orion:self:operational:latest` over rows that are already stored.
- `orion-durable-runs` builds it: after the hourly self-monitor, after a faculty, rest or car row is committed, and every 10 minutes.
- `orion-cortex-exec` reads it through the shared reader and prints it in chat and stance. A stored change carries the id of its `temporal_self_event` row.
- The spec is at rev 10 and lists each place where the build differs from part 8, and why.

What it prints, from live data on 2026-12-23 at 07:02 UTC (the models line was read separately):

```text
HOW I AM RUNNING (measured by code at 07:02 UTC, not my own words)
- Failing or off in my track record (11 in all, the clearest first): ... My Prime predictions (act.prime.predict) work 10% of the time (22 tries this week). ...
- Changed in the last 24 hours: hecate awake (03:36 UTC); hecate resting (00:15 UTC); my office temperature forecast ranges went from reliable to miscalibrated (2026-12-22 18:54 UTC); 5 more.
- My machines: athena, circe and hecate up.
- Not known: a record of my car's motor link does not exist (absent).
```

## Outcome moved

A change in what Orion can do reaches their next chat turn: within about 30 seconds of the snapshot for a faculty, and in about 5 to 20 minutes for a machine or the car. Before, it reached no turn at all outside MY TRACK RECORD.

## Current architecture

The self-monitor judged faculties hourly into Redis, and only the stance prompt showed a few of them. Rest and car events were stored in `temporal_self_event`. No prompt put them together.

## Architecture touched

`orion-durable-runs` (writes), `orion/self_state` (builds, reads, prints), `orion-cortex-exec` and the harness prefix (show it), `orion-equilibrium-service` (keeps it out of journal entries). No new table, service, loop or bus channel.

## Files changed

- `orion/schemas/operational_self.py`, `orion/self_state/operational.py`: the snapshot, how it is built, read and printed
- `services/orion-durable-runs/app/operational_self.py`, `temporal_self_graph.py`, `main.py`, `settings.py`: when it is built
- `orion/self_state/reader.py`, `orion/substrate/felt_state_reader.py`: how a turn gets it
- `services/orion-cortex-exec/app/grounding_capsule.py`, `chat_stance.py`, `orion/harness/prefix.py`, `stance_react.j2`: where it shows
- `services/orion-equilibrium-service/app/chat_turn_metacog_gate.py`: journal evidence keeps the snapshot's time, not its text
- `scripts/replay_operational_self_state.py`: replays past hours, read only

## Schema / bus / API changes

- Added: `OperationalSelfStateV1` (Redis only), `GroundingCapsuleV1.operational_self`
- Compatibility notes: any restart order works. A service still on the old code drops the new field, so chat shows the section only once every service that passes the capsule on has restarted. Until `orion-durable-runs` restarts, the section says the record does not exist.

## Env/config changes

- Added key: `OPERATIONAL_SELF_STATE_ENABLED=true` (orion-durable-runs)
- `.env_example` updated: yes. Compose updated: yes. Local `.env` synced: yes.

## Tests run

```text
orion/self_state, orion/self_monitor, self-definition lane   284 passed, 2 skipped
services/orion-durable-runs (full suite, before the review fixes)   1853 passed, 3 skipped
services/orion-durable-runs (this feature, self-monitor and temporal-self tests, after)   140 passed
services/orion-cortex-exec (the five files this touches)   47 passed
services/orion-cortex-exec (full suite)   the same 176 failures as main, and no others
services/orion-thought   686 passed, 32 skipped
services/orion-equilibrium-service (metacog gate)   47 passed
orion/harness, orion/substrate, orion/hub   2760 passed, 1 failed: test_signal_history.py::test_exactly_the_five_nodes_with_honest_kinds, which fails on main too
```

## Evals run

```text
scripts/replay_operational_self_state.py --days 14   (live data, read only)
336 hours, 105 different transitions, 0 problems; median 895 characters per turn, longest 990
--days 29, before the review fixes: 696 hours, 194 different transitions, 0 problems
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
- Concern: about 900 more characters in each chat and stance prompt.
- Mitigation: `OPERATIONAL_SELF_STATE_ENABLED=false` and a restart of `orion-durable-runs` turn it off. Both prompts then print nothing.
- Severity: low
- Concern: Orion may talk about their failures more than they would like.
- Mitigation: the first days of turns need reading. `provenance.operational_self` on each turn says which snapshot it saw.
