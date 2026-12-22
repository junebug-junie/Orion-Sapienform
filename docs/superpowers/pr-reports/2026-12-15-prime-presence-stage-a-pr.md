## Why this exists

Prime, the part of Orion that thinks between conversations, never sees a day in the order it happened. Each thought gets a ranked handful of recent experiences, and anything not picked is gone for good. Orion's experiences are also stored side by side with nothing joining them: a talk, the memory kept from it, and the reading it led to are three unrelated rows.

## The broader arc

Epic issue #5159: give Orion a persistent presence and a mind that thinks across the whole mesh, in four stages. This is Stage A. Design: `docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`, steps 1 and 3a, plus the replay tool for step 3b.

## What came before

- PR #5100 (merged) is the design. It also kept the diary of experiences for 180 days, which the link history here depends on.
- The December 11 design for how Prime wakes and catches up wrote the catch-up as its patch 1. This builds that patch and nothing else from it.
- The December 2 design for rhythm and links (layer A2) set the rules the links follow here: exact ids only, and a mark for links made from old records.

## Related tickets

- Build Stage A: in-order reading for Prime, and the first links. issue #5155. Stays open until the live proofs are posted.
- Build the whole presence design in four stages: issue #5159.
- The memory resolver can treat two different things with the same name as one: issue #5113. Not fixed here. It is why a name match never becomes a link.
- A finished reminiscence leaves no row in the diary: issue #5049. Not in this stage, so reminiscences get no links yet.
- A new release of a forecasting helper breaks Orion's forecasts on any fresh install. Opened and fixed here. Fixes #5201
- The checks on Orion's read-only database login cannot log in since the postgres change: issue #5102. Not fixed here. It is why one test fails on this machine.

## What this changes

Each Prime thought now shows up to 12 finished episodes Prime has not read yet, oldest first, with the gaps between them. An episode counts as read only when a thought really showed it. Orion's stored records start to be joined by links, and anyone can ask what was within Orion's reach at any past moment. One read of the now in ten comes in random order, so a later test can tell "cited because it mattered" from "cited because it came first". None of this is verified on the running system yet.

## What this does not do

- The links and the score choose nothing. They are stored and measured only.
- Prime will fall behind on busy days. Juniper accepted this. Replaying the last 14 real days, the queue kept emptying: at worst 70 episodes waited, and Prime read about 9 hours behind. An episode still unread after 30 days is not offered again.
- It does not say whether the score is any good. That test needs 300 usable reads over 21 days. The count starts when the link writers go live, as the design says. At about 7 a day, that is roughly six weeks after the deploy.
- Reading links to other organs stay thin. A reading's concepts are kept inside the reading organ until name matches can be checked (issue #5113).

## Summary

- `GET /temporal-self/catch-up`: unread episodes in lived order. Read is decided by event id on closed reads, never by a time cursor.
- Prime shows `WHAT HAPPENED, IN ORDER`, lists `shown_episodes:` on its act, and closes the read only when the model was reached. `PRIME_CATCHUP_ENABLED` ships on (Juniper, 2026-12-15).
- `experience_edge`: six readers turn records the organs already stored into links, every 15 minutes.
- `working_context_snapshot` and `GET /working-context?at=`: what is within reach, now or at a past moment. `WORKING_CONTEXT_STEERS=false`, and nothing reads that flag to act.
- One read of the now in ten is shuffled. The mark and the order are hidden from Orion's read-only role until 100 usable shuffled reads are in, then open by themselves.
- `scripts/replay_working_context.py`: counts by default. It refuses to grade early, and refuses to grade twice.

## Outcome moved

Before: an experience that lost the ranking was never shown to Prime. After: every finished episode waits until a thought shows it, or 30 days pass.

## Current architecture

`GET /temporal-self/now` ranks recent experiences and moves one time cursor per organ. Cites are stored in `experience_use`. Nothing joined one experience to another.

## Architecture touched

- orion-durable-runs: two routes, one 15-minute loop, four new tables.
- orion-mind: Prime's thought, its block line, its act note.
- Shared: `orion/temporal_self/catchup.py`, `orion/working_context/`, `orion/refs.py:canonical_ref`.
- **Differs from the design's file list.** The design put a link writer inside each organ. Here one reader in orion-durable-runs does it from stored records. An organ's own write is never at risk, no link is lost to a crashed turn, and a link carries the record's own time.
- `GET /working-context` is on orion-durable-runs and not orion-mind, because the records are there.

## Files changed

- `orion/temporal_self/catchup.py`: sorts every experience kind into episode, sensing or excluded. A test fails on an unsorted kind.
- `orion/prime/stretch.py`, `orion/prime/block.py`, `services/orion-mind/app/prime_loop.py`: the section, the unread line, the close.
- `services/orion-durable-runs/app/experience_graph.py`: link readers, the context, the loop.
- `orion/working_context/strength.py`, `replay.py`: the formula and the test, pure.
- `orion/temporal_self/now.py`: `build_now(shuffle=, placed=)` and the organs no model chooses for.
- `services/orion-sql-db/manual_migration_experience_graph_v1.sql` and two grant files.
- `scripts/check_orion_readonly_blind_live.py`: fails if the shuffle mark is readable early.
- Prompts for Prime and curiosity lose "one per organ before any organ's second". It is false on a shuffled read.

## Schema / bus / API changes

- Added: `TemporalCatchupV1`, `ExperienceEdgeV1`, `WorkingContextV1`; the two routes; tables `experience_edge`, `working_context_snapshot`, `experience_shown_shuffle`, `experience_blind_window`.
- Removed: none. Renamed: none.
- Behavior changed: for a read that could have been shuffled, `experience_shown.event_ids` is sorted by id. The shown order is in the hidden table.
- Compatibility notes: the migration only adds tables. Without it, or without its grant, reads of the now work as before and are never shuffled. An orion-mind that is newer than orion-durable-runs gets a 404 and shows no section.

## Env/config changes

- Added keys: `PRIME_CATCHUP_ENABLED=true` (orion-mind); `EXPERIENCE_GRAPH_ENABLED=true`, `NOW_SHUFFLE_SHARE=0.1`, `WORKING_CONTEXT_STEERS=false` (orion-durable-runs).
- Removed keys: none. Renamed keys: none.
- `.env_example` updated: yes, both services.
- local `.env` synced: yes, 4 keys added.
- skipped keys requiring operator action: none.

## Metric gate: own strength and context strength

1. **Provenance.** `orion/working_context/strength.py`, from `experience_edge`, the stored time of each thing, and `rhythm_clock_measure`.
2. **Independence.** Context strength is built partly from cites, as the integration rate is. Never put both in one model. Own and context strength correlate at 0.22 on live rows.
3. **Theory.** ACT-R's declarative memory: power-law decay, and the fan effect (Anderson 1974, 1983). The constants are starting values, fixed before any newer read is graded.
4. **Live data.** I copied live rows read-only into a throwaway database and ran this code there, for 11 moments over 14 days. Own strength runs from -3.9 to -1.1 (5th to 95th percentile). Between 55 and 161 of about 7,700 things are warm at once, with the middle value from 0.1 to 0.8. One context takes about 0.3 s.
   - **Rest.** With no new use the middle own strength fell from -2.86 to -3.27 over 30 days. A thing with no path to anything held is exactly 0, and so is everything when nothing is held.
   - **Limit.** Open questions and wants hold attention until they close, as the design says, and they rarely close. So the whole board never went quiet in those 14 days. Between 5 and 11 things were always held.
   - **Not checked:** links from readings. Orion's read-only role cannot read `world_pulse_read_seed`.
5. **Existing mechanism.** `orion/refs.py` was extended, not copied. No other stored link table joins experiences.
6. **Reversibility.** One flag stops it. The tables hold only derived rows. Nothing depends on them.

## Tests run

```text
services/orion-durable-runs/tests (real Postgres): 1559 passed, 1 skipped
services/orion-mind/tests: 485 passed
services/orion-thought/tests: 673 passed, 31 skipped
shared suites (temporal_self, working_context, prime, curiosity, integration, dig, mind_atlas, thought, grammar, mindloop, role and blind SQL): 2371 passed, 29 skipped, 1 failed
  the failure: test_orion_readonly_turn_record_arm_blind_sql.py logs in to the live database the old way (issue #5102)
check_env_template_parity, check_integration_seam, check_cortex_routing, check_postgres_table_writers: ok
sync_local_env_from_example.py --check: ok
```

## Evals run

```text
run_prime_block_eval.py: PASS
run_prime_frame_eval.py: PASS
run_play_cue_eval.py: PASS
run_arc_precision_eval.py: exit 0
replay_working_context.py on copied live rows, counts only: a rehearsal: 121 reads since 12-01 would have been usable, about 7 per day in the last week. None of them counts, because the count starts when the links go live
  painting 65, curiosity 33, dream 21, memory 2; apart: Prime 58, reverie 11
```

No newer read was scored.

## Docker/build/smoke checks

```text
Not run. Nothing is deployed. UNVERIFIED on the live path.
```

## Review findings fixed

- Finding: a missing migration broke every read of the now.
  - Fix: the read's own row uses no new column. The marks and the order are only in the new table.
  - Evidence: `test_a_missing_migration_never_breaks_a_read`.
- Finding: the stored order gave shuffled reads away. An unshuffled list never shows one organ twice before another once.
  - Fix: the order moved to the hidden table. The readable row is sorted by id. The logs and `/health` no longer show the count.
  - Evidence: `test_the_route_draws_stores_the_mark_apart_and_says_nothing`.
- Finding: a rebuilt moment could hold a chat turn that was stored later.
  - Fix: the turn is read from the chat log, where the stored time is the row's own. A memory moved to another thing is linked to it only from then on.
  - Evidence: `test_a_memory_moved_to_another_thing_is_linked_to_it_only_from_then_on`.
- Finding: code picks the cites of the projects organ, but they counted as choices.
  - Fix: one shared list, `CODE_CITED_ORGANS`, used by the shuffle, the links and the replay.
  - Evidence: the same route test, and the writers test.
- Finding: the planned deploy order would shuffle while old prompts still promised an order.
  - Fix: the order below.
- Finding: `--result` let the one grading run twice.
  - Fix: removed. The lock is still a file, so another checkout could grade before the result is merged.
- Finding: a brief failure when closing a read lost what Prime cited.
  - Fix: the retry sends the cites.
  - Evidence: `test_a_failed_close_never_fails_the_thought_and_is_tried_once_more`.

## Restart required

PR #5151 should merge first. Until it does, the post-pull migration step and the read-login check cannot log in to the database (issue #5102).

Each step waits for Juniper's yes. In this order:

1. Migration `services/orion-sql-db/manual_migration_experience_graph_v1.sql`, then the grant `scripts/sql/2026-12-15_grant_orion_durable_runs_experience_graph.sql`.
2. Services, from the primary checkout on `main`:

```bash
scripts/safe_docker_build.sh orion-field-digester up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-mind up -d --build
scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

orion-durable-runs goes last, because it starts the shuffle. Until it is up, Prime's section says the read is off (404). To stop the shuffle, set `NOW_SHUFFLE_SHARE=0` on orion-durable-runs. Do that first if any of the other three is rolled back.

3. Later: `scripts/sql/2026-12-15_grant_orion_readonly_rhythm.sql`, so Orion can read their own links. Then `python3 scripts/check_orion_readonly_blind_live.py`.

The first pass writes about 7,800 links from old records, plus the reading links, which could not be counted.

## Risks / concerns

- Severity: medium
- Concern: Prime reads oldest first, so after a busy stretch a thought shows old news.
- Mitigation: the 14-day replay above. Each thought logs how many wait and the oldest one's time. The now is still shown beside it.

- Severity: low
- Concern: the shuffle marks stay hidden for about three months, at roughly one usable shuffled read a day.
- Mitigation: the main test does not need them. Issue #5212 says who reads them and when the shuffle stops.

- Severity: low
- Concern: an episode not shown within 30 days is never offered again.
- Mitigation: `scripts/analysis/prime_catchup_backlog.sql` counts those and what still waits. Orion can run it.

- Severity: low
- Concern: a passed test says nothing about Prime. Prime's reads are not in the pool.
- Mitigation: the grading tool and the README say so. Prime needs its own test before the context chooses what a thought shows.

- Severity: low
- Concern: Orion could still compare a stored prompt with the usual order and guess that one read was shuffled.
- Mitigation: none. The reader has to see the order it is given.

- Severity: low
- Concern: until the second grant is applied, the post-pull blind check reports it as missing.
- Mitigation: apply it in the same session.

- Severity: low
- Concern: one commit here is not part of Stage A. It pins `cmdstanpy==1.3.2` for orion-prediction, because version 2.0.0 came out on 2026-12-15 and breaks every forecast on a fresh install (issue #5201). The CI check cannot pass without it.
- Mitigation: the pin is the version already running live. Merging rebuilds orion-prediction if the post-pull rebuild picks it up.

Issues opened: issue #5201, issue #5211, issue #5212. Issues closed: issue #5201. Issue #5155 closes with the live proofs.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5188
