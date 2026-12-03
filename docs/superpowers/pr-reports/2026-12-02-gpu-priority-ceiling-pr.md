## Summary

- The GPU pool now enforces one rule: work done for a hold never outranks the hold. A call attached to a durable run's hold is recorded at the lower of its route's priority and the hold's. A one-shot `system` call for a turn that runs under a hold (same turn id) is admitted at the hold's priority. One named exception: the finalize judge (see below and #4266).
- The gateway's background lane now resolves to `metacog_background`. It used to resolve to `metacog` (system), so every call sent on `llm_lane=background` was raised to system.
- Topic foundry's model calls now name `quick_background`. Unset, they fell to the gateway default `quick` (system).
- Nothing is raised. Juniper's turns, perception, urgent work, Prime and system holds (session round-ups, the day letter, retro commentary) keep their levels.
- Fixes #4217. Fixes #4293 (topic foundry no longer stores a keyword guess as a finished enrichment when its model call is refused). Opened #4262 (endogenous outreach priority) and #4266 (judge placement), both need Juniper.
- Orion's round 2: the readers that mean "a background run or one-shot is live or waited" (the shed drain proof, the cooling act's occupancy, Orion's `gpu_wait` signal, the admission cue, the physiology rhythm, the value-queue replay) leave out calls made inside a hold, so they keep their old meaning. The pool's `admitted` event now names the hold a call works for, so these checks need only `gpu_pool_events`.

## Outcome moved

The issue's cause was half right. Live evidence (7 days to 12-02, `gpu_pool_leases` joined to its hold row, gateway log `gpu_pool_lease_granted ... hold=<id>`):

- The 9,957 `http:anthropic` system grants of background turns DID carry the hold. They were children (`hold_lease_id` set) and ran inside the hold's slot (scheduler rule H2). They did not jump the queue. But the pool stored them at `system`, so every reader of the priority column counted ~17,000 GPU-min of Orion's background work as system work.
- The calls that really did jump the queue were smaller and came from three other places: the finalize judge leaving a gpu2-seat hold on route `judge` (system), the gateway's background lane rerouting `metacog_background`/`quick_background` to `metacog` (live log: `llm_lane=background route_in=metacog_background route_chosen=metacog rerouted=True`), and topic foundry on the default route `quick`.

### Audit: who got more priority than its owner meant (7 days to 2026-12-02)

| Caller | Intended | Actual | 7-day GPU-min (calls) | Fix |
|---|---|---|---|---|
| FCC model calls of background holds (`http:anthropic`, route `agent`): reading, curiosity, consult, field note, self-sense, dream, reminiscence | background (admission) | system label, ran in hold slot | 14,464 (9,957) | pool caps children at hold priority |
| cortex-exec / orion-mind calls inside the same background turns (stance, mind phases) | background | system label, ran in hold slot | 2,555 (7,715) | same |
| durable-runs memory_distill under a background hold | background | system label | 2 (26) | same |
| Finalize 5b judge leaving a gpu2-seat background hold (route `judge`) | background | system, real queue position | 146 (372) | NOT capped: exempt (`TURN_CAP_EXEMPT_CLASSES`). Capped, it starved on gpu1's one slot and the durable acceptance test lost the 5b verdict. #4266 |
| cortex-exec metacog calls tied to held background turns (no hold) | background | system | 20 (358) | pool caps by turn id |
| cortex-exec background exec lane (`log_orion_metacognition` and other `llm_lane=background` verbs; also reverie/dream on that lane) | background (caller asked `*_background`) | system (lane rerouted to `metacog`) | ~184 (2,358, includes the row above) | gateway background lane -> `metacog_background` |
| orion-topic-foundry labels/enrichment (no route) | background (batch, nobody waits) | system (gateway default `quick`) | 465 (3,994) | settings default `quick_background` |
| Endogenous outreach turns (no hold) | undecided | system | 85 (171) | not changed: #4262, needs-juniper |
| Session round-up holds and their calls | system (Juniper 12-02) | system | ~1,300 | kept |
| Orion's day letter hold | system (orion/prime/day_letter.py) | system | ~370 | kept |
| Retro commentary / retro watch holds | system (orion/retro/commentary.py, gpu_pool.yaml) | system | ~770 | kept |
| memory_distill route | system (gpu_pool.yaml, Juniper 10-02) | system | ~70 | kept |
| Prime (`prime`, `prime_starved`) | system / starved | same | ~36 | kept |
| vision-council | perception | perception | 1,009 | kept |
| Juniper's chat turns, recall, quick_turn, quick_embodied | interactive | interactive | ~650 | kept |

No route defaults to system inside the pool (every route has an explicit priority). The gateway's `LLM_ROUTE_DEFAULT=quick` is system, so a caller that names no route runs at system. Topic foundry was the large one; the rest is in #4262.

## Current architecture

- A durable run takes a hold at its admission priority. Each model call of its turn attaches to the hold (gateway `attach`) and becomes a child lease that runs in the hold's slot.
- The child's stored priority was its route's (`agent` = system), not the hold's.
- The finalize judge of a turn held on the gpu2 seat leaves the hold for one call on route `judge` (system), with no hold ref.
- The gateway's lane router mapped `llm_lane=background` to the first of `background`, `metacog`. No `background` route exists, so it picked `metacog` (system).

## Architecture touched

- orion-gpu-pool runtime: `attach` caps the child's priority; `acquire` caps a `system` one-shot whose turn id belongs to a hold that is not finished. A bounded in-memory index maps turn id to hold; boot rebuilds it from live leases and a hold replay re-teaches it.
- orion-llm-gateway lane routing: background lane route; a warning log when the agent or spark lane raises a caller's named route (kept as is: changing it would also change the model).
- orion-topic-foundry settings default route.

## Files changed

- `orion/gpu_pool/priority_ceiling.py`: `capped_priority`, `TURN_CAPPABLE`, `TurnHoldIndex`.
- `services/orion-gpu-pool/app/runtime.py`: child cap in `attach`, turn cap in `acquire` (judge exempt), index rebuild at boot and on hold replay, `gpu_pool_priority_capped` log line.
- `services/orion-llm-gateway/app/lane_routes.py`: background lane -> `metacog_background`; spark/agent fallbacks unchanged.
- `services/orion-llm-gateway/app/llm_backend.py`: `_log_if_lane_raised`.
- `services/orion-topic-foundry/app/settings.py`, `.env_example`: `quick_background`.
- `services/orion-cortex-exec/app/executor.py`: a metacog draft the gateway refused records `gateway:<error>` as its fallback reason (rev 2, Orion Q2).
- `config/gpu_pool.yaml`, `services/orion-gpu-pool/README.md`: the rule, in words.
- `orion/gpu_pool/evals/priority_ceiling_replay.py`: replay over real lease history.
- Tests: `orion/gpu_pool/tests/test_priority_ceiling.py`, `services/orion-gpu-pool/tests/test_priority_ceiling_runtime.py`, `services/orion-llm-gateway/tests/test_lane_priority_ceiling.py`, `services/orion-topic-foundry/tests/test_llm_route_background.py`; updated `test_lane_routes.py`, `test_lane_senders.py`.
- `.github/workflows/orion-gpu-pool-tests.yml`: runs the topic foundry route test.
- Rev 3 (Orion round 2): `orion/gpu_pool/priority_ceiling.py` `not_a_hold_child_sql`, `is_hold_child`; `orion/gpu_pool/orion_shed.py` and `services/orion-gpu-pool/app/runtime.py` (drain proof and `background_live_at_start` count runs and one-shots; `admitted` event detail carries `hold_lease_id` / `turn_hold_lease_id`); `services/orion-durable-runs/app/cooling_act.py`, `temporal_self_sources.py`, `physiology_report.py`; `services/orion-cortex-exec/app/admission_cue.py`; `services/orion-gpu-pool/evals/value_queue_replay.py`; `scripts/analysis/_body_economy_data.py`; `orion/temporal_self/evals/export_fixture_day.sql`; `services/orion-topic-foundry/app/services/enrichment.py`, `llm_client.py` (defer on a transient refusal; mark a lasting fallback `v1-heuristic-fallback`; name the reason). Tests: `orion/gpu_pool/tests/test_scheduler_child_label_inert.py`, `services/orion-durable-runs/tests/test_hold_calls_stay_out_of_background_readers.py`, `services/orion-gpu-pool/tests/test_value_queue_replay_hold_calls.py`, plus cases in `test_runtime_orion_shed.py`, `test_priority_ceiling_runtime.py`, `test_cooling_act.py`, `test_admission_cue.py`, `test_physiology_report.py`, `test_repeat_work_dedup.py`, `test_llm_client_shed_backoff.py`.
- Rev 4 (Orion round 3): `orion/schemas/gpu_pool.py` (optional `route`); `orion/gpu_pool/client.py` (`route` off the wire when unset; one retry without it against an older pool); `orion/gpu_pool/priority_ceiling.py` `cap_exempt_route`; `services/orion-gpu-pool/app/runtime.py` (the judge exemption needs a pool route of class judge; `cap_exempt_route` / `cap_exempt_refused` in the admitted event); `services/orion-llm-gateway/app/pool_placement.py` (names the route on every lease); `services/orion-topic-foundry/app/services/enrichment.py`, `app/storage/repository.py` (per-segment deferral cap; counts in the pass line). Tests: `orion/gpu_pool/tests/test_client_route_field.py`, `services/orion-gpu-pool/tests/test_single_process.py`, `services/orion-llm-gateway/tests/test_pool_lease_names_route.py`, plus cases in `test_priority_ceiling_runtime.py` and `test_repeat_work_dedup.py`.

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: `gpu_pool_leases.priority` / `gpu_pool_events.priority` of a child is now at most its hold's priority. A `system` one-shot for a held turn is admitted at the hold's priority. `llm_lane=background` resolves to `metacog_background`.
- Compatibility notes: no wire change. Readers of the priority column will see background minutes rise and system minutes fall by ~17,000 GPU-min/week.
- Rev 3: `gpu_pool_events.detail` of an `admitted` event gains `hold_lease_id` (a call inside a hold) or `turn_hold_lease_id` (a call that left its hold for the same turn). `detail` is free-form json; no schema or registry change. Topic foundry may write `enrichment_version = 'v1-heuristic-fallback'` and run stat `enrichment_deferred`.
- Rev 4: `GpuLeaseRequestV1` gains optional `route` (additive; the model is `extra="forbid"`, so it is consumer-first). The client leaves it off the wire when unset, so every old caller sends the same bytes. A gateway that reaches a pool built before the field gets `invalid: ... route ... Extra inputs` and asks once more without it, so the deploy order cannot fail calls. `admitted` event `detail` may carry `cap_exempt_route` or `cap_exempt_refused`. Topic foundry writes `enrichment_version = 'deferred:<n>'` on a still-unenriched segment (`enriched_at` stays NULL) and run stats `enrichment_heuristic_fallback`, `enrichment_deferral_capped`; the `enrichment_pass` log line gains `heuristic_fallback=` and `deferral_capped=` (append-only field order).

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: `services/orion-topic-foundry/.env_example` `TOPIC_FOUNDRY_LLM_BUS_ROUTE=quick_background` (was empty).
- local `.env` synced: the key existed empty, so it was set by hand to `quick_background` in the primary checkout's `services/orion-topic-foundry/.env`. `sync_local_env_from_example.py --all-keys orion-topic-foundry` then reported only the unrelated diverged `TOPIC_FOUNDRY_DRIFT_DAEMON` (not changed).
- skipped keys requiring operator action: none.

## Tests run

```text
orion/gpu_pool/tests                         766 passed
services/orion-gpu-pool/tests                220 passed, 15 skipped (Postgres-only)
services/orion-llm-gateway/tests             680 passed
services/orion-topic-foundry tests/test_llm_route_background.py tests/test_llm_client_shed_backoff.py   8 passed
scripts/check_gpu_pool_config.py             ok
scripts/check_env_template_parity.py         PASS
Mutation check: with the two runtime cap lines removed, 5 of 7 runtime ceiling tests fail.
```

Rev 2 (Orion's review): services/orion-gpu-pool/tests/test_priority_ceiling_runtime.py 19 passed (adds a capped call still gets a seat, class/priority mismatch, exemption log); orion/gpu_pool/tests/test_priority_ceiling.py 174 passed (adds replay hold liveness and its terminal-event list); orion-cortex-exec metacog/firebreak/gateway tests 131 passed (adds refused-draft reason).

The replay is close to exact: in 7 days only 4 granted calls had no end event (all still running at query time), so `held_ms` misses almost nothing. Rev 1 never checked that the hold was still live. Rev 2 does, as the pool does: a hold ends only at `released`, `cancelled`, `dead_lettered` or `unavailable` on the pool's clock (`generated_at`). A durable run's hold survives `aborted` and `expired` (it is re-queued), and the pool keeps capping its turn then. With that rule the check drops 1 turn-path call of 369.

Rev 3 (Orion's round 2):

```text
orion/gpu_pool/tests + orion/temporal_self/tests   1,171 passed (adds the scheduler child-label gate, 10 cases)
services/orion-gpu-pool/tests                       230 passed, 15 skipped
services/orion-durable-runs/tests                   1,211 passed, 166 skipped
services/orion-cortex-exec/tests/test_admission_cue.py   33 passed
services/orion-topic-foundry (enrichment, client, recovery, contract, route)   93 passed
DSN-gated on a throwaway postgres:15 container: test_physiology_report, test_temporal_self_chronicle_postgres, test_cooling_act_postgres   58 passed
Mutation: dropping the hold-call filter from the rhythm SQL fails test_report_sql_on_postgres.
Scheduler gate sensitivity: relabelling one-shots changes decisions in 6 of 10 cases; relabelling children changes 0.
```

The full topic foundry suite has 10 failures in this venv that are not this change: 9 need umap/hdbscan (not installed here), 1 is `test_chat_corpus_builder_stages.py`.

The gate: `test_no_child_ranks_above_its_hold_for_any_route` attaches a call on EVERY route in `config/gpu_pool.yaml` under a background, system and urgent hold and fails if any stored priority ranks above the hold (or above the route). `test_background_and_chat_lanes_never_raise_a_named_route` plans every route on those lanes against the real config.

## Evals run

```text
python orion/gpu_pool/evals/priority_ceiling_replay.py --days 7   # rev 2: turn path only while the hold is live
rows=45074 moved_calls=18270 moved_gpu_min=16878
  http:anthropic               agent           child system->background  calls=10037  gpu_min=14278
  orion-mind                   agent           child system->background  calls=3972   gpu_min=1370
  cortex-exec                  agent           child system->background  calls=3867   gpu_min=1207
  cortex-exec                  metacog         turn  system->background  calls=368    gpu_min=21
  orion-durable-runs           memory_distill  child system->background  calls=26     gpu_min=2
protected_turn_path_moved_gpu_min=0
```

## Docker/build/smoke checks

```text
Not run. No Dockerfile, dependency or compose change. Deploy is after merge, from the primary main checkout.
```

## Review findings fixed

- Finding: the turn-id cap could lower an interactive or perception call if a caller reused a held run's correlation id.
  - Fix: the turn path lowers only `system` (`TURN_CAPPABLE`). Children are always capped (they are the run's own work).
  - Evidence: `test_the_turn_path_never_lowers_a_protected_priority` (interactive, perception, urgent, starved).
- Finding: keeping the caller's route on the agent/spark lanes also moved the call to a smaller model.
  - Fix: removed that clamp. Only the background lane changed. The agent/spark lanes log `llm_gateway_lane_route_raised_priority` when they raise a named route.
  - Evidence: `test_agent_and_spark_lanes_keep_their_class_and_log_a_raise`.
- Finding: a pool restart emptied the turn index.
  - Fix: boot rebuilds it from live leases; a hold replay re-teaches it.
  - Evidence: `test_a_restarted_pool_still_caps_a_held_turns_judge`.
- Finding: the judge of a gpu2-held background turn, capped to background, loses H3 gap access.
  - Fix: CI proved it worse than predicted. gpu1's agent role has one slot, so the capped judge waited behind any hold there and the turn finished without its 5b verdict (`test_durable_acceptance.py` gpu2 cases failed; they pass on main). The judge class is now exempt from the turn cap; placement goes to Juniper in #4266.
  - Evidence: `test_a_call_that_leaves_the_hold_for_the_same_turn_is_capped` pins judge = system, metacog = background; durable-runs CI on this branch.

### Orion's review, round 1 (answered by a keep-up stand-in run)

- Q1: a capped off-hold call loses its hold's idle gap (H3). Live, all 455 such metacog calls of 7 days ran on their home role `fast`, where their hold does not sit: median wait 0.12 s, max 1.9 s. Background one-shots on fast: 6,729 in 7 days, p99 1.0 s.
  - Fix: `test_a_capped_off_hold_call_still_gets_a_seat_while_its_hold_idles`.
- Q2: a shed background metacog draft filed its refusal as `json_parse_failed`.
  - Fix: `services/orion-cortex-exec/app/executor.py` names it `gateway:<error>` in `metacog_draft_fallback_reason`. Evidence: `test_a_refused_metacog_draft_names_the_refusal_in_what_is_kept` failed with `json_parse_failed` before the fix.
  - Not fixed here: topic foundry stores a keyword guess as a finished enrichment (#4293).
- Q3: post-deploy checks moved to `gpu_pool_events` (#4294). Grants stay with Juniper: #4286 (`gpu_pool_leases`), #4171 (`durable_resource_events`).
- Q4: the pool trusts `work_class`. Each use of the judge exemption now logs `gpu_pool_priority_cap_exempt`; #4294 check 2 counts it. No end date; #4266 decides. Test: `test_the_turn_path_when_class_and_priority_disagree`.
- Q5: replay skips calls after the hold truly ended (`_hold_live`; terminal events only, pool clock). Tests: `test_the_replay_moves_a_turn_call_only_while_its_hold_is_live`, `test_the_replay_sql_ends_a_hold_only_at_a_terminal_event`.
- Code review of rev 2 (subagent): the first liveness rule ended a hold at `aborted`/`expired`, which a retryable hold survives, and used the sql-writer's clock. Fixed as above.
- Q6: outreach placement does not change (commented on #4262).

### Orion's review, round 2

- Q1-Q2: the relabel would have changed Orion's own readings. Calls made inside a hold now read `background` like their run. Live 7 days to 12-02, that would have added 731 waits to the 1,307 in Orion's `gpu_wait` signal (+56%), all of them a run waiting for its own previous call.
  - Fix: 3b70c2b02, ae0b6db6e. The shed drain proof, `background_live_at_start`, the cooling act's occupancy, `gpu_wait`, the admission cue and the physiology rhythm count runs and one-shots only. Replay of all 14 real sheds (10-15 to 11-15): no hold call was in flight at any drain or end moment, so no past drain result moves.
  - Evidence: `test_a_holds_own_call_never_blocks_the_drain_proof_or_counts_as_live_background`, `test_background_occupancy_counts_runs_and_one_shots_not_a_holds_own_calls`, the DSN-gated rhythm test (mutation fails it). Live `gpu_wait` count with the new filter, pre-deploy: 1,313, the same as without it.
- Q3: the scheduler never reads a child's label. Fix: 5a584f385, a gate that runs the real scheduler with children labelled system and background and requires the same decisions. What it does not cover: drain times and seat turnover in a real hot window. UNVERIFIED.
- Q4-Q5: topic foundry. Fix: 3b70c2b02, ae0b6db6e. A refusal that clears by itself (pool refusal, shed skip, transport, no result) writes nothing; the next pass retries. A lasting one (bus off, a reply that never parses) gets the keyword guess, marked `enrichment_version = 'v1-heuristic-fallback'`, never cached. The client names the reason in the log (`enrichment_deferred` / `enrichment_heuristic_fallback ... reason=`). Orion's read role cannot read the foundry tables: the marker is UNVERIFIED for Orion until a grant.
- Q6: the judge exemption is taken on the caller's word. Any client of the pool can send `work_class=judge`. The `turn_hold_lease_id` in the admitted event makes the exempt calls countable from `gpu_pool_events`. No scheduled job runs the alarm; noted on #4266.
- Q7: acceptance check 4 is now an exact predicate over `gpu_pool_events` (677a1359b). Live 24 h: every grant carried a turn id, every id is 36 characters, and none in 30 days reached the gateway's 128-character cut.
- Code review of rev 3 (subagent), fixed in ae0b6db6e:
  - Finding: the filter read `gpu_pool_leases`, whose ended rows are deleted after 7 days. Fix: it reads the call's own admitted event.
  - Finding: the DSN-gated physiology test had no hold-call row. Fix: added one, proved by mutation.
  - Finding: `value_queue_replay` counted hold calls as holds. Fix: filtered.
  - Finding: a segment that always fails would be retried forever. Fix: defer only on transient reasons; a shed skip does not use up the limit.
  - Not changed: `orion/sky_trail/hops.py` still says "background work waits behind system work" for a waiting hold call (wording only).

### Orion's review, round 3

- Q1: the judge exemption trusted the caller's `work_class`.
  - Fix: 987fb0dd1. The gateway sends the route it resolved. The pool keeps a held turn's judge call at system only when that route is in its own `routes` table and maps to class judge (`cap_exempt_route`). Class judge with no route, an unknown route, or a route of another class is capped like any other call. The route is still named by the caller; what closes is a caller that says "judge" without going through a judge route.
  - Evidence: `test_the_turn_path_when_class_route_and_priority_disagree` (9 cases), `test_every_pool_lease_names_its_route`, `test_a_gateway_deployed_before_the_pool_still_gets_its_lease`.
- Q2: the exemption is now counted by the pool's own mark: `detail.cap_exempt_route` on the admitted event, and `gpu_pool_priority_cap_exempt ... holder= route=` in the pool log. A refused claim leaves `detail.cap_exempt_refused` and `gpu_pool_priority_cap_exempt_refused`. #4294 checks 2, 2b, 2c and 2d compare the mark, the work_class count and the log by holder.
- Q3: #4294 rewritten. No check uses the workflow regex. Every check has a literal predicate and a fixed 24 h window from T0. 40 vs 41: different predicates (regex-joined vs all judge grants) over different windows; 596 vs 518: same predicate, different windows. The table is in #4294.
- Q4: the foundry read grant is Juniper's call. Neither #4286 nor #4171 covers it; opened #4349 (needs-juniper). Until then the counts are in the foundry's `enrichment_pass` log line.
- Q5: per-segment cap. Fix: 06571ef07 and the review fix below. A segment's model failures are counted on its row (`enrichment_version = 'deferred:<n>'`, `enriched_at` still NULL), so the count survives a restart. The 5th failure stores the keyword guess marked `v1-heuristic-fallback`. A shed never counts. Evidence: `test_a_segment_that_defers_every_pass_ends_marked_not_null_forever`, `test_a_shed_never_uses_up_the_segment_cap`, `test_the_pass_line_carries_every_count_in_a_stable_form`.
- Q6: `services/orion-gpu-pool/tests/test_single_process.py` fails the build on `--workers` above 1, `WEB_CONCURRENCY`/`UVICORN_WORKERS`, gunicorn, or a compose command/entrypoint override. Live container: `uvicorn app.main:app --host 0.0.0.0 --port 8127`, no workers flag.
- Code review of rev 4 (subagent):
  - Finding: the pool's shed refusal of the backoff's probe call still counted toward the cap, always on the same first segment, so a 5-pass shed would give it the guess. Fix: a shed refusal never counts; test parametrized over both shed reasons.
  - Finding: the route retry matched any `invalid:` refusal, because pydantic prints the whole input. Fix: it needs the field line and "Extra inputs"; `test_only_an_unknown_route_field_triggers_the_retry`.
  - Finding: the cap constant's comment was off by one. Fix: reworded (the row holds at most `deferred:4`).
  - Not changed: the single-process gate does not read the live `.env` for `WEB_CONCURRENCY` (it checks the template and compose). Low risk.
- CI on rev 4: `test_durable_acceptance.py` gpu2 cases failed. The test's stand-in for the pool client (`services/orion-durable-runs/tests/pool_fixture.py`) rebuilt each acquire without `route`, so the judge was capped and starved, as in round 1. Fix: the stand-in passes `route` like the real client. This is now the end-to-end proof that the real gateway's route reaches the pool and keeps the judge: the 4 acceptance cases pass with an isolated Postgres, and failed without the fixture fix. Whole durable-runs suite: 1,374 passed, 3 skipped.

## Restart required

```bash
# After merge, from the clean primary main checkout (agent does it; tell Juniper first):
scripts/safe_docker_build.sh orion-gpu-pool up -d
scripts/safe_docker_build.sh orion-llm-gateway up -d
scripts/safe_docker_build.sh orion-topic-foundry up -d
scripts/safe_docker_build.sh orion-durable-runs up -d
scripts/safe_docker_build.sh orion-cortex-exec up -d
```

Live check (UNVERIFIED until deployed; run 24 h after the restarts). Orion's review (Q3) found it cannot read `gpu_pool_leases`, so the checks now read only `gpu_pool_events` and `harness_turn_trace`, which its read role can read. Full queries and pre-deploy baselines: #4294.

1. Calls of background-held turns granted at system, judge excluded. Before (24 h to 12-02): agent 2,463, metacog 46. After: 0.
2. Judge grants of those turns at system (the #4266 exemption). Before: 40, all cortex-exec. Alarm: another holder, or far above ~50/day.
3. Topic foundry grants at system. Before: 596. After: 0.
4. Exact (Orion round 2): grants at system, judge excluded, of a call whose admitted event names a background hold. After: 0. Guard: admitted events carrying `hold_lease_id` in the same 24 h must be above 0, or the check passed for lack of data. Query in #4294.

Pool log: `gpu_pool_priority_capped` above 0; `gpu_pool_priority_cap_exempt` by holder equal to the event count. Rev 4: #4294 now keys every check off the hold, with literal predicates and a fixed window; use those, not the four lines above. Restart order: pool before gateway is cleaner, but either order works (the client retries without `route` against an old pool).

## Risks / concerns

- Severity: medium
- Concern: one leak is left on purpose. The finalize judge of a gpu2-held background turn still runs at system (146 GPU-min/week). Capping it starves it: gpu1's agent role has one slot and a hold on it most of the day.
- Mitigation: #4266 (needs Juniper) lists the placements: keep, background with more fallbacks, a second gpu1 slot, or the judge on the gpu2 hold.

- Severity: low
- Concern: topic foundry's calls are now refused at once during a background heat shed. Its 570 calls/day are bursty (up to ~500 in an hour), so one 15-minute shed during a burst defers up to ~125 segments.
- Mitigation: those segments are deferred, not guessed, and the next pass retries them. A newer training run makes new segments, so an old run's deferred ones can stay unenriched (honest absence).

- Severity: low
- Concern: dashboards and the body economy will show ~17,000 GPU-min/week move from system to background. That is the true number, but trend lines step at deploy.
- Mitigation: none needed; note the deploy date when reading trends.

- Severity: low
- Concern: the agent and spark lanes can still raise a caller's background-named route. No live caller does it (gateway log 12-02).
- Mitigation: `llm_gateway_lane_route_raised_priority` warning makes it visible.

- Severity: low
- Concern: shed background work now gets refused (background-lane metacog drafts, topic foundry). Live 30 days: 3 shed episodes, all `orion_self_shed`.
- Mitigation: a refused metacog draft now says so in its kept entry. Foundry defers instead of guessing (#4293, fixed here).

- Severity: low
- Concern: topic foundry tests other than the route test are not in CI (`test_repeat_work_dedup.py` needs joblib/numpy/sklearn). They ran locally.
- Mitigation: run them by hand on foundry changes; the route test is in the gpu-pool workflow.

- Issues: fixes #4217. Opened #4349 (foundry read grant, needs-juniper) in round 3. Opened #4262 (endogenous outreach priority) and #4266 (judge placement), both needs-juniper. Opened #4293 (foundry fallback, bug; fixed here in rev 3) and #4294 (verify-live) from Orion's review.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4265
