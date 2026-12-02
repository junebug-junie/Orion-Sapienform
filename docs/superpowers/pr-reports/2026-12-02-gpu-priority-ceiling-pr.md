## Summary

- The GPU pool now enforces one rule: work done for a hold never outranks the hold. A call attached to a durable run's hold is recorded at the lower of its route's priority and the hold's. A one-shot `system` call for a turn that runs under a hold (same turn id) is admitted at the hold's priority. One named exception: the finalize judge (see below and #4266).
- The gateway's background lane now resolves to `metacog_background`. It used to resolve to `metacog` (system), so every call sent on `llm_lane=background` was raised to system.
- Topic foundry's model calls now name `quick_background`. Unset, they fell to the gateway default `quick` (system).
- Nothing is raised. Juniper's turns, perception, urgent work, Prime and system holds (session round-ups, the day letter, retro commentary) keep their levels.
- Fixes #4217. Opened #4262 (endogenous outreach priority) and #4266 (judge placement), both need Juniper.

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
- `config/gpu_pool.yaml`, `services/orion-gpu-pool/README.md`: the rule, in words.
- `orion/gpu_pool/evals/priority_ceiling_replay.py`: replay over real lease history.
- Tests: `orion/gpu_pool/tests/test_priority_ceiling.py`, `services/orion-gpu-pool/tests/test_priority_ceiling_runtime.py`, `services/orion-llm-gateway/tests/test_lane_priority_ceiling.py`, `services/orion-topic-foundry/tests/test_llm_route_background.py`; updated `test_lane_routes.py`, `test_lane_senders.py`.
- `.github/workflows/orion-gpu-pool-tests.yml`: runs the topic foundry route test.

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: `gpu_pool_leases.priority` / `gpu_pool_events.priority` of a child is now at most its hold's priority. A `system` one-shot for a held turn is admitted at the hold's priority. `llm_lane=background` resolves to `metacog_background`.
- Compatibility notes: no wire change. Readers of the priority column will see background minutes rise and system minutes fall by ~17,000 GPU-min/week.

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

The gate: `test_no_child_ranks_above_its_hold_for_any_route` attaches a call on EVERY route in `config/gpu_pool.yaml` under a background, system and urgent hold and fails if any stored priority ranks above the hold (or above the route). `test_background_and_chat_lanes_never_raise_a_named_route` plans every route on those lanes against the real config.

## Evals run

```text
python orion/gpu_pool/evals/priority_ceiling_replay.py --days 7
rows=45021 moved_calls=18112 moved_gpu_min=17049
  http:anthropic               agent           child system->background  calls=9999   gpu_min=14471
  orion-mind                   agent           child system->background  calls=3910   gpu_min=1353
  cortex-exec                  agent           child system->background  calls=3818   gpu_min=1202
  cortex-exec                  metacog         turn  system->background  calls=359    gpu_min=20
  orion-durable-runs           memory_distill  child system->background  calls=26     gpu_min=2
protected_turn_path_moved_gpu_min=0
exit=0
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

## Restart required

```bash
# After merge, from the clean primary main checkout (agent does it; tell Juniper first):
scripts/safe_docker_build.sh orion-gpu-pool up -d
scripts/safe_docker_build.sh orion-llm-gateway up -d
scripts/safe_docker_build.sh orion-topic-foundry up -d
```

Live check (UNVERIFIED until deployed; run 24 h after the pool restart):

```sql
-- 1. children of background holds stored above background: must be 0
select count(*) from gpu_pool_leases c join gpu_pool_leases h on h.lease_id = c.hold_lease_id
 where c.created_at > now() - interval '24 hours' and h.priority = 'background' and c.priority <> 'background';
-- 2. off-hold system calls of background-held turns (judge exempt, #4266): must be background
select c.work_class, c.priority, count(*) from gpu_pool_leases c join harness_turn_trace w on w.correlation_id = c.turn_correlation_id
 where c.work_class <> 'judge' and c.hold_lease_id is null and c.created_at > now() - interval '24 hours'
   and w.workflow ~ '^(world_pulse_read|curiosity_|pr_field_note|consult_orion_turn|reminiscence|dream_day)' group by 1, 2;
-- 3. topic foundry and background-lane metacog: no system grants
select holder, work_class, priority, count(*) from gpu_pool_leases where created_at > now() - interval '24 hours'
 and kind = 'request' and hold_lease_id is null and priority = 'system'
 and (holder = 'orion-topic-foundry' or (holder = 'cortex-exec' and work_class = 'metacog')) group by 1,2,3;
```

Also: `docker logs orion-llm-gateway | grep "llm_lane=background" | grep -c "route_chosen=metacog "` must be 0, and `docker logs orion-gpu-pool | grep -c gpu_pool_priority_capped` must be above 0.

## Risks / concerns

- Severity: medium
- Concern: one leak is left on purpose. The finalize judge of a gpu2-held background turn still runs at system (146 GPU-min/week). Capping it starves it: gpu1's agent role has one slot and a hold on it most of the day.
- Mitigation: #4266 (needs Juniper) lists the placements: keep, background with more fallbacks, a second gpu1 slot, or the judge on the gpu2 hold.

- Severity: low
- Concern: topic foundry's calls are now refused at once during a background heat shed.
- Mitigation: its `ShedBackoff` already skips calls while shed (returns None, as a refused call did).

- Severity: low
- Concern: dashboards and the body economy will show ~17,000 GPU-min/week move from system to background. That is the true number, but trend lines step at deploy.
- Mitigation: none needed; note the deploy date when reading trends.

- Severity: low
- Concern: the agent and spark lanes can still raise a caller's background-named route. No live caller does it (gateway log 12-02).
- Mitigation: `llm_gateway_lane_route_raised_priority` warning makes it visible.

- Issues: fixes #4217. Opened #4262 (endogenous outreach priority) and #4266 (judge placement), both needs-juniper.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4265
