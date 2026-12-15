## Why this exists

Orion's body economy cannot charge energy to the four families that make most of its market decisions, because their acts never measure any. An act is charged GPU time and watt-hours only from GPU leases that carry the act's own id. Topic-foundry runs, leisure Zelda sessions, dream hops and paintings all leased the GPU under some other id (a fresh id per model call, or the render attempt's id). Live, over 30 days: 0 of 65 topic-foundry acts, 0 of 44 leisure acts, 0 of 151 dream-hop acts and 0 of 348 painting acts matched a lease. (Painting detail, 30 d to 2026-12-08: 336 acts, 290 artifact_produced closed by the producer in ~1.6 min, 46 output_used from the week of 2026-11-30, 38 of which were closed as expired at 24 h after their producer close had already filled the cost.)

## The broader arc

The needs-not-cost drive design (docs/superpowers/specs/2026-12-08-needs-not-cost-drive-design.md, M5 energy charge) wants each want family to pay for the energy its acts use. That charge is blind for any family whose acts never get `wh_by_host`. The seam inventory (docs/superpowers/specs/2026-12-08-needs-not-cost-seam-inventory.md) found this gap.

## What came before

- PR #2977 added measured watt-hours, dollars and heat per act, joined by the act's correlation id to its GPU leases. It noted that painting acts did not share an id with their diffusion lease.
- PR #2975 fixed the same gap for co-play Zelda: every planner call carried the co-play act's id. This PR does the same for solo leisure, which PR #2975 did not cover.
- PR #4696 (merged) is the design that needs this energy number.

## Related tickets

- issue #4740: two families with 70% of market decisions never get per-act energy. This PR fixes it.
- issue #4755 (opened here): Prime's thought acts carry no id at all that a lease could match. It needs a change in the shared mind-loop runtime, so it is left out.

## What this changes

After deploy, every GPU lease of a topic-foundry run, a leisure session's planner calls, and a dream-hop or painting render carries its act's id. The act ledger's existing close-time fill then gives those acts GPU slot-seconds, watt-hours, dollars and heat. The hourly energy split counts those leases as charged to an act instead of "leased, no act".

## What this does not do

- It does not fix Prime (issue #4755).
- A topic-foundry run's embeddings (the vector host) take no GPU pool lease, so their energy is still not in the act.
- It does not refill old acts. Only acts closed after deploy are measured.
- It is not verified on the running system. It needs a deploy of four services first.

## Summary

- Gateway: new per-call option `gateway_lease_turn_id`. When set, the GPU lease carries it as `turn_correlation_id` instead of the envelope id. Each override is logged with both ids.
- Cortex-exec forwards the option to the gateway.
- Topic foundry: a training run sets the act's correlation id for every LLM call it makes (a context variable read by the LLM client).
- Hub leisure: the session's planner is bound to the play act id (`retro_self_start:<uuid>`), sent through the option because it is not a UUID.
- Thought: diffusion leases carry the act's correlation id (the stored one on retries), not the attempt id.
- New read-only eval and gate: services/orion-sql-writer/evals/act_lease_join_by_family.py.

## Outcome moved

Families with any measured act: before, topic_foundry.run, hub.retro_leisure, thought.dream_hop and thought.painting all had 0 acts joined to a lease (eval run 2026-12-08 since 2026-11-08). The control family hub.retro_watch had 24 of 48 joined since 2026-12-01. After deploy, the eval gate should pass for all four.

## Current architecture

`orion/grammar/act_ledger.py` `fill_close_cost` calls `orion/grammar/act_energy_fill.py` `act_energy_cost`, which reads `gpu_pool_events` rows whose `turn_correlation_id` equals the act's `correlation_id`. The gateway stamped each lease with the bus envelope's correlation id. Topic foundry and the leisure planner made a fresh envelope id per call (sharing one envelope id was rejected before, because orion-bus-mirror would read each reply then next request as a causal hop). orion-thought leased diffusion under the attempt id.

## Architecture touched

orion-llm-gateway (option read and lease stamp), orion-cortex-exec (option forward), orion-topic-foundry (training run), orion-hub (leisure planner), orion-thought (diffusion lease), orion-sql-writer evals.

## Files changed

- `services/orion-llm-gateway/app/pool_placement.py`: `LEASE_TURN_OPTION` and `caller_lease_turn_id`.
- `services/orion-llm-gateway/app/main.py`: the lease uses the caller's turn id; logs the override.
- `services/orion-llm-gateway/README.md`: documents the option.
- `services/orion-cortex-exec/app/executor.py`: forwards the option.
- `services/orion-topic-foundry/app/services/llm_client.py`, `training.py`, `act_emit.py`: run sets the lease turn; docs.
- `services/orion-hub/scripts/retro_leisure.py`, `retro_planner.py`: planner bound to the play act.
- `services/orion-thought/app/visual_steps.py`, `visual_chain.py`: diffusion lease names the act; note on the run-once route.
- `services/orion-durable-runs/app/physiology_report.py`: stale docstring updated.
- `services/orion-sql-writer/evals/act_lease_join_by_family.py`: eval and gate.
- Tests: gateway, cortex-exec (two), topic foundry, hub planner and leisure, thought, sql-writer eval, repo-level option-name check.

## Schema / bus / API changes

- Added: optional `options.gateway_lease_turn_id` on `llm.chat.request` (free-form options dict; no schema change).
- Removed: none.
- Renamed: none.
- Behavior changed: GPU leases of the four families carry the act id in `turn_correlation_id`.
- Compatibility notes: absent option means the old behavior. Envelope ids and reply channels stay per call.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
services/orion-llm-gateway: pytest tests/test_pool_dispatch.py -> 47 passed
services/orion-cortex-exec: pytest tests/test_caller_messages_verbatim.py tests/test_gpu_lease_forwarding.py tests/test_gateway_verb_passthrough.py -> 13 + 17 passed
services/orion-hub: pytest tests/retro/test_planner_v2.py tests/retro/test_leisure.py tests/retro/test_experience.py tests/retro/test_room_memory.py tests/test_retro_leisure_self_start.py -> 261 passed
services/orion-thought: pytest tests/test_visual_steps.py tests/test_visual_chain_gpu_lease.py -> 74 passed
services/orion-topic-foundry (in its image): pytest tests -> 214 passed, 3 failed; the same 3 fail on main (test_chat_corpus_builder_stages, two test_drift_bands label tests), not touched here
services/orion-durable-runs: pytest tests/test_physiology_report.py -> 38 passed, 1 skipped
repo: pytest tests/test_gateway_lease_turn_option_name.py services/orion-sql-writer/tests/test_act_lease_join_eval.py -> 3 passed
```

## Evals run

```text
python3 services/orion-sql-writer/evals/act_lease_join_by_family.py --since '2026-12-01 00:00+00'
family|acts|joined_to_lease|wh_measured
topic_foundry.run|16|0|0
hub.retro_leisure|18|0|0
thought.dream_hop|36|0|0
thought.painting|73|0|0
prime|17|0|0
hub.retro_watch|48|24|24   (control: already joined)
```

Baseline only. The gate run after deploy is the live proof.

## Docker/build/smoke checks

```text
No image build. Topic-foundry tests ran inside the existing orion-topic-foundry image.
```

## Orion review answers (round 2)

- Gate floor raised: wh/joined >= 0.95 (expected ~0.99: 1 of 336 paintings and 4 of 43 leisure acts had no producer close in 30 d).
- Eval prints thought.painting split by signal (artifact_produced, output_used) and, per stamping holder, leases whose turn id is no act's (gateway logs keep about one day in journald, so this count comes from gpu_pool_events).
- orion/grammar/act_energy_fill.py is already a CI trigger: orion/grammar/** starts the sql-writer workflow, which runs the whole services/orion-sql-writer/tests folder (test_act_energy_fill.py included).

## Review findings fixed

- Finding: a gateway log line now prints the act id, so it no longer matches its envelope.
  - Fix: `gateway_lease_turn_override env_corr=... lease_turn=...` logged on every override.
  - Evidence: services/orion-llm-gateway/app/main.py.
- Finding: the option is trusted as sent.
  - Fix: the override log line, and the README says so.
  - Evidence: README row.
- Finding: the option name is copied in four services.
  - Fix: tests/test_gateway_lease_turn_option_name.py checks all four.
  - Evidence: 1 passed.
- Finding: the cortex-exec test only checked a list.
  - Fix: test_gpu_lease_forwarding.py runs the real step and checks `ChatRequestPayload.options`.
  - Evidence: 17 passed.
- Finding: a stage row marked opened with no stored act id fell back to the current step's id.
  - Fix: it falls back to the attempt id.
  - Evidence: visual_steps.py; tests pass.
- Finding: stale docstrings (act_emit, physiology_report, run-once route).
  - Fix: updated.
- Finding: eval example missed thought.painting; no raise-path test for the context reset.
  - Fix: both added.

## Restart required

Deploy only from the primary main checkout after merge (agent does not deploy):

```bash
scripts/safe_docker_build.sh orion-llm-gateway up -d --build
scripts/safe_docker_build.sh orion-cortex-exec up -d --build
scripts/safe_docker_build.sh orion-topic-foundry up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-thought up -d --build
```

Gateway first: until it is deployed, the new option is ignored and nothing changes.

## Risks / concerns

- Severity: low. Concern: any bus caller can name any act in the option. Mitigation: every override is logged with both ids; the value only moves cost between acts.
- Severity: low. Concern: many leases now share one turn id. Mitigation: the reviewer traced the pool's turn-to-hold map, duplicate checks (keyed on request id), the hourly split and the per-act fill; none double-counts.
- Severity: medium. Concern: UNVERIFIED live. Mitigation: after deploy run the eval gate with `--since` at deploy time and `--require topic_foundry.run,hub.retro_leisure,thought.dream_hop,thought.painting`.
- Issues opened: issue #4755. Issues closed: issue #4740 (by this PR; keep a verify-live check after deploy).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4757

🤖 Generated with [Claude Code](https://claude.com/claude-code)
