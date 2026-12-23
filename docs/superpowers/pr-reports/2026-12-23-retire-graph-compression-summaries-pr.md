# Retire the model-written region summaries

Fixes #4650
Fixes #4642

## Why this exists

A service could ask a model to describe clusters of Orion's memory, and nothing ever read the answers. The service is `orion-graph-compression`. No live recall picks a profile that loads its text, and the table it writes to is empty. Juniper chose to retire the model part (issue #4650, option b).

## The broader arc

No broader arc found. I searched `docs/superpowers/specs/` and the issue list for graph compression. The service comes from the plan `docs/superpowers/plans/2026-06-06-graph-compression-service.md`. This removes one part of it.

## What came before

- PR #4624 made the summary request work by sending it through cortex. This removes most of what it added.
- PR #4690 fixed the listener that queues regions. That listener stays.

## Related tickets

- Nothing reads the summaries, so someone had to choose a reader or retire them: issue #4650. This closes it.
- The summaries could be recalled but were not recorded as one of Orion's experiences: issue #4642. This closes it because nothing writes model summaries any more. It does not answer the question for other cached text.
- Nothing ever sends the message that queues a region: issue #4623. It was already closed and parked before this. Nothing sends that message today either.
- Any non-empty model reply was stored as a summary, with no check: issue #4651. It was already closed and parked. The code it describes is now gone.
- A hung model call could stall one pass for about an hour: issue #4652. It was already closed and parked. The code it describes is now gone.

## What this changes

Orion and Juniper see no difference today, because no summary was ever stored. If a region is ever queued, it gets one fixed line: its scope, its kind, its size and three sample names. No model is asked. The line now shows names as plain words, where it used to show codes such as `solar%20system`.

## What this does not do

- It does not remove the service, the clustering, the tables, the database role, or the recall code that could read regions.
- It changes no database table and deletes no data.
- It does not make anything queue a region. The service still has no work to do.
- It is not verified on the running system. It is not deployed.

## Summary

- Deleted the cortex verb `graph_compression_summarize`, its prompt, its price family and its integration exemption.
- `app/summarizer.py` is now one function that builds the structural line.
- Removed the token budget, the summary counters and the rest-mode skip from the worker.
- Removed six env keys from `orion-graph-compression`.
- Removed the service from the cortex request and result channels.
- Moved the service's tests to their own CI workflow, which now runs the whole suite.

## Outcome moved

One unused model path is gone. `summary_kind` can only be `structural`.

Live counts on 2026-12-23, read as `orion_readonly`:

- `compression_artifacts`: 0 rows.
- `recall_telemetry`: 91,149 rows, of which 0 used a `graph.compressions` profile or returned a `graph_compression` fragment.
- `llm_call_usage`: 0 rows for the verb `graph_compression_summarize`.

## Current architecture

Before this change, each pass clustered the graph and asked cortex for a sentence per cluster, within a token budget. It fell back to a structural line when cortex failed. While circe rested, the pass was skipped, so that no region kept the fallback line for good.

The skip had no other purpose: it ran only when `ENABLE_LLM_SUMMARIES` was on. The other rest-mode readers are untouched.

## Architecture touched

- `orion-graph-compression`: worker, summarizer, settings, compose, policy file, README, tests
- `orion-cortex-exec`: one entry in the list of verbs that skip the chat stance build
- Registries: `families.yaml`, `organs.yaml`, `channels.yaml`, the metric definition lock
- CI: `rest-mode-tests.yml`, new `orion-graph-compression-tests.yml`

## Files changed

- `services/orion-graph-compression/app/summarizer.py`: only the structural line is left, and it decodes quoted names
- `services/orion-graph-compression/app/worker.py`: no model call, no budget, no rest skip
- `services/orion-graph-compression/app/settings.py`, `.env_example`, `docker-compose.yml`: six keys removed
- `services/orion-graph-compression/config/compression_policy.v1.yaml`: removed the `summarization` block, which no code read
- `services/orion-graph-compression/README.md`: describes the structural line; rest-mode section and stale test count removed
- `services/orion-graph-compression/tests/`: tests for the model path and the rest skip replaced
- `orion/cognition/verbs/graph_compression_summarize.yaml`, `orion/cognition/prompts/graph_compression_summarize.j2`: deleted
- `orion/schemas/graph_compression.py`: `summary_kind` accepts only `structural`
- `orion/bus/channels.yaml`: the service no longer sends cortex requests or reads replies
- `config/physiology/families.yaml`, `config/integration/organs.yaml`: family and exemption removed
- `config/metrics/metric_definitions.lock.json`: re-locked with `check_definition_drift.py --update`, because the drift gate asked for it
- `services/orion-cortex-exec/app/executor.py` and `tests/test_turn_latency_l1_l3.py`: the verb's skip entry removed
- `services/orion-durable-runs/app/runner.py`, `scripts/check_cortex_routing.py`: comments that pointed at deleted code
- `.github/workflows/rest-mode-tests.yml`: the graph-compression step and path removed
- `.github/workflows/orion-graph-compression-tests.yml`: new. The removed step was the only CI that ran the worker tests, and most of those tests are not about rest mode
- `docs/superpowers/specs/2026-12-15-orion-rest-mode-design.md` and `-impact-inventory.md`: one table row each

## Schema / bus / API changes

- Added: none
- Removed: verb `graph_compression_summarize`; family `graph.compression`; `orion-graph-compression` on `orion:cortex:request` and `orion:cortex:result*`; the value `llm` in `CompressionRegionV1.summary_kind`
- Renamed: none
- Behavior changed: every region gets the structural line. A pass no longer waits while circe rests.
- Compatibility notes: `orion-graph-compression` is the only code that builds `CompressionRegionV1`. orion-recall reads database rows, not this model, and there are no old rows.

## Env/config changes

- Added keys: none
- Removed keys: `ENABLE_LLM_SUMMARIES`, `CORTEX_REQUEST_CHANNEL`, `CORTEX_RESULT_PREFIX`, `COMPRESSION_LLM_TIMEOUT_SEC`, `COMPRESSION_LLM_BUDGET_PER_TICK`, `COMPRESSION_MAX_TOKENS_PER_SUMMARY` (in this service only)
- Renamed keys: none
- `.env_example` updated: yes
- local `.env`: `sync_local_env_from_example.py --check` exits 0. The tool does not remove keys, so the six keys are still in the live `services/orion-graph-compression/.env`.
- skipped keys requiring operator action: none. The six leftover lines do nothing after the rebuild and can be deleted.

## Tests run

```text
services/orion-graph-compression/tests                             53 passed
services/orion-cortex-exec/tests/test_turn_latency_l1_l3.py        25 passed
tests/test_d1_swing3_role_sql.py tests/test_d1_swing3_boot_ddl.py  24 passed
services/orion-recall graph-compression tests (3 files)            11 passed
orion/rest_mode/tests, orion/gpu_pool/tests/test_rest_mode.py      58 passed
orion/physiology/tests                                            427 passed
orion/body_atlas/tests                                            365 passed
orion/temporal_self/tests                                         511 passed
orion/dig/tests                                                   697 passed, 3 skipped
orion/curiosity/tests/test_lived_voice_exclusion.py                13 passed
bus catalog tests (2 files), test_rebuild_affected_services.py    117 passed

orion-static-gates.yml: 57 of 58 steps run locally, all passed.
Not run locally: Hub frontend unit tests (needs an npm install; no Hub file changed).
```

Other workflows also start on these paths. I ran the parts that read the changed registries and left the rest to CI. The durable-runs suite was not run: that change is a docstring.

Two checks that the new tests are real: removing the name decoding fails one test, and adding any bus call to the worker's pass fails another.

## Evals run

```text
orion/integration/evals and the offline ablation eval: passed (inside the integration gate)
```

`orion-graph-compression` has no eval folder. This change removes a model path, so there is no output quality to measure.

## Docker/build/smoke checks

```text
docker compose --env-file .env_example config --no-env-resolution -q: exit 0
Image build: not run. A build would replace the tag the live container restarts from.
```

## Review findings fixed

- Finding: sample names in the structural line were URL-encoded, and this line is now the only summary.
  - Fix: decode each name after it is cut from its node id.
  - Evidence: `test_names_the_falkor_federators_quote_read_as_plain_words`
- Finding: the "asks no model" test caught only one way of using the bus.
  - Fix: the test now fails on any call to the bus.
  - Evidence: an added `bus.publish` in the worker makes it fail
- Finding (Orion, round 1): the "asks no model" test skipped the event step and the writer.
  - Fix: both now run for real against a recording bus; only the HTTP call to Fuseki is faked. The pass may send one message, the region announcement.
  - Evidence: a model request added inside the writer's event step makes it fail
- Finding (Orion, round 1): the rest-mode inventory still described the model route, and the reason a region is no experience of Orion's was deleted with the exemption.
  - Fix: the inventory row is corrected; the reason now sits above `orion:graph:compression:events` in `orion/bus/channels.yaml`.
- Finding: the README gave a wrong test count.
  - Fix: count removed.
- Finding: the six keys are still in the live `.env`.
  - Not changed here. See Env/config changes.

## Restart required

Two services need a rebuild for this to take effect:

- `orion-graph-compression`: its own code changed.
- `orion-cortex-exec`: it runs verbs, and its image copies the verb files and `executor.py`.

The order does not matter. An old `orion-graph-compression` that asks for a missing verb falls back to the structural line.

Run from the clean primary `main` checkout, after Juniper's yes, with `ORION_DEPLOY_ASK` set:

```bash
scripts/safe_docker_build.sh orion-graph-compression up -d --build
scripts/safe_docker_build.sh orion-cortex-exec up -d --build
```

Other images copy a changed file but behave the same: `orion-durable-runs` (`families.yaml`, `organs.yaml`, a docstring), and `orion-hub`, `orion-sql-writer`, `orion-prediction` and `orion-explorer` (`organs.yaml`). They can wait for their next deploy.

The post-pull rebuild script is broader. `rebuild_affected_services.py --base origin/main` lists 19 services for this diff, including Hub. A pull that runs it restarts all 19.

## Risks / concerns

- Severity: low
- Concern: with nothing queueing regions and nothing reading them, the whole service does no work.
- Mitigation: none here. Keeping it was part of the decision, and removing it needs a new one.

- Severity: low
- Concern: no live number will change after the deploy. Nothing queues a region (issue #4623, parked), so the queue, the stored regions and the model calls are 0 before and stay 0 after. Only the container's settings change: the six keys are gone. Orion cannot read those from a turn.
- Mitigation: the code path is covered by the test only. UNVERIFIED live until something queues a region.

- Severity: low
- Concern: the recall profiles `graph.compressions.*` and their adapter stay, with no caller. If one is ever chosen, the text Orion sees starts with `[structural]`. If the stored text cannot be read back, recall writes its own line instead: `[graph compression] ... kind=structural`.
- Mitigation: none here. Removing them goes with removing the service.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5751
