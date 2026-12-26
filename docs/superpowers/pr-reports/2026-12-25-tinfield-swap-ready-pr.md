## Why this exists

Swapping the model on hecate used to mean changing the settings of shared services and recreating them, and earlier swaps broke Orion's work because the new model's server handled JSON differently. Juniper asked on 2026-12-25 to get hecate ready to swap to Tinfield-1, and to check everything that runs there: curiosity, letters and any other work that lands on its lent cards.

## The broader arc

Finding out whether Tinfield-1, on the Lapilli engine, should do Orion's slow, deep work instead of today's 27B model. The design is `docs/superpowers/specs/2026-12-23-lapilli-tinfield-hecate-2x-3x-v100-design.md`. In 30 paired repo tasks Tinfield passed 27 and the 27B passed 22, which does not prove either is better (p = 0.125). This makes a swap possible. It does not decide it.

## What came before

- PR #5854 added Lapilli and Tinfield as a test engine for hecate. This lets that engine do the lane's normal work, once approved.
- PR #5894 added the locked debug lane. A swap uses that lane: open it, change the engine, close it, accept the new model.
- PR #5863 (open) edits the same Lapilli README. The two need a look at merge time.

## Related tickets

- The memory distiller's request for JSON was dropped by the gateway, so only the prompt asked for it. The gateway now sends it. Fixes #5809 (issue #5809).
- Test calls sent straight to the gateway's OpenAI address skip its JSON repair on Strata. Not changed here: issue #5580.
- hecate's lane was never checked live with two system messages. Not changed here, and a swap needs the same check on Tinfield: issue #4060.

## What this changes

- After this is deployed, swapping hecate to Tinfield or back means changing the engine on hecate only. Nothing on athena restarts.
- Only a model approved for that lane in `config/llm_profiles.yaml` gets Orion's work. The test profile still gets none outside a debug lane.
- Work that is already running keeps its model, even when someone swaps too early.
- Short background calls no longer start thinking and use up their small token limit, on any engine.
- Nine places that asked for JSON only in words now really request it.
- An answer cut off in the middle of its JSON is a named failure on Lapilli. It is not patched up and used.

## What this does not do

- It does not swap anything. hecate still runs the 27B, and nothing is deployed.
- It does not show that Tinfield answers Orion's steps well. The checks here use Lapilli's real rules and server code with scripted answers. A live replay on both models is still needed, and it means stopping the 27B again.
- Not every caller was built as a test case. The core-page fold and the mind-understanding steps were not. The Claude Code runs did not cover answered Orion tool calls or resuming an older session.
- The town scene writer and the reverie dice question still ask for JSON only in words. The dice question is in a 14-day trial, so its request stays as it was tried. The curiosity register judge already refuses both of this lane's models.
- A letter longer than about 8,000 tokens could still be cut if Tinfield thinks to its limit.
- **UNVERIFIED on the running system.**

## Summary

- The pool follows the model announced on hecate when its profile says `serves_role: agent-deep`. The grant carries the engine, and the gateway and route view use it.
- Thinking is off by default for the fast and metacog classes on every engine. It was llama.cpp only.
- `json_object_only` without a schema now sends `response_format`.
- Cut or empty JSON on Lapilli becomes a 502-shaped failure. The thinking judge is then asked again without thinking.
- Curiosity hop readings get the 6,000 tokens they ask for instead of the default 512. This comes from the code: these readings are started by hand, and none ran in the 14 days before 2026-12-25.
- New request builders, tests and a live replay runner in `services/orion-lapilli-host`.

## Outcome moved

37 of 37 tested JSON request kinds are accepted by Lapilli's own checks. 12 of 12 tested Claude Code run kinds finish against its real server code with a scripted model. Not measured live.

## Current architecture

`config/gpu_pool.yaml` names one engine per lane. Another engine could run there only inside a debug lane, or with a changed config and a recreated pool and gateway.

## Architecture touched

GPU pool, LLM gateway, route view, the final thinking judge, the shared context-overflow check, and the callers listed below. `config/gpu_pool.yaml` is unchanged.

## Files changed

- `orion/gpu_pool/discovery.py`, `services/orion-gpu-pool/app/runtime.py`, `app/main.py`: the pool follows an approved stand-in.
- `orion/gpu_pool/route_view.py`, `services/orion-llm-gateway/app/pool_placement.py`: readers use the engine on the grant.
- `config/llm_profiles.yaml`: the approved Tinfield profile.
- `services/orion-llm-gateway/app/{llm_backend,passthrough_proxy,structured_output,fast_thinking}.py`: thinking default, JSON request, cut JSON.
- `orion/harness/finalize.py`, `orion/fcc/context_budget.py`: retry a cut judge answer, know Lapilli's overflow words.
- `orion/cognition/compactor/map_reduce.py`, `orion/journaler/worker.py`, `orion/memory/crystallization/concept_relation.py`, `orion/embodiment/town_sim_bridge.py`, `services/orion-cortex-orch/app/workflow_runtime.py`, `services/orion-thought/app/reverie.py`, `services/orion-hub/scripts/retro_planner.py`: ask for JSON.
- `services/orion-cortex-exec/app/executor.py`: hop-reading budget.
- `services/orion-durable-runs/app/runner.py`: a cut memory answer keeps its reason.
- `services/orion-lapilli-host/`: compose profile switch, swap steps, request builders, replay runner, tests.
- `scripts/check_leased_lane_callers.py`: names the two offline evals.
- `.github/workflows/orion-durable-runs-tests.yml`: a longer time limit for the main job.
- `.github/workflows/orion-gpu-pool-tests.yml`: installs what the caller tests need, and runs when those callers change.

## Schema / bus / API changes

- Added: none on the wire. `serves_role` is a new optional key on a model profile.
- Removed: none
- Renamed: none
- Behavior changed: today's lanes also get thinking off by default for fast and metacog calls, and real JSON requests where only words were sent. On Strata a cut memory answer now fails as `answer_cut_at_max_tokens`.
- Compatibility notes: older profile readers ignore `serves_role`. The pool and the gateway must both be on this code before a swap: an older gateway refuses named Deep Thinker calls on the stand-in.

## Env/config changes

- Added keys: `LAPILLI_PROFILE`, optional, given on the command line on hecate at a swap. Its default is the test profile.
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed, the default is in the compose file.
- local `.env` synced: not needed.
- skipped keys requiring operator action: none

## Tests run

```text
orion/gpu_pool + orion-lapilli-host     1270 passed, 8 skipped (Lapilli alone after Orion's second review: 242 passed, 8 skipped; the 8 are prose answers in the cut-JSON test)
orion-gpu-pool                          291 passed, 17 skipped
orion-llm-gateway                       791 passed
orion-thought                           743 passed, 36 skipped
harness, journaler, embodiment,
  cognition, crystallization            1534 passed
orion/fcc                               548 passed (before the merge of main)
orion-durable-runs (3 touched files)    69 passed
orion-cortex-orch                       31 failures, the same 31 without this change (compared before the merge of main)
orion-cortex-exec                       NOT run as a whole: collecting the folder fails with "Verb already registered".
                                        The files for budgets, JSON, gateway, journal and executor ran one by one, no failures.
```

Undoing the "running work keeps its model" fix makes its new test fail.

## Evals run

```text
services/orion-lapilli-host/evals/lane_requests.py     37 of 37 request kinds accepted (offline)
services/orion-lapilli-host/evals/claude_requests.py   12 of 12 run kinds finished (offline, scripted model)
services/orion-lapilli-host/evals/run_lane_replay.py   NOT RUN: needs both models live
json_object on today's fast lane (llama.cpp, live, made-up requests, 4 calls each way):
  town_forecast     4 of 4 usable with it, 4 of 4 without
  journal.compose   4 of 4 usable with it, 4 of 4 without; only without it some came wrapped in other text
```

## Live checks for Orion's third review

```text
fast lane (llama.cpp), the same made-up sum, one call each:
  thinking not set   no thought, 11 tokens, wrong answer
  thinking off       no thought, 11 tokens, wrong answer
  thinking on        1,193 characters of thought, 475 tokens, right answer
fast lane, a turn that opens a picture: "I could not see the image."
Strata and the 27B: NOT MEASURED, no free seat
```

## Docker/build/smoke checks

```text
check_gpu_pool_config, check_leased_lane_callers, check_cortex_routing: ok
No image was built and no container was started.
```

## Review findings fixed

- Finding: work still running could move to the new model before anyone accepted it.
  - Fix: it stays on the model the lane had when the session opened.
  - Evidence: `test_work_already_running_never_changes_model_when_the_swap_comes_too_early`
- Finding: on Strata a cut memory answer lost its reason.
  - Fix: the runner raises `answer_cut_at_max_tokens`.
  - Evidence: `test_frozen_evidence_cut_answer.py`
- Finding: nothing tested the hop-reading budget.
  - Fix: a test pins it to 6,000.
  - Evidence: `test_hop_readings_get_the_room_the_supervisor_asks_for`
- Finding: the swap steps left out the image build and the port check on the way back.
  - Fix: both are in the README.
  - Evidence: "Swap it in"

- Finding: the durable-runs CI job was cut at its 15-minute limit with every test passing.
  - Fix: the limit is 25 minutes.
  - Evidence: the job of 2026-12-25 22:54Z; another branch was cut the same way at 22:58Z.

## Restart required

Nothing yet. A pull on athena rebuilds the services that use the changed files, at least: gpu-pool, llm-gateway, cortex-exec, cortex-orch, harness-governor, thought, hub, durable-runs. The exact list and downtime will be stated when asking Juniper for that deploy. On hecate, the Lapilli image is built as the first part of a swap. The 27B keeps serving through the deploy.

## Risks / concerns

- Severity: medium
- Concern: the thinking and JSON changes also reach today's lanes at deploy, before any swap.
- Mitigation: after the deploy, compare failures and output tokens per route in `llm_call_usage` with the day before. The thinking default changes little: the fast lane runs llama.cpp, which had it already, and only 4 of about 13,500 fast and metacog calls in 3 days ran on another engine.
- Severity: medium
- Concern: Tinfield's real answers on Orion's steps are untested.
- Mitigation: the README lists what must be seen live before anyone accepts it. That includes an answered Orion tool call and a resumed session (Orion's review). The runner for those two is not written yet.
- Severity: low
- Concern: `llm_call_usage` does not name the engine, and for Claude Code calls its model column is the name that was asked for.
- Mitigation: a join with the `granted` row in `gpu_pool_events` names the model (Orion's idea). It named all 682 calls on the route `agent` in the last day. The query is in the Lapilli README, "After a swap". Test calls have no turn id and stay unnamed.
- Severity: medium
- Concern: only the debug lane asks for an acceptance. An approved profile started on hecate without one gets Orion's work as soon as the pool confirms it, and no acceptance is recorded.
- Mitigation: the README says never to swap without the lane. The `discovery_confirmed` row still names the model. Making the pool refuse is a separate choice for Juniper.
- Severity: low
- Concern: when the final judge can not run, its verdict is stored as `misaligned`, which reads as a judgment (Orion's third review). The new retry does not fix this: of 136 such rows in 14 days, 96 had no GPU seat and 1 was the cut answer the retry is for.
- Mitigation: not changed here. Proposed: store `uncertain`, which still sends the draft to repair. It changes how Orion's turns are judged, so it needs Juniper's yes.
- Severity: low
- Concern: the thinking switch and a picture turn were measured live on the fast lane only. Strata and the 27B gave no free seat in three tries.
- Mitigation: thinking off is new there only for the few fast and metacog calls that spill over. Measure both when the lanes are free.
- Severity: low
- Concern: that a request went out as JSON shows only in the gateway's log, which Orion can not query (issue #5589 is about storing it).
- Mitigation: whoever deploys posts the counts from that log on this pull request.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5955

🤖 Generated with [Claude Code](https://claude.com/claude-code)
