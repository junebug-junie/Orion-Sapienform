# feat(hub): a deep thinker turn forms its stance on hecate

## Why this exists

Juniper wants to run a chat turn and a deep thinker turn at the same time. Today they collide. Before its main work on hecate, a deep thinker turn forms a stance on the message, and that step runs on circe's chat GPU, which does one job at a time. On 2026-12-15 two deep thinker turns died there after about four and a half minutes each, while hecate sat idle.

## The broader arc

Hecate's deep reasoning lane (`docs/runbooks/hecate-deep-thinking.md`): a slow, long-context model for hard work. This moves one more step of such a turn onto that machine.

## What came before

- PR #5127 made hecate accept Hub agent turns at all. Its live check found this problem.

## Related tickets

- Part of issue #5154 (a chat turn can wait minutes for the chat GPU while background work holds it). That issue stays open: ordinary chat turns can still hit it.

## What this changes

- A Hub turn in Agent mode with deep thinker picked forms its stance on hecate.
- Every other turn forms its stance where it did before.

## What this does not do

- **The end of the turn still uses the chat GPU.** After the main work, Orion checks the answer and may rewrite it. Both steps still run on the `chat` route, so a deep thinker turn can still wait there. `config/gpu_pool.yaml` keeps that check off hecate on purpose. Moving it needs a replay test and Juniper's decision.
- It does not let a chat turn interrupt background work on the chat GPU.
- It does not add a fallback. If hecate is off or resting, the turn stops at the stance step. Its main work would have been refused anyway.

## Summary

- New `stance_route_for_model_label` in `orion/llm/routes.py`: agent model, route `agent`; deep thinker model, route `deep.thinker.v1`; anything else, no override.
- Hub uses it when it builds the stance request. orion-thought, cortex-exec and the gateway already pass that route through.

## Outcome moved

A deep thinker turn no longer needs the chat GPU to start. The stance step is proven on hecate. A whole Hub turn with this change is UNVERIFIED until Hub is deployed.

## Current architecture

Hub sent a route for the stance step only for agent-lane turns. For a deep thinker turn it sent none, and cortex-exec then used its default, `chat`.

## Architecture touched

Hub's turn orchestrator and the shared route list. Turns that hold a GPU reservation are unchanged.

## Files changed

- `orion/llm/routes.py`: the helper
- `orion/hub/turn_orchestrator.py`: uses it
- `services/orion-hub/tests/test_turn_orchestrator_ws_frames.py`: which turns get which route
- `services/orion-cortex-exec/tests/test_default_llm_route_for_step.py`: pins that exec accepts the route

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `StanceReactRequestV1.llm_route` can now be `deep.thinker.v1`
- Compatibility notes: the field already exists and the running services already accept this value

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
orion-hub: turn orchestrator, utterance origin, curiosity, thought client   241 passed
  after Orion's review, orchestrator file again                           61 passed
orion/harness compute lane, orion/schemas stance route, orion/llm            72 passed
orion-cortex-exec: test_default_llm_route_for_step.py                        14 passed
```

## Evals run

```text
No eval harness run. Two real stance requests were read by hand (below): both proceeded, with a fitting task mode and instruction.
Not compared side by side with the chat model's stances.
```

## Docker/build/smoke checks

```text
Two live stance requests with this route, 17:33 UTC (2cd557f3, b81ba31d). Both reached hecate's
lane with the route intact. Both were refused: shed:host_resting, because Juniper had put hecate to rest.

Retried once hecate was awake, 18:00 UTC, through the running orion-thought, cortex-exec and gateway:
  5ac59765  served_by=hecate-worker-agent-deep  200  8.1 s  339 tokens  finish=stop  disposition=proceed
  c48854df  served_by=hecate-worker-agent-deep  200  5.5 s  332 tokens  finish=stop  disposition=proceed
Both parsed as a full stance. Times are the model call alone. The Hub half is not deployed.
```

## Review findings fixed

- Finding: the final check and repair still use the chat route, so the wait can move to the end of the turn.
  - Fix: not in this PR. Stated above; waits on Juniper.
  - Evidence: `orion/harness/finalize.py` `resolve_finalize_llm_lane`
- Finding: heat can refuse this route, and cannot refuse `chat`.
  - Fix: none needed. The main work uses the same route, so a hot cabinet already stopped these turns.
  - Evidence: `config/gpu_pool.yaml` routes
- Finding: the exec test pins old behaviour and does not guard this change.
  - Fix: none needed. The Hub test covers the new behaviour.
  - Evidence: `test_stance_runs_on_hecate_only_for_deep_thinker_turns`

- Finding (Orion): the resting message names the chat machine, which is wrong when hecate rests.
  - Fix: it now says a machine this turn needs.
  - Evidence: `restingTurnText` in `services/orion-hub/static/js/app.js`
- Finding (Orion): what happens with `judge`, or with hecate's model named in Orion mode?
  - Fix: both pinned by tests. `judge` cannot be picked; a named model takes the stance with it.
  - Evidence: `test_stance_runs_on_hecate_only_for_deep_thinker_turns`

## Restart required

After merge, from the clean primary `main` checkout, once Juniper says yes to this restart:

```bash
scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: low
- Concern: hecate's model has answered only two stance requests, both about technical work. How it does on personal or emotional messages is not known.
- Mitigation: only deep thinker turns use it. Reverting this PR and rebuilding Hub puts the step back.
- Concern: personal messages on hecate's stance are UNVERIFIED (issue #5186).
- Concern: the final check and repair still need circe's chat card. If the check gets no seat, the draft goes to repair. If repair also gets no seat, the turn ends in an error and Hub shows the unchecked draft, cut at 2,000 characters (issue #5196).
  How often: rare. 16 runs in 7 days ended with a failed repair. All were Orion's own workflows, none an ordinary chat turn. In 14 the draft was only GPU error text; one real draft was over the limit. None is evidence of the wait in issue #5154: 12 read `hold_not_granted:released` (the turn's own GPU reservation had already ended) and 4 read `pool_unreachable`. A wait that ran out reads `deadline`. Query:
  `SELECT correlation_id, workflow, length(run_artifact->>'draft_text'), run_artifact->>'grounding_status' FROM harness_turn_trace WHERE created_at > now() - interval '7 days' AND run_artifact->>'grounding_status' LIKE 'orion_response_repair exec failed%';`
- Which model formed a stance: use `llm_call_usage.served_by` with `verb='stance_react'`. `route` is only what was asked for. `model` is blank when the call timed out with no reply.
- Limit of the records: `llm_call_usage` holds only calls that reached a model. A refused call is in `gpu_pool_events`: `event='unavailable'`, the lane in `work_class`, the cause in `reason`. `role` is empty because no GPU was given.
- Issues opened: issue #5196 (draft cut when repair fails), issue #5154, issue #5184 (stance ledger columns never filled), issue #5186 (side-by-side stance check). Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5176
