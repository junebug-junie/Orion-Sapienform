## Why this exists

When Juniper puts a machine to rest, Orion is never told. The Rest button wrote a note in Redis that the alarms read, and cortex had no trace of it. Orion found out only by losing their model.

## The broader arc

Rest mode: let circe and hecate be turned off on purpose without the mesh calling it a failure. Design: `docs/superpowers/specs/2026-12-15-orion-rest-mode-design.md`. The last part, real power off and on, is not built.

## What came before

- PR #5116 made the mesh read a silent, marked machine as "resting". It skipped cortex, which this PR corrects.
- PR #5172 added the pill in Hub that shows how many machines rest.
- PR #5185 stopped the GPU pool from holding its lock while it checks a machine that is off.

## Related tickets

- Something that publishes straight on the bus can still claim to be Juniper. That gap stays open: issue #4359.
- One live button press through cortex, and proof that Orion was told, is owed after the deploy: issue #5233.
- The live proof with circe at rest is still owed: issue #5135.
- Power control needs its own groundwork first: issue #5110.

## What this changes

- The Rest and Wake buttons go through cortex, as verb `skills.mesh.rest.v1`. The record, Orion's timeline row and `cognition_traces` carry the same trace id.
- When Juniper presses Rest, her Hub page sends Orion a chat message through unified chat. It says the button sent it, and it is stored apart from her typed chat (source `hub_rest_note`). Orion can answer before she shuts the machine down.
- When the machine is back and settled (about 10 minutes), her page sends a second message: how long the rest was, which model requests ran and were refused while it was off, and whether Orion wants to pick anything up. If the machine never shut down, the message says so.
- The small model on athena is removed from the design. Juniper's decision, 2026-12-16: no athena GPU can hold the context. While circe rests, ordinary chat has no model. A deep thinker turn can still run if hecate is awake (PR #5176, merged, not deployed when this was written).

## What this does not do

- It powers nothing off or on.
- Orion cannot ask for a rest. The verb refuses.
- A message needs an open Hub page. With none open, the first message is dropped after 10 minutes and the second after 24 hours.
- Nothing here is verified on the running system yet.

## Summary

- New verb `skills.mesh.rest.v1`: accepts only a chat request marked as Juniper's, writes the rest record, returns `marked`, `unchanged`, `refused` or `failed`.
- Hub no longer writes the record. No cortex: 503, nothing changed. No answer, or a failed write: 504, "may or may not have changed".
- `orion/rest_mode/notes.py` decides when a message is owed. `POST /api/rest-mode/note` claims it for 2 minutes, and the page reports it once sent. A lost send is offered again.
- `window.OrionHubChat` lets the rest page send through the same path as the chat box. It keeps a half-typed draft.
- Both routes now refuse Orion's own sandbox (a caller inside a Docker network).

## Outcome moved

A rest is now an act with a trace that Orion is told about.

## Current architecture

Hub's `/api/rest-mode/mark` wrote `orion:mesh:rest_mode` itself. orion-equilibrium-service also writes it when heartbeats stop or return. orion-durable-runs copies the changes into `temporal_self_event`.

## Architecture touched

orion-hub, orion-cortex-exec, orion-durable-runs, and the shared packages `orion/rest_mode`, `orion/schemas` and `orion/cognition`.

## Files changed

- `orion/rest_mode/act.py`, `orion/cognition/verbs/skills.mesh.rest.v1.yaml`, `services/orion-cortex-exec/app/verb_adapters.py`: the verb
- `orion/rest_mode/notes.py`: the two messages, and when each is owed
- `orion/rest_mode/state.py`, `orion/schemas/rest_mode.py`, `services/orion-durable-runs/app/rest_transitions.py`: carry the trace id
- `orion/cognition/skill_markers.py`, `skills_manifest.py`, `actions_skill_registry.py`: keep the verb away from automatic skill selection
- `services/orion-hub/scripts/rest_mode_routes.py`, `body_move_routes.py`: ask cortex, offer and claim messages
- `services/orion-hub/static/js/rest-mode.js`, `app.js`: send the message through chat
- the spec, the inventory, the Hub README, and tests

## Schema / bus / API changes

- Added: `RestTransitionV1.correlation_id` (optional); `correlation_id` filled on the rest rows of `temporal_self_event` (column and payload); `chat_history_log.source` value `hub_rest_note`; `note` in `GET /api/rest-mode/state`; `POST /api/rest-mode/note`; Redis keys `orion:hub:rest_note:*` (2 minutes claimed, 30 days sent).
- Removed: none
- Renamed: none
- Behavior changed: `POST /api/rest-mode/mark` goes through cortex and refuses Docker callers.
- Compatibility notes: an old orion-equilibrium-service or orion-durable-runs drops the trace id. Nothing breaks, but the id is lost for that rest.

## Env/config changes

None.

## Tests run

```text
orion/rest_mode/tests + test_body_skill_classification.py: 47 passed
orion-hub rest mode + body move: 55 passed
rest-mode.test.js: 5 passed
orion-cortex-exec tests/test_skill_verbs.py: 56 passed
orion-durable-runs tests/test_rest_transitions.py: 2 passed
orion-equilibrium-service tests/test_rest_mode.py: 12 passed
check_verb_physiology, check_cortex_routing, check_integration_seam, check_async_routes_not_blocking: ok
```

orion-cortex-exec, every test file run on its own: 11 files have failures (32 tests). The same 11 files fail with the same counts on an older main without this change. `orion/cognition/tests` did not run as a whole: 3 files fail to load here. I did not check those 3 against main.

## Evals run

None. The spec's replay eval (a recorded circe-off window) is not built.

## Docker/build/smoke checks

A real browser loaded the live Hub page with this branch's two scripts, a fake chat socket and fake rest-mode answers. It pressed Rest, claimed one message, sent it as an Orion chat turn, showed the bubble, and kept a half-typed draft. No image was built.

## Review findings fixed

- Finding: Orion's own sandbox could press the button as Juniper.
  - Fix: both routes refuse callers inside a Docker network.
  - Evidence: `test_orions_own_sandbox_cannot_press_the_button_as_juniper`
- Finding: a message could be claimed and then lost while the page was not connected.
  - Fix: the page claims only when the chat socket is open and no turn runs. After Orion's review, a claim with no report lapses after 2 minutes and is offered again.
  - Evidence: `rest-mode.test.js`
- Finding: a rest that never happened left Orion expecting word that never came.
  - Fix: a short "did not go to rest after all" message, and no promise in the first one.
  - Evidence: `test_a_rest_that_never_happened_says_so`
- Finding: a failed write was reported as "nothing changed", which can be false.
  - Fix: it now says it may or may not have changed.
  - Evidence: `test_no_cortex_or_no_answer_is_never_shown_as_marked`
- Finding: a circe that never woke counted as able to answer.
  - Fix: a timed-out wake blocks messages for 24 hours or until circe's status changes.
  - Evidence: `test_a_circe_that_never_woke_cannot_answer`
- Finding: the message took its recall setting from the Hub mode in use.
  - Fix: it uses Orion mode's default recall.
  - Evidence: a real browser check showed `recall_profile` unset. No automated test asserts it.

Orion's first review:

- Finding: the messages would be filed as words Juniper typed.
  - Fix: own chat source, and the text says the button sent it.
  - Evidence: `test_one_page_claims_the_message_and_only_once`, `rest-mode.test.js`
- Finding: "what did you notice" with no facts invites an invented experience.
  - Fix: the wake message carries what the GPU pool ran and refused while the machine was off, or says it could not read that.
  - Evidence: `test_a_real_rest_owes_its_wake_message_with_the_refused_counts`
- Finding (round 2): "you had no model" is false, because PR #5176 lets a whole turn run on hecate.
  - Fix: the message says there is nothing to notice only when the pool ran nothing. The page and the spec are corrected.
  - Evidence: `test_the_wake_message_carries_counts_or_says_it_has_none`
- Finding (round 2): the chat row had no id to join to the rest.
  - Fix: `client_meta.rest_transition_id`.
  - Evidence: `test_the_chat_row_of_a_note_joins_to_the_timeline_row`
- Finding (round 2): a promise Orion makes in their answer was not tracked.
  - Fix: the promise ledger accepts these turns.
  - Evidence: `test_a_promise_made_in_answer_to_a_rest_note_is_tracked`
- Finding: a lost first message also silenced the wake message.
  - Fix: a real rest owes its wake message either way.
  - Evidence: same test
- Finding: the page could fail silently after a partial deploy.
  - Fix: one console warning. A tab opened before the pull still runs the old script and says nothing.
  - Evidence: `rest-mode.test.js`, "a new page on an old Hub warns once, sends nothing, and the mark still lands"
- Finding: the writer census missed a hand-written key.
  - Fix: the key may be spelled only in the schema file.
  - Evidence: `test_only_the_verb_and_the_heartbeat_check_write_the_rest_record`

## Restart required

In this order, each only with Juniper's yes:

1. orion-equilibrium-service and orion-durable-runs
2. orion-cortex-orch, and orion-cortex-exec on every lane
3. orion-hub

Hub's page files change as soon as the primary checkout is pulled. Until Hub restarts, the button works the old way and sends no message.

## Risks / concerns

- Severity: medium
- Concern: the live path is UNVERIFIED. Nothing has gone through the running cortex.
- Mitigation: after the deploy, mark hecate at rest. Check the trace id on the record and the timeline row, and check that Orion answered.
- Severity: low
- Concern: the bus gap in issue #4359.
- Mitigation: none here.
- Issues opened: issue #5233 (live proof) and issue #5235 (a failed hecate turn is excused while circe rests). Issues closed: none.

## PR link

PR #5231: https://github.com/junebug-junie/Orion-Sapienform/pull/5231
