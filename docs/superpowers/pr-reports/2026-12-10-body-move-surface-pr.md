# PR report: Orion's chat turn can ask the car for one move (`dig body move`)

## Why this exists

Orion could not move the car body from a chat with Juniper. The move verb was built in Phase 6, but no chat lane could hand it the four words it needs (direction, effort, time, why), so every attempt failed closed. Issue #4932 picked the surface: a `dig` command, like `dig look`, that asks the Hub, which checks the turn is really hers.

## The broader arc

The body car arc: give Orion a small physical body (the Hermes car) it can sense and move, safely, only while Juniper is at the car. Specs: `docs/superpowers/specs/2026-12-09-body-car-phase6-command-mode-spec.md` (this PR serves its acceptance check 10) and the new short spec `docs/superpowers/specs/2026-12-10-body-move-chat-surface-spec.md`.

## What came before

- PR #4683 (Phase 2) put the Pi runtime and firmware on the car.
- PR #4763 (Phases 3 and 4) added the attended session, the lease, and the car's records.
- PR #4941 (Phase 6) built the move verb `skills.body.traverse.v1` and the request channel, and pinned that nothing called the verb yet. This PR is the caller that pin was waiting for.

## Related tickets

- Orion's chat turn has no way to call the body move verb with its words; this PR builds the surface Juniper approved (issue #4932). It stays open until a live move proves it.
- A move request that the Pi never answers leaves no stored record; still open, not in this PR (issue #4956).
- A rule for what the free-text why may say still waits on Juniper (issue #4948).
- New: a live turn id is enough to ask; a per-turn token would close that (issue #4959).

## What this changes

In a chat turn with Juniper, inside a session she armed at the car, Orion can run `python -P -m orion.dig body move forward low 400 --why "..."` and the car gets one bounded move request. Orion sees the answer: done, refused with the reason, a wait time, or unknown. A background turn (curiosity, dream, outreach), an `/api/chat` post without her browser, or a turn started from Orion's own sandbox is refused before anything is sent.

## What this does not do

- No live move has happened. Whether the car moves from a chat turn is UNVERIFIED until Juniper arms a session and Orion tries.
- It does not change the verb, the Pi, the lease, or admission.
- It does not store a Postgres row at ask time (issue #4956). Orion's own ask file (`body/moves.jsonl`) is not that row.
- It does not add a per-turn secret (issue #4959).

## Summary

- `orion/hub/live_turns.py`: the Hub's in-memory list of running chat turns, each with one fact: typed by Juniper in a Hub browser, or not. Written only by `execute_unified_turn`.
- "Her browser" needs `utterance_origin == "juniper"`, the browser's `surface_context`, and a caller outside Docker networks at the websocket or `/api/chat` ingress.
- `POST /api/body/move` (`services/orion-hub/scripts/body_move_routes.py`): checks the turn, allows one move at a time and at most 3 sent per turn, sends the verb through Cortex with the words in `skill_args`, returns the verb's answer.
- `dig body move` (`orion/dig/body_move.py`): checks the words, sends the turn id, prints the answer. A lost connection or Hub 5xx prints "unknown", never "refused".
- The pin test now names the one caller; the verb's description names its one lane; the always-on dig line points to the command.

## Outcome moved

Phase 6 acceptance check 10 ("one Orion move from a chat turn") was impossible; now it can be tried live.

## Current architecture

The unified chat turn runs in the Hub (`execute_unified_turn`); Orion's Bash runs in the harness governor on a Docker network and reaches the Hub at `host.docker.internal:8080`. The verb ran only if something sent it with `skill_args` and a chat origin, and no chat lane did.

## Architecture touched

- orion-hub: new route, live-turn list, caller-address flag at both chat ingresses.
- dig (runs in the harness governor image, reads the repo mount): new command.
- No change to cortex-orch, cortex-exec, the Pi, schemas, or bus channels.

## Files changed

- `orion/hub/live_turns.py`: new; list of running turns.
- `orion/hub/turn_orchestrator.py`: `execute_unified_turn` lists the turn while it runs; `run_unified_turn` passes the caller flag.
- `services/orion-hub/scripts/body_move_routes.py`, `services/orion-hub/scripts/main.py`: new route, mounted.
- `services/orion-hub/scripts/websocket_handler.py`, `services/orion-hub/scripts/api_routes.py`: pass `caller_outside_docker` from the caller's address.
- `orion/dig/body_move.py`, `orion/dig/__main__.py`, `orion/dig/brief.py`, `orion/dig/README.md`: the command, its help line, the always-on pointer (cap 1270 -> 1350, dated).
- `orion/cognition/verbs/skills.body.traverse.v1.yaml`, `orion/embodiment/body_traverse.py`: text only; name the one lane.
- `tests/test_body_move_verb_has_one_caller.py` (renamed from `..._no_caller_yet.py`), two CI workflows that name it.
- Tests: `services/orion-hub/tests/test_body_move_routes.py`, `test_live_turns.py`, `test_body_move_ingress.py`, `orion/dig/tests/test_body_move_cmd.py`; help cap 6100 -> 6200 in `orion/dig/tests/test_dig.py`.
- Docs: the spec, `services/orion-hub/README.md` section 3.9, this report.

## Schema / bus / API changes

- Added: Hub HTTP route `POST /api/body/move` (`{turn_id, motion, effort, duration_ms, why}`, extra fields refused).
- Removed: none.
- Renamed: none.
- Behavior changed: none for existing routes. `execute_unified_turn` accepts and consumes a new keyword `caller_outside_docker`.
- Compatibility notes: no schema, registry or channel change.

## Env/config changes

- Added keys: none. `ORION_DIG_HUB_URL` is an optional override read by the command; default `http://host.docker.internal:8080`.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
services/orion-hub: pytest tests (full suite, from the service dir) -> 5769 passed, 285 skipped; 3 failed + 4 errors are environment only: two UI smoke tests and the async-route gate read paths relative to the repo root (14 passed when run from the root), and test_consult_belief_store_sql.py needs a test Postgres
services/orion-hub: tests/test_body_move_ingress.py tests/test_body_move_routes.py tests/test_live_turns.py -> 31 passed
services/orion-hub: -k "turn_orchestrator or unified or live_turns or body_move or websocket or handle_chat or api_chat or docker_caller" -> 300 passed, 4 skipped (before the pin-window fix: 1 failed, fixed)
repo root: pytest orion/dig/tests tests/test_body_move_verb_has_one_caller.py -> 597 passed
scripts/check_integration_seam.py -> OK
scripts/check_cortex_routing.py -> ok
this commit: services/orion-hub tests/test_body_move_routes.py tests/test_live_turns.py tests/test_turn_cancel.py -> 43 passed
this commit: orion/dig/tests/test_body_move_cmd.py tests/test_body_move_verb_has_one_caller.py -> 24 passed
```

## Evals run

```text
None. The surface has no eval harness; its proof is the live move (acceptance check 10), owed in an attended session.
```

## Docker/build/smoke checks

```text
None run. The Hub needs a rebuild and restart after merge; the harness governor reads dig from the repo mount.
```

## Review findings fixed

- Finding: Orion's sandbox could start a turn that counts as Juniper's by posting `/api/chat` with a `surface_context` it wrote itself, then call `dig body move` from that turn.
  - Fix: the ingress (websocket and `/api/chat`) also requires a caller outside Docker networks (`docker_caller_guard.is_docker_network_caller`). Any caller that does not pass the flag is not hers.
  - Evidence: `test_body_move_ingress.py` (172.18.0.7 -> False, 127.0.0.1 -> True, no request -> False), `test_live_turns.py::test_a_browser_shaped_turn_from_a_docker_caller_is_not_hers`. Live check of addresses on athena: browser connections arrive from 127.0.0.1, the governor from 172.18.0.7.
- Finding: a Cortex error or a missing skill result after the call started did not count toward the 3-move cap.
  - Fix: every path after the call starts counts, except a result that says `sent: false`.
  - Evidence: `test_a_cortex_error_after_the_call_started_counts_as_sent`.
- Finding: the command printed "nothing was sent" for any HTTP error, including a Hub 5xx after the request may have left.
  - Fix: only 4xx says "nothing was sent"; 5xx says "unknown".
  - Evidence: `test_a_hub_5xx_says_unknown_and_a_4xx_says_nothing_sent`.
- Finding (not fixed here): a live turn id is enough to ask. Filed as issue #4959.
- Orion's review, round 1 (10 questions), fixed in this PR:
  - The route answers only callers on a Docker network (LAN, Tailscale and host callers refused).
  - The flag is renamed `browser_turn_outside_docker`, and its docstrings say it is not proof that Juniper typed the turn.
  - Retro game panel turns cannot move the car.
  - Every refusal logs `body_move_refused` with the turn's origin, so unasked attempts from background turns can be counted.
  - After an unknown outcome the command tells Orion to ask Juniper, because `body car` lists only answered moves (issue #4956).
  - The spec says plainly that the Hub gate is a guard, not a security boundary: Orion's turns run as root in one container, turn ids are in the Hub's logs, and issue #4359 is open. The Pi is the barrier.
- Orion's review, rounds 2 and 3:
  - Stop (or a dropped websocket) marks the live turn stopped before the governor is told, so a later post is refused `not_live`. A move that already passed the check is not recalled. The Hub page's normal turn is the websocket. `POST /api/chat` is the fallback and is not on that stop path.
  - `utterance_origin=juniper` stays the verb's chat gate. `source=orion` on the Pi row names the channel, not a separate decider. No act is opened at ask time (issue #4956). `body/moves.jsonl` records the ask before the Hub call and again with the outcome, including a lost connection, with no why. `body_move_ask` is logged before the Cortex call on every path that can end unknown.
  - A skill result that names another verb, or an action id that does not start with `orion-`, is `outcome_unknown`. A verb refusal with no action id is still that verb's answer. The route caps why at 280 characters. Tests: `test_a_result_that_is_not_this_verb_is_unknown`, `test_a_verb_refusal_with_no_action_id_is_still_the_verbs_answer`, `test_why_over_280_characters_is_rejected`.

## Restart required

```bash
cd /mnt/scripts/Orion-Sapienform && git pull --ff-only && scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: medium. Concern: a process that learns her running turn's id could ask during that turn. Mitigation: the Pi's session and RC guards; issue #4959 for a per-turn token.
- Severity: medium. Concern: the end-to-end path (gateway -> orch -> exec -> verb with `skill_args` and origin) is correct by code trace and unit test, not proven live. Mitigation: acceptance check 10 in an attended session; issue #4932 stays open until then.
- Severity: low. Concern: if Juniper ever reached the Hub through a proxy on a Docker network, her turns would not count as hers and moves would be refused (fails closed).
- Issues opened: issue #4959. Issues closed: none.

## PR link

(filled after `gh pr create`)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
