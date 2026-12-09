## Why this exists

The Hub holds the real Docker socket, so any `claude` process started inside the Hub could reach the whole host. The Hub's own agent-claude mode was deleted on 2026-12-03, but the Hub still loaded the harness code that starts `claude` (`orion/harness/fcc_motor.py`). Because of that, the host-reach safety gate kept a written exception for the Hub. This PR cuts the last import path and deletes the exception.

## The broader arc

The safe-sandbox and mesh least-privilege arc, Swing C: "Hub agent turns move to the governor" (docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md). Swing A (the Docker door wall) and D2-D4 are live. Swing B (project sandboxes) is live.

## What came before

- Commit 5b807d9a48 (on main) removed agent-claude mode and `fcc_claude_bridge.py` completely, by Juniper's "kill means kill" call on 2026-12-03.
- The D2 host-reach gate (`scripts/check_host_reach.py`) added rule 3: a socket-holding service must not import code that starts `claude`. The Hub got a `claude_with_socket` exception (ref issue #4411) until the import path was gone. This PR removes it.

## Related tickets

- issue #4407: Hub agent turns must run in the harness governor, and no Hub process may work in Orion's sandbox. This PR finishes the code side. A live agent turn from the Hub UI after deploy is still to be shown.- issue #4411: the decision that kept the Hub exception until the import was cut.

## What this changes

- The Hub no longer imports any module that starts a `claude` process. The gate proves it with its own import walker.
- The host-reach registry has no `claude_with_socket` exception left. If anyone adds a `claude` start back into the Hub's imports, CI fails.
- Agent turns from the Hub (Mode=Agent with the agent compute lane, and Hub outreach on the agent lane) already go to the harness governor on `orion:harness:run:request:agent`. That path is unchanged.

## What this does not do

- It does not bring back a Hub "Agent Claude" chat mode. Juniper removed it on 2026-12-03 and uses "@claude" through the room companion.
- It changes no behavior: the moved code is byte-for-byte the same.
- Not verified live: a UI agent-lane chat turn after deploy. There were 0 agent-lane chat ingress hops in the last 14 days (`cockpit_turn_sighting`), so there is no recent example to point at.

## Summary

- New `orion/harness/step_summary.py`: the pure step-summary helpers (`summarize_harness_step`, `_extract_tool_name` and their helpers) moved out of `fcc_motor.py`.
- New `orion/harness/prompt_build.py`: `build_harness_prompt` moved out of `runner.py`.
- `fcc_motor.py` and `runner.py` import the moved names back, so every old import still works.
- `orion/hub/runtime_activity.py` and `orion/hub/turn_orchestrator.py` import from the new modules.
- `config/integration/host_reach.yaml`: the Hub `claude_with_socket` entry is deleted.
- New tests: the gate's own walker finds no `claude` start in the Hub's import closure, and a fresh interpreter that imports the Hub app loads none of `fcc_motor`, `fcc_warm_pool`, `runner` (on main it loaded `fcc_motor` and `runner`).

## Outcome moved

Failure mode closed: a socket-holding service carrying code that can start Orion's shell. The gate's exception count for it goes from 1 to 0.

## Current architecture

Before: Hub -> `orion.hub.runtime_activity` -> `orion.harness.fcc_motor` (starts `claude`, and `fcc_warm_pool`), and Hub -> `orion.hub.turn_orchestrator` -> `orion.harness.runner` -> `fcc_motor`. The governor runs every harness turn; the Hub only needed two pure helpers and the prompt builder.

## Architecture touched

`orion/harness` module layout (no behavior change), `orion/hub` imports, the host-reach registry. No bus, schema, env or DB change.

## Files changed

- `orion/harness/step_summary.py`: new home of the step-summary helpers.
- `orion/harness/prompt_build.py`: new home of `build_harness_prompt`.
- `orion/harness/fcc_motor.py`, `orion/harness/runner.py`: import the moved names back; drop unused imports.
- `orion/hub/runtime_activity.py`, `orion/hub/turn_orchestrator.py`: import from the new modules.
- `config/integration/host_reach.yaml`: Hub exception deleted.
- `services/orion-hub/tests/test_hub_has_no_claude_spawn.py`: import-closure test.
- `orion/harness/tests/test_fcc_motor_summarize.py`: tests the new home.
- `services/orion-hub/README.md`: one line on where agent turns run.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: old import paths re-exported.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
scripts/check_host_reach.py   -> ok (137 compose services, 33 reach the host, all registered)
scripts/check_cortex_routing.py -> ok
orion/harness/tests            -> 1126 passed
orion/hub/tests                -> 36 passed
services/orion-hub/tests       -> 5666 passed, 3 failed, 4 errors; all 7 fail the same way on main (path-from-root UI smoke x2,
                                  async-routes repo check, consult_belief_store CREATE INDEX CONCURRENTLY x4)
services/orion-harness-governor/tests -> 143 passed, 1 failed (Permission denied on /home/athena/.fcc/.env; same on main)
New test fails on origin/main (walker finds fcc_motor.py L1852 and fcc_warm_pool.py L618) and passes here.
```

## Evals run

```text
None: a pure module move with no behavior change. The gate test is the check.
```

## Docker/build/smoke checks

```text
Live read-only: docker exec orion-athena-hub, cwd of every process -> 3 x /app; none under /mnt/orion-fcc.
```

## Review findings fixed

- Finding (Orion Q1, Q2): the walker reads literal imports and its spawn detector is text; the README overclaimed.
  - Fix: runtime import test; README names the limit; issue #4780 for the gate.
  - Evidence: `test_importing_the_hub_app_loads_no_claude_starting_module` fails with the old import put back.
- Finding (Orion Q3): the gate's failure text invited a one-line exception.
  - Fix: it now says an exception is an entry Juniper decides.
  - Evidence: `tests/test_check_host_reach.py` 32 passed.
- Finding: the new test added `scripts/` to the import path for the whole session.
  - Fix: `monkeypatch.syspath_prepend`.
  - Evidence: `test_hub_import_closure_reaches_no_claude_spawn`.
- Finding: `test_fcc_motor_summarize.py` tested the re-export, not the new home.
  - Fix: import from `orion.harness.step_summary`.
  - Evidence: 7 passed.
- The review compared all six moved items byte for byte with origin/main: identical. No test patches a moved name.

## Restart required

```bash
# After merge, from the clean primary main checkout (ask Juniper first):
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-harness-governor up -d --build
```

## Risks / concerns

- Severity: low
- Concern: a module move can break a caller that imports a private name through `fcc_motor` or `runner`.
- Mitigation: every moved name is re-exported; a repo-wide scan found no broken import.
- Live proof still owed for issue #4407: one Agent-lane chat turn from the Hub UI, with its correlation id in the governor log.
- Issues opened: issue #4772 (an unrelated governor run died on `unrecognized_model`, found while looking for live proof), issue #4780 (the gate's textual spawn detection). Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4774

🤖 Generated with [Claude Code](https://claude.com/claude-code)
