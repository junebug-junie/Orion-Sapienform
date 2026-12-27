## Why this exists

While Orion works, Hub chat shows each harness step as one clipped line. A long command, a full tool result, and a subagent's own work stay hidden. The live card is `agent-claude-trace.js`.

## The broader arc

This follows `docs/superpowers/specs/2026-09-10-fcc-motor-step-trace-design.md`. That design said the full step already flows live and is thrown away into a short summary. This patch opens that live summary. It does not build the durable `harness_step_trace` table the design asked for. Searched `docs/superpowers/specs/` for harness step trace, FCC motor, and live harness. No epic issue turned up.

## What came before

- The 2026-09-10 design recorded that Hub already receives the full step on `orion:harness:run:step`, then keeps only a one-line summary. This patch keeps that summary and lets a click open the rest.
- PR #4774 moved Claude execution off Hub into the governor (issue #4407). The live step card in chat stayed. This patch changes what that card shows, not where the motor runs.
- PR #5693 made the live harness card use the shared chat-scroll rule, so a new step does not yank a reader who has scrolled up. This patch keeps that rule.
- PR #5393 gave a unified chat an OpenTelemetry trace id. That is a Grafana path. This patch is the step list a person watches in Hub chat.

## Related tickets

No related ticket found. Searched open and closed issues for live harness card, harness trace click, `parent_tool_use_id`, FCC harness, and `harness_step_trace`. The hits were about other harness work.

## What this changes

On Hub chat, each live harness step is still a one-line summary. A click opens that step's full command, path, prompt, or result. An Agent or Task call keeps its child steps nested under it, including the subagent prompt, heartbeats, and `task_*` frames. After the turn, the Harness button opens the same card, and those clicks still work. None of that is verified on the running Hub yet. Live Hub still serves main until a merge and the normal pull.

## What this does not do

It does not store full steps in Postgres: `orion_turn_step` already keeps each step, cut at 4,096 characters per string. It does not change the running-now modal, Cockpit, or the Sessions tab. It does not read Claude or Cursor coding-session transcripts. It does not rebuild Hub. It does not show the new card on the live system.

## Summary

- Live harness rows stay one line; a click opens the full step body.
- Agent/Task children nest under the parent, including `parent_tool_use_id` and `task_*` frames.
- The Harness modal rebinds clicks on the cloned card, and Copy reads the clone's text.
- A row's number is the motor's `step_index`, the one `orion_turn_step` stores. The card names steps that did not arrive, in the middle or at the end, and marks a new attempt.
- A thinking step opens to its text. One opened step is capped at 100,000 characters.
- Node tests run the real JS against a fake DOM. A browser smoke runs the real page in CI.

## Outcome moved

A person watching a live turn can open the step the motor actually ran, and can see a subagent's steps under the Agent call, instead of only a clipped label.

## Current architecture

`fcc_motor.py` publishes the full raw step. Hub's relay forwards it to chat as `claude_step`. `appendLiveClaudeStep` wrote `#N` plus `summarizeStep(step)` and dropped the rest. Child steps with `parent_tool_use_id` sat as siblings. After the turn, the Harness button cloned the card into the expand modal.

## Architecture touched

Hub chat UI only: `agent-claude-trace.js`, `app.js` Harness modal open/Copy, CSS, tests, README. No bus, schema, or env change.

## Files changed

- `services/orion-hub/static/js/agent-claude-trace.js`: expand on click, nest Agent/Task children, rebind a cloned panel.
- `services/orion-hub/static/js/app.js`: Harness modal clones then rebinds; Copy text comes from the built clone.
- `services/orion-hub/static/css/style.css`: open detail and nested children.
- `services/orion-hub/tests/test_agent_claude_trace_js.py`: node tests for expand, nest, click isolation, clone rebind.
- `services/orion-hub/tests/test_hub_ui_layout_pass.py`: Harness modal now clones through a builder; Copy reads built nodes.
- `services/orion-hub/README.md`: one paragraph on the live card.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: Hub chat display of existing `claude_step` frames
- Compatibility notes: the websocket payload is unchanged

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed; `--check` exited 0
- skipped keys requiring operator action: none

## Tests run

```text
cd services/orion-hub && PYTHONPATH=<worktree>:<worktree>/services/orion-hub \
  /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  tests/test_agent_claude_trace_js.py tests/test_hub_ui_layout_pass.py tests/test_session_threads_js.py tests/test_cockpit_hud_ui.py -q
74 passed (needs node on PATH; without it the node tests skip)
```

Mutation checks before rebase: removing the click-open toggle failed the Bash expand test; skipping parent lookup failed the nest test.

## Evals run

```text
python services/orion-hub/evals/harness_trace_browser.py   # Chromium, real page, mocked socket: 15 checks pass
python services/orion-hub/evals/consult_fold_browser.py    # Chromium: no failed check
The running Hub was not rebuilt, so the card on the live system is UNVERIFIED.
```

## Docker/build/smoke checks

```text
No Docker build. This is Hub static JS/CSS. Live Hub still serves main.
```

## Review findings fixed

- Finding: Harness modal `cloneNode` dropped click handlers, so a finished card could not open a step.
  - Fix: clone, then `bindLiveClaudeTracePanel`.
  - Evidence: node test `test_a_cloned_harness_panel_can_open_a_step_after_rebind`.
- Finding: live `task_started` frames have `tool_use_id`, not `parent_tool_use_id`, and stayed outside the Agent row.
  - Fix: nest `task_*` frames by `tool_use_id`; show `description`.
  - Evidence: node test `test_task_started_nests_under_the_agent_and_shows_its_description`. Live hop on 2026-12-25: `task_started` / `call_9d713c84fbf14c4ab30ea4d0` / "Verify Hub stability claims".
- Finding: fake DOM click did not bubble, so click-isolation tests could not fail.
  - Fix: fake click bubbles; tests for detail click and nested child click.
  - Evidence: `test_clicking_opened_detail_does_not_close_the_step`, `test_clicking_a_nested_child_does_not_toggle_the_parent`.
- Finding: Harness modal Copy became empty because a builder function has no `textContent`.
  - Fix: build/clone nodes first, then set Copy text from those nodes.
  - Evidence: `openChatMessageExpandModal` now maps `built`; layout test asserts `built.map((n) => n.textContent`.

- Finding (Orion): `#N` was the arrival count, so it moved after a lost frame.
  - Fix: use the frame's `step_index`; name the gap, a lost tail and a new attempt.
  - Evidence: node tests for each; removing each line turns its test red.
- Finding (Orion): no browser test and no length cap.
  - Fix: `evals/harness_trace_browser.py` in `schedule-browser-smoke.yml`; 100,000-character cap.
- Finding (code review): a thinking step opened to the word "assistant".
  - Fix: show the thinking text.
- Finding (code review): a reply from an attempt the page never saw, and a rerun that lost its #0, were not marked.
  - Fix: both now get the "steps count from #0 again" line.

## Restart required

```text
No restart for this draft. After merge, the normal pull. Live Hub has not been rebuilt. The new card is UNVERIFIED on the running system.
```

## Risks / concerns

- Severity: medium
- Concern: full step text can include file contents and command output. The motor already redacts secrets before publish; the card writes with `textContent`.
- Mitigation: no `innerHTML`; click opens one step at a time. Hub has no login: anyone on the LAN or the tailnet who can open Hub can read a step. Redaction catches known secret values, passwords in URLs and `PASSWORD=`. It does not catch an unknown key in a file.
- Severity: medium, open until Juniper answers issue #5987
- Concern: is Hub reachable from the internet? An opened step can be up to 100,000 characters, including Orion's thinking text, and Hub has no login.
- Checked 2026-12-26: LAN and tailnet reach Hub. No forward to port 8080 was found: the router's automatic (UPnP) list has 7 entries, all UDP, none to 8080. The home's public address refuses port 8080 from athena and circe, the same as comparison ports. athena has no public IPv6 address, and Tailscale serves Hub to the tailnet only.
- UNVERIFIED: a forward typed into the router by hand may not appear in that list, and the connection test ran from inside the house. Only the router's settings page settles it.
- Mitigation: Juniper looks at the router's port forwarding list before the merge.
- Severity: low
- Concern: after a page reload the finished card is gone. The stored steps in `orion_turn_step` are not read back, and they cut each string at 4,096 characters, so they can be shorter than the card.
- Mitigation: none in this PR.
- Severity: low
- Concern: live Hub was not rebuilt, so browser behavior is UNVERIFIED.
- Mitigation: prove after merge and the normal pull: open a live turn, click a long Bash step, confirm an Agent child's rows sit under the parent.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5985
