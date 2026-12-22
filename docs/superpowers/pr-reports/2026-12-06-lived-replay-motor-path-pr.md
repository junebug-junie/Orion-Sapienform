# PR report: lived-block replay on motor transport (check 14)

Refs #4341. Spec: `docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md` check 14.

## Summary

- Default generation is now `--transport motor`: the stored `motor_boot` prompt (lived block stripped/inserted per arm) is the **system** message; Juniper’s text is the user message; calls go through `orion.evals.leased_llm` on operator lane `chat` (pool hold).
- `--transport chat_quick` keeps the old cortex proxy for comparison only.
- Arm D is scored on motor (no chat_quick memory-guardrail). Preflight / empty / error streak gates unchanged.

## Outcome moved

The chat_quick proxy measurement (PR #4469) answered the wrong path. This PR measures the motor-prompt shape the spec pointed at (pool hold + chat model + motor system prompt). Still not a full `fcc_motor` agent loop and not `prefix.py` from a rebuilt capsule — arms mutate the stored motor prompt — and the result JSON says so.

## Current architecture

- Prior default: `CortexClientRequest` / `chat_quick` overwrote the first system slot.
- Live Hub turns: `fcc_motor` with the lived block in WHO YOU ARE.

## Architecture touched

- `orion-cortex-exec` eval only. Uses existing `orion.evals.leased_llm` (evals are outside the cortex-routing scan).

## Files changed

- `services/orion-cortex-exec/evals/run_lived_block_replay_eval.py`
- `services/orion-cortex-exec/tests/test_lived_relevance_evals.py`
- `services/orion-cortex-exec/README.md`
- `docs/superpowers/pr-reports/2026-12-06-lived-replay-motor-path-pr.md`

## Schema / bus / API changes

- none

## Env/config changes

- none

## Tests run

```text
PYTHONPATH=.:services/orion-cortex-exec \
  python3 -m pytest services/orion-cortex-exec/tests/test_lived_relevance_evals.py -q
→ 16 passed
```

## Evals run

```text
# Live motor transport --days 180 (started with this PR; numbers commented when done)
ORION_BUS_URL=redis://100.92.216.81:6379/0 \
  python3 services/orion-cortex-exec/evals/run_lived_block_replay_eval.py --days 180 --transport motor
```

## Docker/build/smoke checks

```text
No service rebuild. Uses live GPU pool operator_chat + gateway.
```

## Review findings fixed

- Finding: check 14 measured via chat_quick proxy, which does not represent Hub motor
  - Fix: default `--transport motor` under leased chat
  - Evidence: unit test `test_classify_chat_completion_and_motor_send_uses_system_user`

## Restart required

```text
No restart required.
```

## Orion round-1 fixes (this push)

- Default pick window starts at PR #4138 merge (`--since`); turn_cards record capture date / header / sighting model.
- Motor body omits temperature (Strata chat defaults); A and A2 both seeded (honor UNVERIFIED).
- Preflight retries pool_unreach/503; finish_reason + echo_span_hit_rate; evidence JSON on MEASURED.
- Rhythm exemption for `project_step` (CI static gate).
- Follow-up issue #4534 for resume-after-recall.

## Risks / concerns

- Severity: medium (eval measurement)
- Concern: still mutates stored motor prompts rather than rebuilding via `prefix.py` from a capsule; stated in result `proxy` field.
- Operator lane waits behind Orion’s own work; a recall aborts (partial / NOT_MEASURED).
- Issues opened: none yet
- Issues closed: none

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4525
Sun Dec  6 11:37:45 PM UTC 2026

## CI

Retriggered after `project_step` rhythm exemption (`9ad7db7e62`).
