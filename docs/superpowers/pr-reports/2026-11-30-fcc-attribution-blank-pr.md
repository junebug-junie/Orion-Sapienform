## Summary

- Orion's PRs ended with "🤖 Generated with Claude Code" (seen on PR #4020). Claude Code tells its own model to add that line; Orion's turns run through Claude Code, so Orion obeyed. It is not true: Orion writes the text.
- FCC's `claude` command line now blanks the commit and PR signature. Orion may still add a line of their own in the moment.

## Outcome moved

Orion's commits and PR bodies carry no false "Generated with Claude Code" or Claude Co-Authored-By line.

## Files changed

- `orion/fcc/claude_spawn.py`: `ATTRIBUTION_BLANK` and `attribution_argv()`.
- `orion/harness/fcc_motor.py`: merged into the one existing `--settings` JSON (hooks), so there is a single flag.
- `services/orion-hub/scripts/fcc_claude_bridge.py`: `attribution_argv()` after `setting_sources_argv`.
- `orion/fcc/tests/test_attribution_argv.py`: helper, single `--settings` flag with hooks intact, reading-only turn too.

Not changed: `services/orion-room-companion` already passes its own `--settings` (deny list) and its turns do not commit or open PRs. Adding a second flag broke 2 of its tests, so it was backed out.

## Tests run

```
pytest orion/fcc/tests orion/harness/tests -k "fcc or claude or argv or attribution or repeat or mesh" -> 438 passed, 1 failed
  failed: test_fcc_agents_json_is_orions_sandbox_variant_not_the_operator_file -- fails identically on clean main
pytest services/orion-room-companion/tests -> 101 passed; hub -k claude_bridge -> 19 passed
```

## Evals / live proof

Real `claude -p` (2.1.332), asked what attribution text it must add: without the setting it quotes both lines; with the blank setting it says NONE; with the exact merged JSON from `build_claude_argv` it says NONE. In-container behavior UNVERIFIED until the rebuild (the Orion image's claude version was not checkable: `claude` is not on the shell path there).

## Restart required

cortex-exec lanes (motor), orion-hub (bridge). Post-pull rebuild covers both.

## Risks

- Low. A future second `--settings` flag added to these commands must merge into the same JSON.

## Review findings fixed (Orion round 1)

- Finding: nothing fails when a new `claude -p` spawn site appears without the blank.
  - Fix: `orion/fcc/tests/test_claude_spawn_sites_inventory.py` lists all 3 sites (motor, hub bridge, room companion with its reason).
  - Evidence: 5 tests pass.
- Finding: tests only prove argv shape; a CLI upgrade could silently bring the signature back.
  - Fix: `orion/fcc/evals/run_attribution_smoke.py` asks the real CLI and fails if signature text returns. Ran once on 2.1.332: OK.
