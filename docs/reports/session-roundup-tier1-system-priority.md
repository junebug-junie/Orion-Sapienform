## Summary

- Orion's PR-review round-up (`durable.session_roundup`) moves from Tier 2 to Tier 1.
- Hub now asks the GPU pool for `system` priority instead of `background` when it submits the round-up run.
- Two tests updated to match.

## Outcome moved

PR reviews wait too long for Orion. Run `session-roundup-20261130T0100` was submitted 01:04:17 and sat in the GPU queue (position 4) until 01:27:26, 23 minutes before Orion started. The 00:30 round took 27 minutes the same way. Each question round costs 30-45 minutes and a PR can have 3.

## Current architecture

- Round-up is a durable run (`session_roundup.orion_turn`) asking for `llm.route.agent`.
- `config/physiology/families.yaml`: `durable.session_roundup` was Tier 2, "discretionary, hourly" (2026-11-15 design default, "Juniper may change it in PR review").
- Hub submitted it with `priority="background"` (`session_roundup_loop.py`).
- The GPU pool queue orders by priority, then age (`orion/gpu_pool/scheduler.py` rule 6). Tier is not an input. Background holds with no market bid keep arrival order.

## Architecture touched

- `config/physiology/families.yaml`: tier 2 -> 1. Tier governs the body-economy market (funding, deferral).
- Hub lease request priority background -> system. This is what moves queue position. `system` sits above `background` and is shed by heat after background.

## Files changed

- `config/physiology/families.yaml`: tier 1, comment updated.
- `services/orion-hub/scripts/session_roundup_loop.py`: priority system.
- `services/orion-durable-runs/tests/test_session_roundup_graph.py`: tier assertion 1.
- `services/orion-hub/tests/test_session_roundup_loop.py`: priority assertion system.

## Schema / bus / API changes

- Added: none. Removed: none. Renamed: none.
- Behavior changed: round-up lease priority and family tier.
- Compatibility notes: `priority` is an existing field of `ResourceRequirementV1`.

## Env/config changes

- None. No `.env_example` change.

## Tests run

```text
pytest services/orion-durable-runs/tests/test_session_roundup_graph.py test_run_acts.py: 33 passed, 8 skipped
pytest services/orion-hub/tests/test_session_roundup_loop.py: 60 passed, 41 skipped
scripts/check_integration_seam.py: OK
scripts/check_env_template_parity.py: PASS
```

## Evals run

No eval harness covers queue wait. Live check after deploy (below) is the proof.

## Docker/build/smoke checks

Not run (worktree). Deploy is from primary main after merge.

## Restart required

After merge, from primary `main`: rebuild and restart `orion-hub` and `orion-durable-runs` with `scripts/safe_docker_build.sh`.

Live check (UNVERIFIED until then): in the next round-up's run history, `run.accepted` -> `run.resource_granted` should be minutes, not 20+. `curl -s http://127.0.0.1:8124/runs/<run_id>`.

## Risks / concerns

- Severity: medium.
- Concern: `system` priority round-ups can take a seat ahead of queued background work (curiosity, reading) on the agent lane. One run per 15 minutes at most, only when a thread is held.
- Concern: a 27B review turn already running is never preempted, so wait can still be one full turn long.
- Concern: GPU gpu1 is not in this family's `lanes`; not changed here.
- Concern (review): Tier 1 acts that carry gpu_slot_s_by_lane feed tier1_reserved_share (orion/physiology/choice.py:334,377). The round-up now raises the Tier 1 lane reserve a little, so Tier 2 bidders see slightly less free capacity. Size UNVERIFIED. Tier weights normalize inside a tier (weights.py), so the tier means shift too. intention_promise_age_replay.py:46 holds a 0.538 weight measured at Tier 2; not re-measured.
- Mitigation: revert the two lines.

## Review findings fixed

- Finding: stale "TIER 2 IS THE DESIGN'S DEFAULT" comment sat above the new Tier 1 note.
  - Fix: trimmed.
  - Evidence: families.yaml diff.
- Review confirmed: system priority is shed less than background under heat (shed.py:56-68); no other test or config pins tier 2 / background for this family.

## PR link

(see PR)
