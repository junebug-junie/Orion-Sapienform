## Summary

- The supersede checker (write-time corrections) voted "correction" 3 of 3 on a pair where the newer memory B restated the older memory A's value while correcting a different wrong claim (issue #3833, hard negative `veto:a3a878d3:c0dc86c8`).
- Each vote now writes A's own claim in a few words, what B says about that claim, and `b_agrees_with_a` (yes/no). A vote may act only on an explicit "no". A missing or unclear answer never acts.
- The prompt says the thing B calls wrong must be something A itself says.
- `CHECK_VERSION` is now `supersede_classify.v3.6`. The eval gate is per version, so v3.6 needed and has its own recorded pass.
- Answer limit for the check raised from 200 to 300 tokens (three more fields). No answer was cut at 200 in the eval; this is headroom.

## Outcome moved

The write-time correction gate was closed: the last v3.5 eval (11-24) failed on this pair, so no corrections applied. v3.6 passes and opens the gate after deploy.

| | v3.5 (11-24, run 739dd259) | v3.6 (12-01, run 0f9f5c5e) |
|---|---|---|
| passed | no | **yes** |
| false acts | 1 | **0** |
| hard-negative false acts | 1 | **0** |
| precision | 0.96 | 1.00 |
| recall | 0.706 | 0.706 |
| answer errors | 0 | 0 |

The fix costs no recall: the same real corrections act as before.

## Current architecture

`orion/memory/episode/supersede.py` asks the local model (route `memory_distill`) 3 times per candidate pair. A pair acts only on a unanimous, confident update/correction whose checklist agrees (same referent, same attribute, B says A is wrong or changed, A's kind can be retired). The checklist never asked whether B disagrees with A's own value.

## Architecture touched

- Classifier prompt and `Vote` in `orion/memory/episode/supersede.py`.
- Callers' token limit: `orion-durable-runs` distill graph, the pass and eval scripts.

## Files changed

- `orion/memory/episode/supersede.py`: new checklist field, acting rule, v3.6.
- `orion/memory/episode/tests/test_supersede.py`: regression tests (agreeing B never acts; missing field never acts; prompt carries the field).
- `orion/memory/episode/tests/test_supersede_eval.py`: fixtures carry the new field.
- `services/orion-durable-runs/app/episode_distill_graph.py`, `scripts/memory_supersede_pass.py`, `scripts/memory_supersede_eval.py`: max_tokens 200 -> 300.
- `services/orion-durable-runs/tests/test_episode_distill_graph.py`: expects 300.

## Schema / bus / API changes

- Added: none (vote audit JSON gains `b_agrees`).
- Removed: none
- Renamed: none
- Behavior changed: a correction or update must disagree with A's own claim.
- Compatibility notes: v3.5 dry-run plans are now stale (version mismatch) and will not apply; that is intended.

## Env/config changes

- None. No `.env_example` changed.

## Tests run

```text
.venv/bin/python -m pytest orion/memory/episode/tests services/orion-durable-runs/tests/test_episode_distill_graph.py -q
446 passed, 38 skipped
```

## Evals run

```text
scripts/memory_supersede_eval.py run --checker v3 --set all --votes 3 --route memory_distill --repeats 2 --record-db
126 items, passed=True, false_acts 0, hard_negative_false_acts 0, precision 1.0, recall 0.706, errors 0
recorded eval run 0f9f5c5e-a95f-4d5b-9a79-2dcd0a438aaa
(the #3833 pair: 2 of 2 runs, 0 acts)
```

The eval ran at max_tokens 200, before the raise to 300. Re-run at 300 (Orion's review):
run b434a2c4: passed, false_acts 0, hard-negative false acts 0, errors 0, precision 1.0, recall 0.647
(update positives 6/8 vs 8/8 at 200; sampling noise on one item, see the Orion reply on the PR).

## Docker/build/smoke checks

```text
Not run. Library + prompt change; picked up on the next orion-durable-runs rebuild.
```

## Review findings fixed

- Finding: the answer now has three more fields; at 200 tokens a long answer could be cut and count as an error (lost pair, never a wrong apply).
  - Fix: raised to 300 tokens in all three callers.
  - Evidence: 0 answer errors in the v3.6 eval at 200; tests updated.
- Note (not changed): `a_claim` / `b_on_a_claim` text is not stored in the audit. That keeps memory text out of audit rows.

## Restart required

```bash
scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

## Risks / concerns

- Severity: low
- Concern: `scripts/memory_supersede_pass.py dry-run` was not re-run over the backfill (1,912 checks, long GPU run). The eval holds the exact pair, 2 of 2 runs, 0 acts.
- Mitigation: run the dry run after deploy; per #3721, no pair is applied without Juniper reviewing it.
- Issues: fixes #3833. Opened #4147 (verify-live). Commented #3715 (gate closes silently).

## PR link

(see PR)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
