## Summary

- Answers Orion's round 2 on #4087 (merged) with three small honesty fixes to Inner Sky cards.
- GPU wait cards now say when the holders overlap, so their times are not read as shares of the wait.
- Link cards now say their count is a lifetime total, not today's traffic.
- The live dossier eval lists the experience kinds that have never been built from a live row.

## Outcome moved

Before: "http:anthropic held it 9 min 9 s of the wait" plus two more holders added up to 20 min 18 s against an 11 min 10 s wait, with no word why. A link card said "followed ... 361541 times", and Juniper asked Orion about it in the first real Ask Orion turn (2026-12-02 05:54Z). Orion had to work out that the number was a lifetime counter.

After: the GPU card says "The agent GPU serves more than one lease at a time, so the holders below overlap: their times add up to more than the wait." The link card says "... times since the count began (a lifetime total, never reset; not today's traffic)."

## Current architecture

- `orion/sky_trail/hops.py` gpu_pool_hop sums each other holder's overlap with the wait (`_holders_during`).
- `orion/sky_trail/resolve.py` _resolve_link reads the bus synapse graph's cumulative count.
- `services/orion-hub/evals/run_sky_dossier_eval.py` samples live experiences under both roles.

## Architecture touched

- orion/sky_trail (hops, resolve), the dossier eval.

## Files changed

- `orion/sky_trail/hops.py`: overlap sentence when the holders' times sum past the wait (1 s slack).
- `orion/sky_trail/resolve.py`: lifetime wording on the link sentence.
- `orion/sky_trail/tests/test_resolve.py`: overlap, sequential-holders (no line), lifetime-link tests.
- `services/orion-hub/evals/run_sky_dossier_eval.py`: "kinds never built from a live row" report.

## Schema / bus / API changes

- Added: none. Removed: none. Renamed: none.
- Behavior changed: card wording only (`plain`).
- Compatibility notes: none.

## Env/config changes

- Added keys: none. Removed: none. Renamed: none.
- `.env_example` updated: no. Local `.env` sync: not needed. Skipped keys: none.

## Tests run

```text
PYTHONPATH=. pytest -q orion/sky_trail/tests orion/dig/tests/test_sky_cmd.py -> 48 passed
cd services/orion-hub && pytest -q tests/test_inner_sky_routes.py tests/test_inner_sky_page.py -> 46 passed in 0.96s
```

## Evals run

```text
PYTHONPATH=. python services/orion-hub/evals/run_sky_dossier_eval.py --recent 40 --old 10 -> 0 FAIL
  kinds never built from a live row: experiment_result
Live dig sky experience:gpu_wait:006ff733dece4f9186431049a51e0b80 prints the overlap sentence.
```

## Docker/build/smoke checks

```text
No Docker build. Python only, inside the existing Hub image.
Live since #4087 deploy (2026-12-01 18:07Z): 8 /explain calls from Juniper's browser, all 200 (links, a service,
an action_outcome), and one real Ask Orion chat turn (05:54Z) that Orion answered.
```

## Review findings fixed

- Finding (code review subagent, nit): the no-overlap test passed with any threshold.
  - Fix: it now uses two holders one after another whose times sum below the wait.
  - Evidence: `test_holders_one_after_another_get_no_overlap_line`.

## Restart required

```bash
# after merge, from the clean primary main checkout:
scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: medium. Concern: the dream experiment's arm is blind only in Python while orion_readonly can read the tables (#4085). Orion asked whether to pause the experiment until the REVOKE is back. Mitigation: Juniper's decision, noted on #4085.
- Severity: low. Concern: `experiment_result` has never been built from a live row. Mitigation: the eval now lists it.
- Issues opened: none. Closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4166

🤖 Generated with [Claude Code](https://claude.com/claude-code)
