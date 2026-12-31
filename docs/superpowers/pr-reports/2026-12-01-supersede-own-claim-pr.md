## Summary

- The supersede checker (write-time corrections) voted "correction" 3 of 3 on a pair where the newer memory B restated the older memory A's value while correcting a different wrong claim (issue #3833, hard negative `veto:a3a878d3:c0dc86c8`).
- Each vote now writes A's own claim in a few words, what B says about that claim, and `b_agrees_with_a` (yes/no). A vote may act only on an explicit "no". A missing or unclear answer never acts.
- The prompt says the thing B calls wrong must be something A itself says.
- `CHECK_VERSION` is now `supersede_classify.v3.6`. The eval gate is per version, so v3.6 needed and has its own recorded pass.
- Answer limit for the check raised from 200 to 300 tokens (three more fields). No answer was cut at 200 in the eval; this is headroom.

## Outcome moved

The write-time correction gate was closed: the last v3.5 eval (11-24) failed on this pair, so no corrections applied. v3.6 passes its eval.

After Orion's second review the gate also checks the eval's answer limit (`summary.max_tokens`). The two recorded v3.6 passes were written before the eval stored its config, so they do not count. **After deploy the gate stays closed (`eval_gate:eval_config_mismatch`), the same as live today.** It opens only when someone records a new v3.6 eval at 300 tokens.

After Orion's third review there is also an apply-only switch, `MEMORY_SUPERSEDE_APPLY`, **off by default**. With it off, the check still runs and proposes (audit rows, held links), but nothing is applied, and every plan says `apply_switch_off:MEMORY_SUPERSEDE_APPLY`. Turning it on is Juniper's yes on #4147 (write-time apply with no per-pair review). Both the gate and the switch must be open before anything applies.

| | v3.5 (11-24, run 739dd259) | v3.6 at 200 tokens (run 0f9f5c5e) | v3.6 at 300 tokens (run b434a2c4) |
|---|---|---|---|
| passed | no | **yes** | **yes** |
| false acts | 1 | **0** | **0** |
| hard-negative false acts | 1 | **0** | **0** |
| precision | 0.96 | 1.00 | 1.00 |
| recall (pooled) | 0.706 | 0.706 | **0.647** |
| real labelled positives acted | 0 of 10 | 0 of 10 | 0 of 10 |
| answer errors | 0 | 0 | 0 |

At the 300-token limit production uses, recall is 0.647 (update positives 6 of 8 instead of 8 of 8). All of the recall is synthetic: in every v3 eval (v3.1 to v3.6) the real labelled positives acted 0 of 10 (#4151). The eval now prints and stores real recall as its own number.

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
- `services/orion-durable-runs/tests/test_episode_distill_graph.py`: expects 300, the shared constant.

Orion round 2:

- `orion/memory/episode/supersede.py`: `CHECK_MAX_TOKENS = 300`, shared by all callers; `eval_gate` matches it against the eval row's `summary.max_tokens`.
- `orion/memory/episode/supersede_eval.py`: `MIN_RECALL = 0.5` floor in `passed` (recorded v3 passes: 0.60 to 0.71).
- `scripts/memory_supersede_eval.py`: the eval row stores its config (max_tokens, vote temperature, min confidence, repeats, set, timeout).
Orion round 3:

- `services/orion-durable-runs` (`settings.py`, `.env_example`, `docker-compose.yml`, `app/admission_runtime.py`): `MEMORY_SUPERSEDE_APPLY`, default false, passed to the plan as `apply_switch`.
- `orion/memory/episode/supersede.py`: `apply_switch` on `plan_for_new_rows`; off adds `apply_switch_off:<name>` to `refused_because`.
- `orion/memory/episode/supersede_eval.py`, `scripts/memory_supersede_eval.py`: `real_tp`, `real_positive_items`, `real_recall` on the score; the run prints a "real positives acted" line.
- Tests: `test_the_apply_switch_off_proposes_but_holds`, `services/orion-durable-runs/tests/test_supersede_apply_switch.py`, `test_real_positives_are_scored_on_their_own`.
- `scripts/memory_supersede_pass.py`: `dry-run --new-since/--new-until` (only rows written in the window are the newer side) and an exclusive lock on `--dir`.

## Schema / bus / API changes

- Added: none (vote audit JSON gains `b_agrees`; eval row summary gains `max_tokens` and `config`, no migration).
- Removed: none
- Renamed: none
- Behavior changed: a correction or update must disagree with A's own claim. The eval gate also needs a matching `max_tokens` and recall >= 0.5.
- Compatibility notes: v3.5 dry-run plans are now stale (version mismatch) and will not apply; that is intended.

## Env/config changes

- Added `MEMORY_SUPERSEDE_APPLY=false` to `services/orion-durable-runs/.env_example`, `settings.py` (default false) and `docker-compose.yml` (default false).
- Local `.env` synced: `sync_local_env_from_example.py --all-keys orion-durable-runs` added `MEMORY_SUPERSEDE_APPLY='false'`; `--check` exit 0 (ok for this HEAD).
- Setting `MEMORY_SUPERSEDE_APPLY=true` in the live .env (then a rebuild of orion-durable-runs) is Juniper's call on #4147.

## Tests run

```text
.venv/bin/python -m pytest orion/memory/episode/tests services/orion-durable-runs/tests/test_episode_distill_graph.py -q
457 passed, 38 skipped (the 38 are Postgres tests; CI runs them), plus services/orion-durable-runs/tests/test_supersede_apply_switch.py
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
- Finding (round-2 review): a run at another answer limit read as `eval_missing`, hiding why the gate was closed.
  - Fix: the gate returns `eval_config_mismatch` when a run exists for this version at another limit.
  - Evidence: `test_eval_gate_open_only_on_a_passing_run_for_this_check_version`, PG gate test.
- Note (not changed): `a_claim` / `b_on_a_claim` text is not stored in the audit. That keeps memory text out of audit rows.

## Restart required

```bash
scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

## Risks / concerns

- Severity: low
- Concern: `scripts/memory_supersede_pass.py dry-run` was not re-run over the backfill (1,912 checks, long GPU run). The eval holds the exact pair, 2 of 2 runs, 0 acts.
- Mitigation: run the dry run after deploy; per #3721, no pair is applied without Juniper reviewing it.
- Concern: no eval has ever acted on a real positive (real confirmation_revise items 0 of 10 in every v3 run). Recall comes from synthetic items only. In the closed window, distill asked 236 pairs and linked 0.
- Concern: 8 of 26 episodes written 11-24..12-01 (23 rows) have no supersede run at all.
- Concern: dream-day rows never get a supersede check (8 of 26 episodes in the window).
- Issues: fixes #3833. Opened #4147 (verify-live). Commented #3715 (gate closes silently). Round 2: opened #4150 (re-check the closed-gate window), #4151 (no real positive ever acts), #4152 (dream-day rows skip the check); commented #4147 and #3715, both now needs-juniper.

## PR link

(see PR)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
