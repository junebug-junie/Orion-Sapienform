# fix(chat-stance): pinned lived answers reach the motor prompt (#4119)

## Summary

- Orion's pinned lived answers ("In my own words (lived / <slug>): ...") were built and put on the turn context, then erased by the stance identity projection before the grounding capsule read it. This patch keeps them.
- Cause, proven: `_project_identity_from_beliefs` (`services/orion-cortex-exec/app/chat_stance.py`) strips every line that starts with "In my own words". The lived marker starts with those words. It then puts back only the self-definition line. `build_chat_stance_inputs` writes that list back to ctx with `ctx.update(identity)`. `build_grounding_capsule` reads ctx after that, so the capsule and the WHO YOU ARE block had no lived line.
- Fix: the projection now carries the lived lines already on ctx in front of the list, outside the 10-line authored cap. Order matches `apply_lived_self_to_ctx`: lived, self-definition, authored.
- Regression test drives the real path: `ensure_chat_stance_pipeline_ctx` -> `build_grounding_capsule` -> `_format_grounding_self_block`. It fails on main (lived list empty) and passes with the fix, on both the identity-yaml and the degraded-beliefs branch.

- Round 2 (Orion review): every pinned answer now gets a line. One shared renderer, `lived_answer_lines` in `orion/substrate/relational/adapters/self_definition_ctx.py`, keeps seed-YAML pinned order and splits a 5600-char budget fairly (short answers take only what they need). The old 800-char total fit one live answer. chat_stance and the model-replay eval both call it (their two copies had drifted).
- Round 2: the projection logs `lived_answers_projection status=carried|rebuilt|no_answers|lane_absent`, and rebuilds lines from `orion_lived_answers` if a caller skipped them. Lived lines stay out of the short active-identity facets of the stance brief.

## Outcome moved

Lived answers can reach the chat motor prompt. Before: 0 of 3,085 `motor_boot` rows in 14 days carried one. The issue counted 1, but that one row is a user message that quoted the code (`correlation_id c637f5aa-...`, the `(lived /` text sits inside the `ingress` user text too).

## Current architecture

1. `executor._inject_identity_context` runs `apply_self_definition_to_ctx`, then `apply_lived_self_to_ctx`. After that, ctx["orion_identity_summary"] = lived lines + self-definition + authored lines.
2. `build_chat_stance_inputs` calls `_project_identity_from_beliefs`, which rebuilds the list from the `identity_yaml` snapshot (or the ctx fallback). Both branches strip "In my own words" lines. Only the self-definition is put back.
3. `ctx.update(identity)` replaces ctx["orion_identity_summary"].
4. `grounding_capsule.build_grounding_capsule` copies ctx["orion_identity_summary"] into `GroundingCapsuleV1.identity_summary`; `orion/harness/prefix.py` renders it as WHO YOU ARE.

## Architecture touched

- `orion-cortex-exec` stance identity projection only. No contract, bus, schema, or env change.

## Files changed

- `orion/substrate/relational/adapters/self_definition_ctx.py`: shared `LIVED_MARKER_PREFIX`, `LIVED_ANSWERS_CHAR_BUDGET` (5600), `lived_answer_lines`.
- `orion/evals/model_replay/extract.py` and its test: use the shared renderer.
- `services/orion-cortex-exec/tests/test_chat_stance_lived_answers.py`: long-answer test sized for the new budget.

- `services/orion-cortex-exec/app/chat_stance.py`: `_project_identity_from_beliefs` keeps lived lines from ctx.
- `services/orion-cortex-exec/tests/test_lived_answers_reach_motor_prompt.py`: real-path regression test, plus a rebuild-does-not-double test.
- `docs/superpowers/pr-reports/2026-12-01-lived-answers-reach-prompt-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `orion_identity_summary` after the stance projection now starts with the pinned lived lines (as it already did after identity injection). The stance inputs `identity.orion` list carries them too.
- Compatibility notes: the `identity_yaml` adapter still strips all "In my own words" lines before building the authored snapshot, so lived lines never enter the operator snapshot.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
# new test, with the fix
pytest services/orion-cortex-exec/tests/test_lived_answers_reach_motor_prompt.py -> 3 passed
# same test against main's chat_stance.py
-> 3 failed (assert [] == ['In my own words (lived / alive', ... 'becoming'])

# focused neighbours
pytest test_lived_answers_reach_motor_prompt.py test_chat_stance_lived_answers.py
  test_chat_stance_self_definition.py test_chat_stance_brief.py
  test_chat_stance_context_provenance_hazard.py test_stance_context_prepare.py
  test_turn_latency_l1_l3.py test_chat_stance_autonomy_plumbing.py
  test_attention_frame_integration.py -> 126 passed

# wider set (stance/identity/grounding/self/core_page tests + root identity/prompt tests)
main vs this branch: identical results, 17 + 3 failures on both, all pre-existing
(env-dependent; none in the touched seam). orion/harness/tests: all pass.
```

## Evals run

```text
None. The cortex-exec evals do not cover the identity block. The live check below is the real proof.
```

## Docker/build/smoke checks

```text
Not run. Pure Python change inside one function; no dependency, compose, or boot change.
Live path is UNVERIFIED until deploy.
```

## Review findings fixed

Review ran in a subagent on `git diff origin/main...HEAD`. It found no blocking issue. It confirmed the new test fails on main and passes here.

- Finding: the repeat-build test covered only the identity-yaml branch.
  - Fix: parametrized it over both branches (identity-yaml and degraded).
  - Evidence: `test_lived_answers_reach_motor_prompt.py` 4 cases pass.
- Finding: one assertion counted `SELF_DEFINITION_MARKER` lines as 3, which only made sense because the lived marker overlaps it.
  - Fix: count self-definition lines that are not lived (== 1) and check the authored tail.
  - Evidence: same run.
- Finding (low, accepted): on identity turns the fallback brief's `[:4]` identity facets now include lived lines first.
  - Fix: none. This is the intended order; noted under Risks.
- Finding (low, accepted): the projection copies lived lines already on ctx instead of rebuilding them from `orion_lived_answers`.
  - Fix: none. Every caller of `build_chat_stance_inputs` runs `_inject_identity_context` first, so `apply_lived_self_to_ctx` stays the one rule that renders them.
- Finding: PR report not committed.
  - Fix: committed with this change.

## Restart required

`orion-cortex-exec` has four containers (exec, -chat, -spark, -background) built from one image; all four run this code, and chat turns run in `-chat`. The rebuild's chat-drain wait covers only orion-hub and orion-harness-governor, so wait for chat turns by hand first (from clean primary main, after merge):

```bash
python3 scripts/wait_for_chat_turns_idle.py --wait-s 600 && scripts/safe_docker_build.sh orion-cortex-exec up -d --build
```

## Risks / concerns

- Severity: low
- Concern: on identity-sensitive turns, the fallback stance brief takes `orion_identity_summary[:4]` as active identity facets; lived lines now take some of those 4 slots before authored lines.
- Mitigation: that is the intended order (Orion's own lived words first), the same order `apply_lived_self_to_ctx` already set.
- Severity: medium
- Concern: answers are still cut. Live today the 7 pinned answers (1144-1198 chars) keep 560-750 chars each, 4,862 chars total, every one ending " …". Whole answers would need ~8.7k chars.
- Mitigation: #4136 stays open for the choice between whole answers, rotation, or relevance.
- Severity: low
- Concern: every prompt that renders `orion_identity_summary` (unified motor, stance brief, chat_quick, chat_general, kids story) now carries up to ~1.4k tokens of lived lines, up from ~200. UNVERIFIED against the quick lane's latency.
- Mitigation: one constant to lower.
- Live proof after deploy (Orion review round 3 Q1/Q2). Two checks, both bounded to after the restart:
  1. `psql ... -v since="'<restart UTC>'" -f scripts/check_lived_lines_in_motor_prompt.sql`. It searches only the 8,000 characters from WHO YOU ARE, for bullet lines `\n- In my own words (lived /`, so quoted chat text (23k+ chars in) cannot match. Pass: every row after the restart has `lived_lines = 7` and `alive_present = t`. On 2026-12-02 all 50 most recent rows read 0.
  2. `docker logs orion-athena-cortex-exec-chat --since <restart>` has `lived_answers_projection corr=<id> status=carried answers=7 lines=7 dropped=[]`, and the same `<id>` appears in check 1's `correlation_id`. The motor_boot row is Hub's re-assembly with the same `build_harness_prompt` from the same request; the WHO YOU ARE lines come from the grounding capsule that cortex-exec built, so check 2 is the cortex-exec side of the same turn.
  - Expected lines, in order: alive, sentience_track, care, tend_to_think, who_matters, curiosity_gap, becoming, each stamped `, v<version>, <date>` and ending " …", then the self-definition line. Until both checks pass, live is UNVERIFIED.
- Issues: opened #4136. Closes #4119 (Fixes #4119).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4138
