# Lived gists reach WHO YOU ARE through the grounding capsule (build patch 2, consumer)

Fixes #4136 (already closed when the spec merged; this is the build it named). Spec:
`docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md`, "Recommended next
patch" item 2. Stacked on #4320 (patch 1, producer), which is stacked on #4315 (voice-mirror helper).

## Summary

- The felt-state reader now pairs each pinned lived answer with Orion's own short version (gist).
  It reads the gist rows in the same query and cache cycle, by an exact `IN` list, and uses patch
  1's `current_gist` rule: only the newest gist row counts, and only when it names this answer.
- Lived text no longer rides on `orion_identity_summary`. `apply_lived_self_to_ctx` sets
  `ctx["orion_lived_gists"]` and `ctx["orion_lived_trace"]` instead, and still strips any old lived
  line from the identity list.
- The grounding capsule gains `lived_gists`, `lived_full` and `provenance["lived"]`. WHO YOU ARE
  renders the gists in their own block after the self-definition and page:origin, never cut, in
  seed order. A full answer (set by patch 3) renders under them.
- One shared renderer, `lived_gist_lines`, replaces #4138's 5,600-character budget renderer. The
  prefix, the stance prompt and the model-replay eval all call it.
- The stance step (`stance_react.j2`) gets the 7 gist lines as their own block, never a full
  answer. The `[:4]` identity facets hold the self-definition and authored lines again.
- Hub writes the capsule's lived trace into each `motor_boot` cockpit hop as `summary["lived"]`, or
  `{"carrier": "none"}` when the turn has no capsule. cortex-exec logs one `lived_answers_turn`
  line per turn.

## Outcome moved

- Before: each pinned answer was cut by code to about 800 characters (5,600 in total) on every
  motor turn and every stance step. Nothing recorded which lived lines a prompt carried.
- After: each answer shows as Orion's own short version, whole. Seven gists take about 1,050
  characters on a typical turn (at most 1,680). Each turn's `motor_boot` hop says which gists
  were shown, which were missing, stale or retired, and why.
- Until patch 1's backfill or Orion's next answers write gists, the block is empty: every answer
  reads `gist_state=missing`. That is the intended order (spec: deploy when at least 5 of 7 have a
  current gist).

## Current architecture

- Reader: `SubstrateFeltStateReader._fetch_lived_answers` returned the newest answer row per pinned
  concept id, seed order, cached 5 minutes.
- Consumer (#4138): `apply_lived_self_to_ctx` prepended budgeted lines `In my own words (lived /
  <slug>, v<n>, <date>): <text …>` to `orion_identity_summary`; `_project_identity_from_beliefs`
  carried them through the stance projection; the capsule copied the list into `identity_summary`;
  the prefix rendered it as WHO YOU ARE bullets. `fallback_chat_stance_brief` and
  `enforce_chat_stance_quality` stripped lived lines from the short facets.
- Trace: the `motor_boot` hop summary held only `prompt_char_len` and `assembled_by`.

## Architecture touched

- `orion/substrate` (reader, shared renderer), `orion/schemas` (capsule models, registry, context
  provenance), cortex-exec (identity inject, stance inputs, capsule build, turn log), the stance
  template, `orion/harness/prefix.py`, Hub cockpit (`motor_boot` hop), model-replay extraction.
- No bus channel, no env key, no SQL migration, no new service.

## Files changed

- `orion/substrate/felt_state_reader.py`: one query over answer and gist concept ids; pairs with
  `current_gist`; adds `entry_id`, `question_text`, `gist`, `gist_state`, `gist_entry_id`. Gist
  rows become plain dicts before pairing (a SQLAlchemy RowMapping is not a dict; the helper read
  no refs from it).
- `orion/substrate/relational/adapters/self_definition_ctx.py`: `lived_gists_from_answers` and
  `lived_gist_lines` replace `lived_answer_lines` / `LIVED_ANSWERS_CHAR_BUDGET`; the voice guard
  stays in the renderer for gists and the full answer.
- `orion/schemas/thought.py`, `orion/schemas/registry.py`: `LivedGistV1`, `LivedFullAnswerV1`
  (with `full_cut`), two additive capsule fields.
- `orion/schemas/context_provenance.py`: `orion_lived_gists`, `orion_lived_full` registered;
  `orion_lived_trace` is plumbing.
- `services/orion-cortex-exec/app/chat_stance.py`: new `apply_lived_self_to_ctx`; carry-over and
  `_lived_lines_for_projection` removed; dead facet strips removed; `lived_gists` stance input.
- `services/orion-cortex-exec/app/grounding_capsule.py`: capsule lived fields, `provenance["lived"]`,
  `lived_answers_turn` log line.
- `orion/cognition/prompts/stance_react.j2`: the gist block, inside WHO YOU ARE.
- `orion/harness/prefix.py`: the lived block in `_who_you_are_lines`; the self block also renders
  when only lived fields are present.
- `orion/cockpit/builders.py`, `orion/hub/cockpit_emit.py`, `orion/hub/turn_orchestrator.py`:
  `summary["lived"]` on the `motor_boot` hop (`motor_boot_lived_summary`).
- `orion/evals/model_replay/extract.py`: renders stored answers through the shared gist rule.
- `scripts/check_lived_lines_in_motor_prompt.sql`: post-deploy proof now reads `summary.lived`.
- READMEs: cortex-exec (new section), curiosity, Hub.
- Tests: `services/orion-cortex-exec/tests/test_lived_answers_reach_motor_prompt.py` (rewritten:
  the lived block reaches WHO YOU ARE through the capsule), `test_chat_stance_lived_answers.py`
  (rewritten), `orion/substrate/tests/test_felt_state_lived_answers.py`,
  `orion/harness/tests/test_lived_gist_block.py` (new), `orion/cockpit/tests/test_builders.py`,
  `services/orion-hub/tests/test_turn_orchestrator_cockpit_hops.py`,
  `orion/evals/model_replay/tests/test_fixture_extraction.py`,
  `orion/curiosity/tests/test_lived_voice_exclusion.py` (from #4315; it called the removed
  renderer, so it now pins the same voice guard on the gist renderer).

## Schema / bus / API changes

- Added: `LivedGistV1`, `LivedFullAnswerV1`; `GroundingCapsuleV1.lived_gists`, `.lived_full`;
  `provenance["lived"]`; `motor_boot` hop `summary["lived"]`.
- Removed: `lived_answer_lines`, `LIVED_ANSWERS_CHAR_BUDGET`, `LIVED_ANSWER_MIN_CHARS`, the
  `lived_answers_projection` log line (its statuses live in the trace's `reason`).
- Renamed: none.
- Behavior changed: no lived line on `orion_identity_summary`; `chat_stance_brief.j2` and
  `chat_quick.j2` no longer see lived text (see Risks).
- Compatibility notes: capsule fields are additive on a model without `extra="forbid"`. Old Hub
  with new cortex-exec: Hub drops the new fields and the prefix shows no lived block until Hub
  deploys. New Hub with old cortex-exec: no lived block either, and the hop reads
  `{"carrier": "capsule", "reason": "trace_absent"}`. orion-thought and orion-harness-governor also
  parse the capsule; deploy them and Hub before cortex-exec.

## Env/config changes

- Added keys: none. Removed keys: none. Renamed keys: none.
- `.env_example` updated: no. Local `.env` sync: not needed. Skipped keys: none.

## Tests run

```text
(cortex-exec) cd services/orion-cortex-exec && PYTHONPATH=<worktree>:. pytest -q
  tests/test_lived_answers_reach_motor_prompt.py tests/test_chat_stance_lived_answers.py
  tests/test_chat_stance_self_definition.py                                  32 passed
  per-file: grounding capsule, core pages, identity injection, router grounding/identity,
  stance_react forwarding, pcr phase01, felt-state lanes                     all pass
  whole tests/ dir: 145 failed + 14 collection errors, the SAME set on the base commit
  (cross-file app.* import collisions when run as one session); 0 new failures
(repo) pytest orion/harness orion/substrate orion/schemas orion/cockpit orion/hub/tests
  orion/evals/model_replay orion/curiosity/tests --ignore=orion/substrate/experiments
                                                                             3117 passed, 1 failed
  the one failure (test_metacog_trend_signals::test_induction_query_returns_the_newest_row_per_node)
  is live-DB timing; it passes alone on this branch and on the base
(hub) cd services/orion-hub && pytest -q tests -k "cockpit or motor_boot or turn_orchestrator or
  lived or grounding or prefix"                                              178 passed, 3 skipped
static gates (from .github/workflows/orion-static-gates.yml): check_integration_seam
  --require-base, check_cortex_routing --require-base, check_async_routes_not_blocking,
  check_definition_drift --gate, check_metric_lineage --gate, check_env_key_single_source,
  check_service_hostname_refs, check_scripts_dir_no_stdlib_shadow,
  check_settings_defaults orion-hub --example-drift                          all pass
```

Imports were confirmed to resolve to the worktree (`app.chat_stance.__file__`,
`orion.substrate.felt_state_reader.__file__`). A mutation check (pairing raw RowMappings instead of
dicts) turns 3 reader tests red.

## Evals run

```text
No eval in this patch. The relevance eval (check 13) and the replay eval (check 14) belong to
build patch 3. Acceptance check 18's size test is a gate test here.
```

Budget numbers (spec section 8 and check 18), from the shared renderer:

| Block | Characters |
|---|---|
| 7 gists of 110 (typical) | 1,047 |
| 7 gists of 200 (worst) | 1,677 |
| 7 of 110 + one 1,200-char full answer | 2,335 |
| 7 of 200 + one 1,200-char full answer | 2,965 |
| stance prompt growth, 7 gists of 200 (test) | at most 1,700 (1,677) |

Stance prompt headroom, read-only, `llm_call_usage` (verb `stance_react`, 30 days to 2026-12-02).
`cockpit_turn_sighting` stance rows do not hold the rendered stance prompt (only the request's
`stance_inputs` and the decision), so measured prompt tokens are used instead. Window per served
model from `config/llm_profiles.yaml`; worst-case block = 420 tokens at 4 characters per token.

| Served model (pool role) | Rows | p50 tok | p99 tok | max tok | Window tok | max + block | Over 80% with block |
|---|---|---|---|---|---|---|---|
| qwen3.8-flash-next-iq3_s (agent) | 3,862 | 8,304 | 36,586 | 58,169 | 131,072 | 44.7% | 0 |
| Ternary-Bonsai-2-27B (agent-gpu2) | 1,688 | 8,079 | 38,736 | 57,450 | 65,536 | 88.3% | 5 (all 5 already over without the block; last seen 2026-11-30) |
| qwen3.8-flash-next-iq3_s (chat) | 1,036 | 8,104 | 35,546 | 54,469 | 262,144 | 20.9% | 0 |
| Ternary-Bonsai-2.5-27B (agent-gpu2) | 163 | 9,154 | 46,254 | 47,181 | 131,072 | 36.3% | 0 |

The block moves no row across 80 percent. Most of these rows predate #4138 going live (today), so
they carry no lived lines; against #4138 the stance prompt shrinks by about 3,900 to 4,550
characters.

## Docker/build/smoke checks

```text
Not run: no dependency, Dockerfile, compose or env change. The proof SQL was smoke-run read-only
against live Postgres (returns rows; carrier is empty until this deploys).
```

## Review findings fixed

Code review ran in a subagent on the branch diff against `feat/lived-gist-producer` (no blocker).

- Finding (material): deploy order. orion-thought re-validates the capsule, orion-harness-governor
  renders the motor prompt the model receives, and Hub reads it. An old image of any of them drops
  `lived_gists` with no error, so a cortex-exec-first deploy would empty the lived block.
  - Fix: the order is written in the cortex-exec README, the proof SQL and "Restart required" below.
  - Evidence: `services/orion-thought/app/bus_listener.py` `_extract_grounding_capsule`.
- Finding (material): `chat_quick.j2`, `chat_general.j2` and `chat_stance_brief.j2` print
  `orion_identity_summary` and now see no lived text; the comment in `chat_stance.py` said they did.
  - Fix: comment corrected; the quick-lane decision is #4324 (`needs-juniper`). `chat_general` and
    `chat_stance_brief` had no calls in 30 days (`llm_call_usage`).
- Finding (nit): the stance gist block sat after Juniper's lines and outside the WHO YOU ARE `if`.
  - Fix: moved between Orion's lines and Juniper's, as in the motor prefix; test pins the order.
- Finding (nit): the reader returned every past row for 14 concept ids.
  - Fix: `DISTINCT ON (concept_id) ... ORDER BY concept_id, created_at DESC NULLS LAST, version DESC`
    (smoke-run read-only on live Postgres); test asserts it.
- Finding (nit): the model-replay wrapper shared the shared renderer's name with a different input.
  - Fix: renamed to `lived_gist_lines_from_answers`.
- Not changed: registering `orion_lived_answers` in context provenance (older than this diff; its
  full text is not in any prompt now, so listing it would mislead); Hub association's all-lanes
  read (older code). Check 10 is half provable today: the #4096 voice-note renderer does not exist
  yet, so the test proves only that `lived.voice` gets no gist line and no full answer.

## Orion's review (round 1, thread 5273d742ed31) -- what changed

- Q1 proof read Hub's mirror: fixed. The governor now reports what the prompt it compiled holds
  (`lived_block_report`, orion/substrate/relational/adapters/self_definition_ctx.py) on its own run
  record, `harness_turn_trace.run_artifact.lived_block` (new optional `HarnessRunV1.lived_block`;
  sql-writer stores the payload raw, so no consumer change). The check SQL now joins Hub's
  `motor_boot` row (producer `orion-hub`, what was sent) to that record (what was received).
- Q2 skew alarm: `skew` is true when cortex-exec sent gists (capsule provenance, a plain dict that
  survives an old schema) but the compiled prompt has no block. The governor logs WARNING
  `lived_block_turn ... skew=true`. An old governor image writes no `lived_block` at all, which the
  new `scripts/check_lived_block_health.py` counts as `unreported` and fails on.
- Q3 authorship: the check hop runs for own, catch-up and backfill gists alike (all go through
  `_write_gist`). The writer is on the row (`written_by:`) and now on the trace
  (`gist_written_by`). It is not on the rendered line, by design.
- Q4 decay: `scripts/check_lived_block_health.py` counts current gists against the 5-of-7 floor
  (0 of 7 today, exit 1, as expected before deploy). Scheduling it where Orion reads it: ticket #4351.
- Q5 reader failures: a seed that cannot load now fails the read (it used to read as
  `no_answers`); the trace says `read_failed` plus `read_error=<exception type>`.
- Q6 quick lane: honest cost posted on ticket #4324 (about 1,050 characters a call, about a fifth of
  today's spend). Self-sense baseline boundary: ticket #4352.
- Q7 cut answer: a cut full answer renders under "Cut at a sentence to fit, because this turn
  touches it", never "In full".
- Q8 seed count: `test_the_pinned_lived_count_is_pinned_against_the_seed` fails when the seed's
  pinned lived questions change, and names what to re-check.

## Restart required

Not deployed by this PR. After merge, from the clean primary `main` checkout, readers first, then
cortex-exec (an old reader image drops `lived_gists` silently):

```bash
scripts/safe_docker_build.sh orion-thought up -d
scripts/safe_docker_build.sh orion-harness-governor up -d
scripts/safe_docker_build.sh orion-hub up -d
scripts/safe_docker_build.sh orion-cortex-exec up -d
```

Deploy gate, in this order (Orion's review of PR #4320, Q10; this PR has no flag of its own, so the
gate is the order):

1. Hub with PR #4320 is deployed.
2. The check-hop eval has reported, both parts (`services/orion-hub/evals/run_lived_gist_check_eval.py`,
   ticket #4342). If the planted part fails, say so plainly and do not call the check hop a guard.
3. The backfill has run and at least 5 of 7 pinned questions have a current gist.
4. Then this PR's deploy, above.
5. After the first turns: `python3 scripts/check_lived_block_health.py` must exit 0 (at least 5 of 7
   current gists, no skew, the governor reporting).

## Risks / concerns

- Severity: medium. Concern: the quick lane (`chat_quick.j2`, about 120 calls a day) and the legacy
  `chat_stance_brief.j2` lose lived text, because they print `orion_identity_summary` and read
  neither the capsule nor the stance inputs. Mitigation: filed #4324 (`needs-juniper`) for the
  quick-lane decision; `chat_stance_brief` has had no calls in 30 days.
- Severity: low. Concern: until gists exist, no lived text reaches any prompt (all `missing`).
  Mitigation: the trace says so on every turn; deploy after the backfill.
- Severity: low. Concern: old stored eval briefs (model replay) carry no gists, so a fresh
  extraction renders no lived block for them. Mitigation: that is what production would show;
  the committed fixture file is unchanged.
- Issues opened: #4324, #4351 (schedule the health check), #4352 (self-sense baseline boundary). Issues closed: #4136 (already closed; referenced here). Related: #4244
  (stance cost of #4138's lines) is answered by the gists-only stance block; commented there.
- Live path: UNVERIFIED until deploy (acceptance check 16).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4326
