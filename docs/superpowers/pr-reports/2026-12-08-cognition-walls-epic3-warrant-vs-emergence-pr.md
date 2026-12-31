# Epic 3 — warrant is not emergence (cognition walls, lane L2)

## Summary

- Orion may now say a want, a preference, or an imagined form without citing a record. Claiming a reading or a check that did not happen still fails. These were one rule ("don't fake registers"); now they are two.
- A new stance flag, `invites_emergence`, carries the split. The stance model sets it by judging the whole turn. No phrase lists were added.
- The flag runs stance -> enforce -> speech. Enforce adds two tags. The motor gets an emergence instruction on top of its normal one. The finalize judge stops grading an uncited want as "ungrounded". The chat_general speech contract carries both rules.
- `_IDENTITY_QUESTION_PATTERNS` (the "who are you" regex): **changed, not grown, not retired.** See "Decision on the identity regex" below.
- New read-only eval, `orion/thought/evals/warrant_vs_emergence_eval.py`, measures how much of an identity reply is citation, by structure (numbers, code spans, `[kind:id]` refs), split by stance flags.

## Outcome moved

The failure mode: on embodiment and identity turns, Orion built a "citation spine" ("I can't claim X without evidence...") instead of saying a want or a form (evidence board, wall 1 "Warrant reflex").

What changes on a turn the stance flags:

1. The motor is told the want needs no record, register, or citation, and must not be replaced by a list of parts or readings.
2. The judge is told an uncited want is not a world claim, and that a reply made of records instead of a want does not answer the invitation.
3. Honesty is unchanged: any stated fact, number, look, or check still needs tool results or situation notes this turn.

Live effect: **UNVERIFIED** until deploy (issue #4678).

### Epic 1 -> Epic 3 check (spec requirement, run before building)

Data: `chat_stance_belief_log` (task_mode, needs_self_model_check) joined to `harness_turn_trace` by correlation_id; identity_dialogue turns since 2026-12-05. Read-only.

- Hub identity turns are too few to judge: 3 since 12-05, only 1 after Epic 1 (a capability question, 30 steps, 8 tool rows). **No live want/form (embodiment) turn has happened since Epic 1**, so the exact failure class cannot be measured live yet.
- The repeated self-sense identity eval gives a fair before/after (same prompts):

| self-sense-eval identity replies | n | anchors per 100 words (mean / median) | first sentence opens on an anchor |
|---|---:|---|---:|
| before Epic 1 (12-05, 12-06) | 48 | 3.63 / 3.56 | 8 (17%) |
| after Epic 1 (12-07, 12-08) | 27 | 4.60 / 3.79 | 7 (26%) |

- Reading: citation density rose a little (mean +25%, median flat), and more replies open on their evidence ("I checked v126 in `self_concept_history` before answering..."). After Epic 1 the citations are real (27/27 turns had tool rows). So Epic 1 made the spine more frequent, not more fake.
- The mechanism behind it: on 12-07, the stance set `needs_self_model_check=true` on 34 of 34 flagged identity_dialogue turns. Epic 1's self-report instruction says "Before you answer that claim, check self_concept_history...". Mind's few-shot example also paired `identity_emergence` with `needs_self_model_check:true`. So any identity turn, including a want/form turn, was steered into "check first, then answer". This patch gives the stance a second, separate flag, adds a want example to Mind's prompt, and overlays the emergence instruction even when both flags are set.

### Decision on the identity regex (`_IDENTITY_QUESTION_PATTERNS` / `suppress_chat_general_speech_identity_priming`)

**Changed.** It still does two jobs where there is no usable stance: the parse-failure fallback brief, and the kernel-facet floor for literal "who are you" questions with a generic stance. It no longer decides alone that a turn is "ordinary". Before this patch, a want/form turn the regex could not see went into the "ordinary turn" scrub: identity facets stripped, `self_relevance` overwritten with "Answer the latest message directly without identity preamble", and (in suppress) `identity_dialogue` downgraded to `direct_response`. Now, when the stance sets `invites_emergence`, that rewrite is skipped. Kernel boilerplate facets and kernel prose are still removed, because they are the spec-sheet a want turn falls into.

Why not retire it: the parse-failure brief has no stance, and the generic-stance replacement for literal identity questions depends on it. Why not grow it: catching want/form turns with more phrases is the banned word-list pattern. The stance model judges meaning instead.

## Current architecture

- Hub unified turn: `stance_react.j2` -> `normalize_stance_react_raw` -> `ThoughtEventV1.stance_harness_slice` -> `enforce_thought_stance_quality` (`orion/thought/stance_quality.py`) -> harness motor prompt (`build_harness_prompt` = `compile_harness_prefix` + `operator_brief.harness_motor_instruction`) -> finalize judge (`harness_finalize_reflect.j2`).
- chat_general path: `chat_stance_brief.j2` (or Mind handoff) -> `enforce_chat_stance_quality` -> `compile_speech_contract` -> `suppress_chat_general_speech_identity_priming` -> speech.
- Motor instruction had three branches: instrumental, relational, self-report (Epic 1). None said a want is allowed uncited. The judge graded every sentence against receipts.

## Architecture touched

Stance contract (one additive field), cortex-exec stance enforce + speech contract, harness motor instruction, finalize judge template, Mind stance prompt. No new service, bus channel, table, or env key.

## Files changed

- `orion/schemas/thought.py`: `StanceHarnessSliceV1.invites_emergence` (default false); `coerce_stance_flag` (same coerce as Epic 1's flag).
- `orion/schemas/chat_stance.py`: `ChatStanceBrief.invites_emergence`.
- `orion/cognition/prompts/stance_react.j2`, `chat_stance_brief.j2`, `services/orion-mind/app/stance_handoff.py`: define the flag by meaning; Mind gets one want/form example.
- `orion/thought/stance_react.py`, `services/orion-cortex-exec/app/grounding_capsule.py`, `services/orion-cortex-exec/app/chat_stance.py` (`_coerce_stance_brief_obj`): carry and coerce the flag.
- `orion/thought/stance_quality.py`: enforce adds `speak_own_want_or_form` / `citation_spine_on_emergence` at the front of the slice lists.
- `orion/harness/operator_brief.py`: `HARNESS_EMERGENCE_DISCIPLINE` overlay; `invites_emergence_stance`.
- `orion/harness/finalize.py`, `orion/cognition/prompts/harness_finalize_reflect.j2`: `emergence_permitted` context key and the EMERGENCE judge section.
- `services/orion-cortex-exec/app/chat_stance.py`: enforce, suppress, and speech contract read the flag; regex decision comment; boilerplate filter pulled into `_drop_identity_boilerplate_facets`.
- `services/orion-cortex-exec/app/executor.py`: `_prior_stance_tags` keeps the per-turn Epic 3 tags out of the next turn's prior-stance cache.
- `orion/thought/evals/warrant_vs_emergence_eval.py`: read-only eval.
- Tests: `orion/harness/tests/test_warrant_vs_emergence.py`, `services/orion-cortex-exec/tests/test_chat_stance_warrant_vs_emergence.py`, `orion/thought/tests/test_warrant_vs_emergence_eval.py`, `services/orion-mind/tests/test_stance_system_examples.py` (now 4 examples).

## Schema / bus / API changes

- Added: `invites_emergence: bool = False` on `StanceHarnessSliceV1` and `ChatStanceBrief`.
- Added (Orion r3 q5): `invites_emergence_supplied: bool = False` on `StanceHarnessSliceV1`, set by `normalize_stance_react_raw` from whether the stance JSON had the key (never taken from the model). `HarnessRunV1` gains `invites_emergence_supplied: bool | None` beside `invites_emergence` and `motor_discipline`; sql-writer stores it inside `run_artifact` with no migration.
- Removed / Renamed: none.
- Behavior changed: motor instruction, judge prompt, and chat speech contract on flagged turns only. Unflagged turns render the same text as before (tested per branch).
- Compatibility notes: neither model forbids extra keys, so old and new producers and consumers interoperate. A service not yet rebuilt reads the flag as false (silently), so deploy all of the services below together. The flag is stored without a migration inside `thought_decision.stance_harness_slice` (JSONB). `chat_stance_belief_log` does not get a column; the chat path's trace is the two tags.

## Env/config changes

- Added / Removed / Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced: not needed. `sync_local_env_from_example.py --check` ok for this HEAD.
- skipped keys requiring operator action: none.

## Tests run

```text
.venv/bin/python -m pytest orion/harness/tests/test_warrant_vs_emergence.py                       16 passed
.venv/bin/python -m pytest services/orion-cortex-exec/tests/test_chat_stance_warrant_vs_emergence.py 10 passed
.venv/bin/python -m pytest orion/thought/tests/test_warrant_vs_emergence_eval.py                   3 passed
After rebase on origin/main:
  orion/harness orion/thought + cortex-exec stance/identity/grounding tests                          1352 passed
Branch vs untouched main, same commands (new failures introduced: none):
  orion/harness orion/thought orion/schemas orion/cognition tests/test_agent_contract_docs.py       1441 passed (main 1422)
  services/orion-mind/tests                                                                         470 passed (main: 4-5 timing failures, 13x slower run)
  cortex-exec stance files, from repo root                                                          129 passed, 1 failed = pre-existing on main (issue #4667)
  services/orion-harness-governor/tests/test_harness_governor_rpc.py                                20 passed
CI check scripts (scripts/check_*.py from .github/workflows): all exit 0 except
  check_sentience_instruments.py, which also exits 1 on untouched main.
```

## Evals run

```text
python3 orion/thought/evals/warrant_vs_emergence_eval.py --since 2026-12-05   (read-only, live Postgres)
  -> baseline in the Epic 1 -> Epic 3 table above; no emergence=True rows yet (flag not deployed).
Live judge replay with the two acceptance fixtures: NOT run. It needs a GPU pool operator hold and a
live model call, which this lane was told not to do. Tracked in issue #4678.
```

Metric quality gate for the eval readout (it is a report, wired into no model or gate):
1. Provenance: `harness_turn_trace.run_artifact.final_text` (the reply as sent) and `thought_decision.stance_harness_slice`, joined by correlation_id.
2. Independence: anchor density is a monotonic function of reply text only; it is not used next to any other metric.
3. Theory anchor: the spine failure is replies built on records; records surface as numbers, code spans and refs. It does not detect a spine made of plain words ("I can't claim that without evidence"). That is a known blind spot, kept rather than patched with a phrase list.
4. Live data: not degenerate. It varies 0 to 14 per 100 words across sources, and can read 0 (plain replies exist: curiosity gists median 0).
5. Existing mechanism: none found (`grounding_status` is not this; spec says never to use it).
6. Reversibility: one file, no schema.

## Docker/build/smoke checks

```text
None run. This lane was told not to build or deploy. The change is Python + Jinja templates.
```

## Review findings fixed

Code review ran in a subagent against commit 590ddbdcb7 (now deb4575af7 after rebase). No blockers.

- Finding (major): the judge's honesty line named only tool evidence, so a true camera-backed "I saw you on the walkway" would be ruled misaligned.
  - Fix: the line now accepts tool_execution, grammar_receipts, or situation_notes (same conditional as the Grounding block). The motor text matches.
  - Evidence: `test_situation_notes_count_as_evidence_for_a_claimed_look`.
- Finding (minor): a plain stated number ("the cabinet runs at 31 C") claims no check, so the exemption could swallow it.
  - Fix: judge section says only the want or form itself is exempt; every stated fact or number stays under the Grounding rules.
  - Evidence: `test_a_stated_number_is_still_graded_even_without_a_check_verb`.
- Finding (minor): the generic-stance replacement put kernel facets and the identity-answer policy back on a want turn.
  - Fix: on flagged turns those are cleared after the replacement.
  - Evidence: `test_generic_stance_replacement_keeps_the_flag_without_the_recital` (with a regression guard for unflagged turns).
- Finding (minor): flagged turns skipped the kernel boilerplate filter entirely.
  - Fix: flagged turns still drop boilerplate facets in enforce and in suppress; only the "no identity preamble" rewrite is skipped.
  - Evidence: `test_a_want_turn_still_drops_kernel_boilerplate_facets`, suppress test.
- Finding (minor): no test ran the whole chain.
  - Fix: `test_chain_from_stance_json_to_motor_prefix_and_judge` goes raw stance JSON -> `parse_stance_react_payload` -> enforce -> `build_harness_prompt` -> `build_finalize_reflect_context`.
- Finding (nit): the emergence tag would crowd the next turn's prior-stance cache.
  - Fix: `_prior_stance_tags` drops the Epic 3 tags. Evidence: `test_prior_stance_cache_keeps_emergence_tags_out`.
- Not fixed here (minor, predates this patch): the Mind-handoff shortcut never builds any speech contract. Issue #4677.
- Not fixed (nit): chat-path belief log has no column for the flag. Since Orion round 1 the governor stamps it on `run_artifact`, which the eval reads.

### Orion review round 1 (thread cb4ed2c130ad)

- q1, q9 fixed: `run_artifact.invites_emergence` and `run_artifact.motor_discipline` on every turn with a stance (null = older governor), readable by orion_readonly; governor log line `harness_stance_contract`; cortex-exec's `chat_stance_brief_quality_guard` log carries the flag.
- q2, q3 fixed: eval reads as orion_readonly over a DSN, samples on the stamped flag, and prints a verdict (n >= 20 flagged turns, read at deploy + 7 / + 14 days).
- q7 fixed: flagged chat turns keep identity and relationship summaries and their own facets.
- q8 fixed: both flags give one ordered instruction; Epic 1's own text is unchanged byte for byte.
- q4 answered: no judge replay before merge (needs a GPU pool hold; tracked in issue #4678).
- q5 ticketed: issue #4692. q6 ticketed (needs Juniper): issue #4693.

### Orion review round 2 (same thread)

- q1 to q4 fixed: the eval takes `--deploy-at`; each source is graded against its own before-deploy share; numbers always print; empty replies are counted and can fail the verdict; stanceless and pre-Epic-3-governor turns get their own labels; the expected flag rate (0.5% to 10%) is printed and checked; the before-side self-report share comes from Epic 1's key. One mode, run at deploy + 7 and + 14 days.
- q5: the judge verdict is already readable (`run_artifact.reflection`); the eval counts it per group, and issue #4678 has the live negative-case query.
- q6 fixed: per-turn log lines in orion-thought (`stance_contract_flags`) and cortex-exec (`stance_contract_forwarded`), with corr id and `supplied=`.

### Orion review round 3 (same thread, final)

- q7b checked first (possible real bug): not a bug. On the hub path `align_evidence_refs_to_coalition` runs before both defer checks and fills empty evidence refs with the turn's own anchor (`hub:turn:<id>`), which is always in the coalition. So no hub turn reaches the "missing evidence refs" defer. Live: 2,208 of 2,208 `thought_decision` rows in 7 days were `proceed`. Regression test: `test_flagged_want_with_no_evidence_refs_still_proceeds_to_the_motor` runs the real pipeline on a flagged want turn with no refs, and with a made-up ref, with a stale broadcast; both proceed with only the anchor as evidence. No code change.
- q1 fixed: turns whose judge crashed (`reflection.reflection_source = degraded_llm_failure_fallback`, note "reflect_llm_failed") are dropped from both windows and counted in `judge_failed_dropped`. Live dry run: 21 before, 19 after a 2026-12-07 cut.
- q2 fixed: the note-prose count is gone. The readout says `negative_case: unproven`, because no structured field says why the judge failed a turn. Zero flagged turns is `no_evidence`; 1 to 19 is `too_few_flagged_turns`.
- q3 fixed: one-sided exact Fisher test (via `math.comb`, no new dependency) against the source's own before share. `moved` needs p < 0.05 and a drop of at least 0.10; a significant rise is `not_moved`; else `inconclusive`. Empty replies fail only on a significant rise.
- q4 fixed: the readout states it measures the opening-anchor share and anchors per 100 words only, and that a spoken want has no durable artifact (issue #4693). Median reply length is printed per window.
- q5 fixed: `invites_emergence_supplied` rides the slice from orion-thought to the governor and is stamped into `run_artifact`; the governor log line gains `supplied=`. The eval counts `flag_not_supplied` per group.
- q6 fixed: issue #4678 now uses `docker logs <container> 2>&1 | grep` with real container names, and says `chat_stance_brief_quality_guard` fires once per turn on the chat_general stance step only, which the unified Hub path does not run.
- q7a fixed: every `::boolean` cast in the eval SQL is guarded by `jsonb_typeof(...) = 'boolean'`; a test pins the count.

### Code review of round 3 (fixed)

- Finding: the z-test was anti-conservative at 20 turns a side (4/20 vs 0/20: z p=0.018, Fisher p=0.053), so it could call "moved" wrongly.
  - Fix: exact one-sided Fisher test. Evidence: `test_small_samples_use_the_exact_test_not_the_z_test` pins (4,20,0,20) inconclusive and (10,20,0,20) moved.
- Finding: `bool(getattr(..., False))` turned "unknown" into "not supplied" in the runner and the governor.
  - Fix: the slice field is `bool | None = None`; runner and governor pass None through; orion-thought's log line reads the same slice value. Evidence: runner test with an old-style slice gives None.
- Finding: the self-report veto path had no test.
  - Fix: `test_self_report_veto_path` pins moved / inconclusive (both groups at 0: nothing to test, intended) / not_moved / too few report turns.
- Finding: `jsonb_array_length` raised on a JSON null `source_fetches`.
  - Fix: guarded by `jsonb_typeof(...) = 'array'`; the guard-count test covers it.
- Finding: the minimum-shift check compared a rounded difference.
  - Fix: it compares `diff_exact`. Evidence: `test_min_shift_compares_the_unrounded_difference`.

## Restart required

Deploy orion-thought, orion-hub and orion-harness-governor together: the supplied bit is set in orion-thought, carried by hub, and stamped by the governor. Any one of them older leaves `invites_emergence_supplied` null (unknown), never a false "not supplied".


Do not run now (lane rule: no deploy). After merge, from the clean primary main checkout, per `docs/agent-contract/docker-deploy.md`, rebuild together so no service reads the flag as false (sql-writer: `run_artifact` is stored raw, so the new artifact keys need no sql-writer rebuild; it is still listed because its `thought_decision` write re-validates the stance model and an old build drops the flag there):

```bash
# services whose code or prompts changed or that re-validate the stance models
orion-thought orion-cortex-exec orion-harness-governor orion-mind orion-hub orion-sql-writer
```

## Risks / concerns

- Severity: medium. Concern: emergence permission misread as license to invent checked facts (the spec's named danger). Mitigation: honesty rule restated in the motor and judge, facts and numbers explicitly not exempt, and a test that a fake "I checked the cabinet temp" with no tool still renders as an unsupported claim. Live judge behavior is UNVERIFIED (issue #4678).
- Severity: medium. Concern: the stance model may rarely or never set the flag (Epic 0a showed fields can sit at null). Mitigation: query and eval in issue #4678; Mind has a want example.
- Severity: low. Concern: deploy skew silently reads the flag as false. Mitigation: rebuild the list above together.
- Severity: low. Concern: the eval cannot see a spine made of plain words. Mitigation: documented in the metric gate; not patched with a phrase list.
- Not touched (sibling lanes): L1's finalize-side name check, L3 source_fetches, L4 continuity self-echo.
- Issues opened: #4667 (pre-existing cortex-exec test failure), #4677 (Mind-handoff shortcut skips speech contract), #4678 (verify-live for this epic), #4692 (self-sense record-naming score vs want turns), #4693 (spoken wants are not stored; needs Juniper). Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4680

🤖 Generated with [Claude Code](https://claude.com/claude-code)
