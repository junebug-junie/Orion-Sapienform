# [old name] class close-out: one referent, one current name (issue #4428, Epic 2 close-out + Epic 1b)

Private details in this file are in brackets.

## Summary

- The page fold now refuses a page that names one dog as two. It reads which names are one from the memory records: a rename successor row says `[dog] (formerly [old name])` where the row it retired said `[old name]`. Nothing is keyed to "[old name]".
- A refused page lands in `memory_page_fold_attempt.error_kinds` as `one_referent_as_two` or `former_name_as_living`.
- The stored page is no longer a carrier. Before the fold sees "my current page", any sentence on it that names one referent as two is removed. The prompt also says which names are one.
- In chat, the harness governor changes a former name that Orion says as a living name into the current name. It does this in the memory the motor reads and in the reply. `run_artifact.lived_name_check` records it.
- The rewrite leaves alone: past tense ("was named [old name]"), quotes, code, links, a turn where Juniper's own message says the old name, and a sentence that says both names. That last case is counted (`two_name_sentences`), not fixed (issue #4670).

## Outcome moved

- Live dry-run with the deployed (old) code, 2026-12-08 04:03 UTC: the model copied the v17 two-dog sentence again. The old check refused the page only for an unrelated number. The new check refuses that sentence as `one_referent_as_two`.
- New-code dry-run (`scripts/core_page_dry_run.py`, same live records, read-only, nothing written): the stale sentence was not in the prompt. The passing draft (attempt 2) said "They have a white dog named [dog] (formerly [old name])". That is one dog.
- Replay of the 2026-12-03 window (22 hub replies): 4 replies say a former name. 2 are rewritten to "[dog]". 1 is left because Juniper's own message said "[old name] is no more". 1 is a two-name sentence ("[old name] and [dog] are real dogs"), counted, not fixed.

## Current architecture

- `orion/memory/pages/juniper.py` `build_fold_prompt` hands the stored page back to the model ("Rewrite it; keep what the records still support"). `check_page` checks cites, quotes and numbers only. Live v16 and v17 both carried "though they also have a dog named [dog]".
- Epic 2 (PR #4429) retired the four [old name] event rows with successors in the "(formerly ...)" form. `fold_inputs_two_dogs` only reports.
- The governor's `_gate_claims` (`services/orion-harness-governor/app/bus_listener.py`) is the gate a harness turn's draft, preview, final and degraded texts pass. It had no name check. Texts that do not go through a harness turn do not pass it (see Coverage below).

## Architecture touched

- orion-durable-runs: nightly fold tick reads alias pairs, drops stale stored sentences from the prompt, checks the output.
- orion-harness-governor: alias pairs read once per turn (cached 10 min, capped at 1 s), capsule rewrite before the motor, reply rewrite in `_gate_claims`, trace on the run artifact.
- Shared: `orion/memory/episode/name_aliases.py` (derivation, checks, rewrite), `orion/memory/pages/referents.py`, `orion/harness/lived_names.py`.

## Files changed

- `orion/memory/episode/name_aliases.py`: new. Pairs from supersede successors, page check, reply rewrite, cached read.
- `orion/memory/pages/referents.py`: new. Fold glue: `prompt_current`, `apply_referent_check`, notes.
- `orion/memory/pages/guard.py`: `drop_sentences` shared by the veto fallback and the stale-sentence drop.
- `services/orion-durable-runs/app/core_page_fold.py`: reads pairs, drops stale sentences, checks output, retry note, `name_aliases_unreadable` note.
- `scripts/core_page_dry_run.py`: same check as the nightly fold.
- `orion/harness/lived_names.py`: new. Governor-side load, capsule rewrite, trace.
- `orion/harness/runner.py`: `HarnessMotorResult.name_aliases`.
- `orion/schemas/harness_finalize.py`: `HarnessRunV1.lived_name_check` (additive).
- `services/orion-harness-governor/app/bus_listener.py`: wiring.
- `orion/harness/evals/lived_name_replay_eval.py`: replay eval (fixture in CI, live with dumped inputs).
- Tests: `orion/memory/episode/tests/test_name_aliases.py`, `orion/memory/pages/tests/test_referents.py`, `orion/harness/tests/test_lived_names.py`, `services/orion-durable-runs/tests/test_core_page_fold_referents.py`, `services/orion-harness-governor/tests/test_lived_name_check.py`.
- CI: `.github/workflows/lived-name-check-tests.yml` (new), `.github/workflows/core-memory-pages-tests.yml`.

## Schema / bus / API changes

- Added: `HarnessRunV1.lived_name_check` (dict or None): `status` (`ran` / `unavailable` / `user_named_former`), `aliases`, `digest_rewrites`, `reply_rewrites`, `two_name_sentences`, `fired`. Query: `run_artifact->'lived_name_check'->>'fired'`.
- Added: `memory_page_fold_attempt.error_kinds` values `one_referent_as_two`, `former_name_as_living`, `name_aliases_unreadable` (text values, no column change).
- Added: `FoldResult.name_aliases`, `FoldResult.alias_sentences_dropped` (health / logs).
- Removed / renamed: none.
- Compatibility: additive field. No consumer validates `HarnessRunV1` with `extra="forbid"` (checked in review). sql-writer stores the whole payload as JSON.

## Env/config changes

- Added keys: none. The governor reuses `ORION_MESH_EDGE_PG_DSN` (role `orion_readonly`, which already has SELECT on `episode_memory`; checked: the alias query returns 4 rows as that role).
- `.env_example` updated: no. Local `.env` sync: not needed.

## Tests run

```text
.venv/bin/python -m pytest -q orion/memory/episode/tests orion/memory/pages/tests orion/harness/tests
  1729 passed, 40 skipped
services/orion-durable-runs: pytest tests/test_core_page_fold_referents.py tests/test_core_page_fold.py
  63 passed
services/orion-harness-governor: pytest tests
  134 passed, 1 failed (test_fcc_warm_pool_wiring::test_start_passes_settings_into_pool_config;
  fails the same way on main e596476637, unrelated)
pytest tests/test_unified_turn_schemas.py tests/test_unified_turn_bus_catalog.py   38 passed
scripts/check_integration_seam.py   OK
scripts/check_cortex_routing.py     ok
```

## Evals run

```text
python orion/harness/evals/lived_name_replay_eval.py            fixture: 7 replies, 0 mismatches
python orion/harness/evals/lived_name_replay_eval.py --replies <2026-12-03 window, 22 hub replies> --alias-rows <live>
  replies_with_former_name=4 replies_rewritten=2 replies_with_two_name_sentence=1 (user_named_former=1)
Live fold dry-run, deployed code: POST :8124/core-pages/juniper/fold?dry_run=true
  run 1 03:56Z llm_failed (gpu_pool_unavailable); run 2 04:03Z rejected (unbacked_number only),
  page copied the v17 two-dog sentence; new check on that text: one_referent_as_two
New-code dry-run: scripts/core_page_dry_run.py --page juniper --attempts 3 --no-page (read-only, no write)
  name_aliases=2 alias_sentences_dropped=1; attempt 1 rejected (unbacked_number), attempt 2 ok,
  dog sentence: "They have a white dog named [dog] (formerly [old name])"
Audit, 7 active episode_memory rows mentioning [old name]: 0 speak [old name] as a living separate dog
  (rename row bf26841e, rename restatement 49a3fd94, follow-up fff43ea0 "the name [old name]",
   successors daaa8510 93b48ee0 eaf45233 feb2c363 all "(formerly ...)")
```

## Docker/build/smoke checks

```text
Not run. No Dockerfile, requirements or compose change. New imports are stdlib plus psycopg2
(already in orion-harness-governor requirements) and psycopg (already in orion-durable-runs).
```

## Review findings fixed

- Finding: the record diff could make a junk name ("[dog] and Bob", "the dog").
  - Fix: the diff must end at the "(formerly" paren, and the name must hold a capitalized word.
  - Evidence: `test_diff_must_end_at_the_formerly_paren`.
- Finding: "Juniper renamed [old name] to [dog]" was always refused.
  - Fix: "renamed (from)" is a former marker; a rename sentence passes when it cites a record that itself relates the two names.
  - Evidence: `test_rename_sentence_with_renamed_marker_passes_with_the_rename_record`, `test_rename_sentence_citing_the_rename_record_passes`.
- Finding: the reply rewrite skipped "[dog] and [old name] are both hungry" silently, and turned "[short name] and [old name]" into "[short name] and [dog]".
  - Fix: a capitalized word of the current name counts as the current name; both-name sentences are counted in `two_name_sentences`.
  - Evidence: `test_short_form_of_the_current_name_counts_as_the_current_name`, `test_a_two_dog_sentence_is_left_as_written_and_counted`.
- Finding: URLs, code and single quotes were rewritten.
  - Fix: protected spans (code fences, inline code, URLs, quotes, *italics*).
  - Evidence: `test_code_links_and_single_quotes_are_not_rewritten`, `test_an_italic_quote_of_her_words_is_left_alone`.
- Finding: a dead database could add 5 s to a turn.
  - Fix: the read is capped at 1 s per turn (thread keeps filling the cache); connect timeout 3 s; failed reads cached 60 s.
  - Evidence: `test_a_slow_read_does_not_hold_the_turn`.
- Finding: failure paths traced no reply rewrites though the draft was rewritten.
  - Fix: those paths trace the gated draft.
  - Evidence: `test_finalize_failure_path_counts_the_draft_rewrite`.
- Finding: chained renames depended on sort order; marker lookbehind was quadratic; CI missed governor tests.
  - Fix: chains resolve to the last name; lookbehind capped at 40 chars; workflow runs governor turn tests, `orion/harness/tests` and the eval.
  - Evidence: `test_chained_renames_resolve_to_the_last_name`, `test_long_reply_stays_linear`.
- Found by my own replay (not the reviewer): the live rename turn would have been rewritten ("did he ever turn around for [dog]?", "*[dog] is no more.*").
  - Fix: no reply rewrite when Juniper's message says a former name; italics are protected.
  - Evidence: `test_a_turn_where_juniper_says_the_old_name_is_not_rewritten`, eval fixture.
- Not changed, on purpose:
  - A sentence that says the current name twice is still refused. Live v17 has exactly that shape. A true "[dog] ... [dog]'s toy" sentence costs one retry, and the retry note asks for one mention per sentence.
  - The motor still sees "[dog] (formerly [old name])" on the page. Issue #4428's acceptance asks for that form.
  - The trace names the pair. The records already hold both names.
  - `run_artifact.memory_digest` keeps what cortex-exec sent. `digest_rewrites` says what changed.

## Restart required

```bash
# After merge, from the clean primary main checkout (ask Juniper first):
scripts/safe_docker_build.sh orion-durable-runs up -d --build
scripts/safe_docker_build.sh orion-harness-governor up -d --build
```

## Orion round 1 (PR #4671) changes

- q1: a pair whose former name shares a word with an active `person` name is never loaded. A one-word former name ("[old name]") is never replaced: it keeps its word and gains "(now [dog])".
- q2: pairs come only from rows the reviewed rename pass wrote (`prompt_version LIKE 'rename_alias.%'`). A "(formerly X)" that Orion or the distiller writes is not a rule. Revoking a pair is retiring that row.
- q3: superseded by round 2 (below).
- q4: `skipped_user_named` counts what the exemption held back.
- q6/q7: `chat_history_log.response` is the rewritten text (governor final_text -> hub `llm_response` -> `publish_chat_history`). `reply_spans` and `digest_spans` keep each changed sentence before and after.
- q8: status `empty` (read worked, no pairs) is distinct from `ran`, with a warning log. `scripts/check_lived_name_check.py` fails when rename rows exist but no pairs load, or when most turns read `unavailable`.
- q9: `scripts/check_lived_name_check.py` reads as orion_readonly through `scripts/orion_sql_read.py`.
- q10: the prompt drop reads stored cites like the output check, so a rename sentence citing the rename record stays. Notes `alias_sentences_dropped` and `alias_page_all_dropped` land in `memory_page_fold_attempt.error_kinds`.
- q11: a head word alone ("[short name]") is case-sensitive; the lowercase word is not the dog.
- q12: `Refs #4428` instead of `Fixes`.

## Orion round 2 (PR #4671) changes

Replacing is now the narrow case. Evidence: of the 4 replies on 2026-12-03 that said a former name, the real slips were 3 mentions; 2 were possessives ("[old name]'s [a private matter]", "[old name]'s jurisdiction") and 1 was an object ("fall on [old name]").

- Replaced: only a full former name used as a possessive. "[old name]'s [a private matter]" -> "[dog]'s [a private matter]".
- Left as written and counted (`kept_name_subject` on the trace): a former name that is the subject of an auxiliary or being verb. "[old name] is no more" stays exactly as written.
- Annotated, "<former> (now <current>)": every other use, including objects ("I miss [old name] (now [dog])") and any one-word former name. The old name always stays.
- The replay eval now checks shapes, not pinned strings: untouched means output == input; annotate means every former-name mention is still there and "(now ...)" was added; replace means no former name is left and putting it back gives the input again.

## Coverage

Covered: harness turns through orion-harness-governor (chat and agent lanes). What the motor reads: the capsule digests, core page text, relationship and identity bullets, the recalled lived answers (gists and the one full answer), and the queued curiosity focus question (added in Orion round 3). What leaves: the draft, preview, final and degraded reply. The page:juniper fold (check and prompt).

Not covered: any text that does not run through a harness turn or the page fold. That includes outreach and Inner Sky text, day notes and letters, dream text, and retro commentary. Those can still say a former name as living.

## Risks / concerns

- Issue opened in round 3: issue #4738 (nothing runs the live floor check on a schedule).
- Issues opened in round 1: issue #4704 (former names outside harness turns and the page fold), issue #4705 (who may mint a rename rule, needs Juniper).

- Severity: medium. Concern: a page sentence that cites no rename record and says "[dog] was [old name]" is refused. Mitigation: the retry note names the exact form; 3 tries a night.
- Severity: medium. Concern: replies that name both as living dogs are counted, not fixed. Mitigation: issue #4670 tracks the count after deploy.
- Severity: low. Concern: a past-tense mention with no marker right before it ("[old name] was such a sweet boy") is rewritten to the current name. That is still true, since the records say it is the same dog.
- UNVERIFIED: live effect. Nothing is deployed. The acceptance for issue #4428 (a stored page:juniper newer than v17 that names one dog) needs the next nightly fold after deploy. This PR says `Refs #4428`, not `Fixes`: the issue closes only with that fold's evidence and a clean `python3 scripts/check_lived_name_check.py --days 1` (Orion r1 q12).
- UNVERIFIED: the governor rewrite on a live turn. Proof is a `harness_turn_trace` row with `lived_name_check.status = 'ran'`, read by `python3 scripts/check_lived_name_check.py`.
- Issues opened: issue #4670 (two-name sentences in replies). Issues closed: issue #4428 (on merge).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4671

Refs #4428

🤖 Generated with [Claude Code](https://claude.com/claude-code)
