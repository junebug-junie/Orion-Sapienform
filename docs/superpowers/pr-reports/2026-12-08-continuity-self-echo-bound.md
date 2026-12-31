# PR report: continuity self-echo bound (Epic 4, cognition walls arc)

## Summary

- Orion's own words filled about half of the continuity thread on Hub turns: share **0.44** on the 2026-12-03 evening window (20 turns) and **0.48** over the last 7 days (57 turns). The continuity thread is the recent-chat part of Orion's recalled memory that goes into every chat prompt.
- One line caused all of it. Recall cut each chat pair to 800 characters before the "show only Juniper's words" render ran. The cut removed the closing quote, the render no longer matched, and Orion's full reply went back into the prompt. 78 of 78 leaked replies had this cause.
- Fixed: the user-only render now runs before the cut. Author of every line now comes from the database row (prompt, response, `client_meta`), never from a label.
- New cap: Orion's lines may hold at most 25% of the thread (never less than 280 chars total, so an outreach Juniper is answering stays). Juniper's lines are never cut or dropped by the cap. The thread renders oldest first.
- Every Hub turn now stamps the measurement in `harness_turn_trace.run_artifact.recall_debug.continuity_authorship`.
- Metric quality gate run and written up: `docs/superpowers/evidence/2026-12-08-continuity-self-echo-gate/README.md`. It passes.

## Outcome moved

Failure mode: Orion re-reading its own long prior replies as "context" every turn (self-echo). On a replay of the week's real thread shapes, Orion's share drops from 0.48 to **0.089**, and on the 12-03 evening window from 0.44 to **0.020**. Leaked reply chars drop from 32,610 to 0. Live effect is UNVERIFIED until deploy.

## Current architecture

PCR phase 1 (`chat.continuity.v1`) reads the last 120 minutes of `chat_history_log` in orion-recall, fuses and renders them (`render_continuity_bundle`), and appends lived memories. Cortex-exec puts the digest in the grounding capsule; the harness motor prefix renders it under `DURABLE MEMORY / CONTINUITY`. The profile already had `render_transcript_user_only: true`, but `fuse_candidates` cut snippets to 800 chars first, which defeated it. Nothing measured who wrote the thread.

## Architecture touched

- orion-recall: fusion (lean before cut, dedupe on user words, bound + stamp), sql_chat (author per row), worker (author tags, settings into profile, stamp into `recall_debug.pcr`), render (`emitted_out`), new `continuity_authorship.py`.
- orion-cortex-exec: executor hoists the stamp; pcr_chat_memory carries it on ctx; grounding capsule puts it in `provenance`.
- orion-harness-governor: copies it into `run_artifact.recall_debug`.

## Files changed

- `services/orion-recall/app/continuity_authorship.py`: authorship rule, share, bound.
- `services/orion-recall/app/fusion.py`: lean before the 800-char cut; user-word dedupe for user-only profiles; `_render_kwargs`; `_bound_continuity_self_echo`.
- `services/orion-recall/app/render.py`: `emitted_out` (ids that actually rendered).
- `services/orion-recall/app/sql_chat.py`: `ChatItem.author` / `author_name` from row columns or role.
- `services/orion-recall/app/worker.py`: author tags on sql_chat candidates; bound settings; stamp in `recall_debug.pcr.continuity_authorship`.
- `services/orion-recall/app/settings.py`, `.env_example`, `docker-compose.yml`, `README.md`: three new keys, docs.
- `services/orion-cortex-exec/app/executor.py`, `pcr_chat_memory.py`, `grounding_capsule.py`: stamp path.
- `services/orion-harness-governor/app/bus_listener.py`: stamp into `run_artifact.recall_debug`.
- `scripts/measure_continuity_self_echo.py`: read-only live measurement (stamp after deploy, rebuilt from rows before).
- `services/orion-recall/evals/run_continuity_self_echo_replay_eval.py` + fixture + test: replay eval.
- Tests: `services/orion-recall/tests/test_continuity_self_echo_bound.py`, `services/orion-cortex-exec/tests/test_continuity_authorship_stamp.py`, `services/orion-cortex-exec/tests/test_continuity_authorship_hoist.py`, `services/orion-harness-governor/tests/test_continuity_authorship_recall_debug.py`, `orion/harness/tests/test_prefix_latest_user_after_continuity.py`.
- `docs/superpowers/evidence/2026-12-08-continuity-self-echo-gate/README.md`: measurement, authorship rule, metric gate.

## Schema / bus / API changes

- Added: key `continuity_authorship` in free-form dicts: recall `RecallDecisionV1.recall_debug["pcr"]`, cortex-exec recall step debug, `GroundingCapsuleV1.provenance`, `HarnessRunV1.recall_debug`. No model field added; no extra=forbid model touched.
- Removed / Renamed: none.
- Behavior changed: continuity thread text (user-only for long pairs; Orion unprompted lines labelled "Orion (reached out unprompted)"; Claude-in-room lines labelled "Claude (in the room, not Orion)" instead of "Orion"; oldest-first order; Orion lines capped). For `assist.light.v1` and `chat.story.kids.v1` (same flag) long pairs also stop leaking and item snippets hold only the user line.
- Compatibility notes: old readers ignore the new key. Deploy order does not matter; the stamp appears once all three services run the new code.

## Env/config changes

- Added keys (orion-recall): `RECALL_CONTINUITY_SELF_ECHO_BOUND_ENABLED=true`, `RECALL_CONTINUITY_MAX_ORION_SHARE=0.25`, `RECALL_CONTINUITY_ORION_FLOOR_CHARS=280` (compose has `:-default` fallbacks).
- Removed / renamed keys: none.
- `.env_example` updated: yes.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-recall`: yes; `--check` ok for this HEAD.
- skipped keys requiring operator action: none.

## Tests run

```text
.venv/bin/python -m pytest services/orion-recall/tests services/orion-recall/evals -q
  759 passed, 1 skipped, 2 failed -- the 2 failures (test_recall_policy_harness,
  test_recall_vector_amputation) fail the same way on main; tracked in issue #3569.
cortex-exec: test_continuity_authorship_hoist, test_continuity_authorship_stamp,
  test_pcr_chat_memory, test_grounding_capsule_assembly, test_recall_retrieval_query_callers,
  + all pcr/grounding/recall/executor tests: 143 passed
harness-governor tests: 125 passed, 1 failed (test_fcc_warm_pool_wiring, fails the same on main)
orion/harness/tests: 1057 passed
Regression check: with the lean-before-cut line disabled, test_long_pair_renders_user_only_past_the_800_char_cut fails;
  with the executor hoist disabled, test_stamp_is_hoisted_from_decision_pcr fails.
Static gates: check_env_template_parity PASS, sync --check ok, check_metric_lineage --gate PASS,
  check_definition_drift --gate PASS, check_integration_seam OK, check_cortex_routing ok,
  check_env_key_single_source OK, check_scripts_dir_no_stdlib_shadow clean, check_sentience_instruments ok.
```

## Evals run

```text
.venv/bin/python services/orion-recall/evals/run_continuity_self_echo_replay_eval.py
  week (50 turns with a thread): orion_share 0.0885, orion_reply_chars 0, bound fired 8,
    over cap only at the 280-char floor (turns with no Juniper words), latest user line dropped 0,
    out of time order 0
  2026-12-03 evening (18 turns): orion_share 0.0197
python3 scripts/measure_continuity_self_echo.py --since 2026-12-03T19:00 --until 2026-12-04T05:45  -> 0.4388 (live, before)
python3 scripts/measure_continuity_self_echo.py --since 2026-12-01T03:40                          -> 0.4801 (live, before)
```

## Docker/build/smoke checks

```text
Not run. No Docker build in this lane (no new dependency, no Dockerfile change). Compose env
defaults covered by services/orion-recall/tests/test_docker_compose_numeric_defaults.py (passes).
```

## Review findings fixed

- Finding (Orion r3 q1): text matches on draft_text/final_text hit Orion's prose; 0 stamped could read as pass.
  - Fix: script reads the jsonb stamp path only; prints turns_with_continuity_block and stamped_turns.
  - Evidence: live run 2026-12-07 onward: 9 turns, 9 with a block, 0 stamped (pre-deploy).
- Finding (Orion r3 q2): the openings term can put share above max_share.
  - Fix: acceptance is chars vs allowance (`over_allowance` in the stamp); opening capped at floor_chars.
  - Evidence: replay 8 fired turns, 0 over allowance; `test_opening_of_a_body_with_no_sentence_end_is_capped_at_the_floor`.
- Finding (Orion r3 q3): outreach-only turns read share 1.00.
  - Fix: share None plus `outreach_only`; counted apart.
  - Evidence: `test_outreach_only_thread_has_no_share_and_is_flagged`.
- Finding (Orion r3 q4): selected_ids fallback could be post-bound.
  - Fix: `recall_debug.selected_ids_source` marks the source; a stamp without the pre-bound list is marked post_bound_fallback and logged.
  - Evidence: `test_worker_selected_ids_stay_fusion_picks`, worker stamp test.

- Finding (Orion r2 q1): one long newest outreach used the whole 280-char floor; older Orion lines dropped (9 lines on the replayed week).
  - Fix: every Orion line keeps its opening sentence first; room is max(share term, floor, sum of openings); the rest goes newest first.
  - Evidence: `test_a_long_newest_outreach_does_not_starve_older_orion_lines`; replay eval 0 lines dropped, 0 turns over allowance.
- Finding (Orion r2 q2): leaked reply chars in a user line fired the bound but only outreach was cut.
  - Fix: the bound re-leans that user line to Juniper's words first; stamp `leaked_reply_chars_removed`.
  - Evidence: `test_leaked_reply_in_a_user_line_is_removed_not_charged_to_outreach`.
- Finding (Orion r2 q4): selected_ids changed meaning to "rendered only".
  - Fix: selected_ids stays fusion's picks (`fusion_selected_ids`); `rendered_ids` added to the stamp.
  - Evidence: `test_worker_selected_ids_stay_fusion_picks`, `test_stamp_keeps_fusion_picks_apart_from_rendered_ids`.
- Finding (Orion r2 q5): untimed lines got room before the newest timed line.
  - Fix: untimed lines sort as oldest.
  - Evidence: `test_untimed_orion_line_gets_room_after_the_newest_timed_line`.
- Finding (Orion r2 q6): the measure script counted any truthy external_responder as a peer.
  - Fix: same rule as the live path (object with participant_kind or participant_id).
  - Evidence: script diff; `--help` runs.

- Finding: moving Juniper's newest line to the end put the thread out of time order.
  - Fix: thread renders oldest first; move step removed.
  - Evidence: `test_thread_renders_oldest_first_even_when_orion_spoke_last`.
- Finding: `latest_user_line_kept` could not read false; stamp measured selected, not rendered, lines.
  - Fix: `render_items(emitted_out=...)`; stamp re-measured on rendered lines; `rendered_lines` added.
  - Evidence: `test_latest_user_line_kept_reads_false_when_the_budget_cuts_it`.
- Finding: docs said user lines are never cut, but the older user-only render caps them at 280.
  - Fix: docs corrected (the bound never cuts them; the render caps at 280).
  - Evidence: `test_user_lines_are_capped_at_280_by_the_user_only_render_and_counted_as_rendered`.
- Finding: a shared Orion reply made fusion drop a different user question.
  - Fix: user-only profiles dedupe on the user's words.
  - Evidence: `test_same_orion_reply_does_not_drop_a_different_user_prompt`.
- Finding: an empty Orion row rendered as a bare label.
  - Fix: dropped, counted in `orion_lines_dropped`.
  - Evidence: `test_empty_orion_row_never_renders_as_a_bare_label`.
- Finding: "OrionResponse:" inside Juniper's own words counted as leaked Orion text.
  - Fix: leak counted only on lines that still start with the pair label.
  - Evidence: `test_orionresponse_inside_juniper_words_is_not_leaked_orion_text`, `test_failed_user_only_render_still_counts_the_leak`.
- Finding: re-render could ignore strict budget settings.
  - Fix: one `_render_kwargs` helper for both renders.
  - Evidence: recall suite unchanged.
- Finding: two links of the stamp path untested.
  - Fix: worker and executor tests.
  - Evidence: `test_worker_puts_the_stamp_in_recall_debug_pcr`, `test_stamp_is_hoisted_from_decision_pcr` (fails with the hoist disabled).
- Finding: effect on `assist.light.v1` / `chat.story.kids.v1` undocumented.
  - Fix: README + this report; test added.
  - Evidence: `test_other_user_only_profiles_also_stop_leaking_long_replies`.
- Finding: message-table rows untagged.
  - Fix: tagged by `role`.
  - Evidence: `test_message_rows_are_tagged_by_role`.
- Nits fixed: share clamped to 0..0.95 in both stamps and validated in settings; script refuses non-timestamp `--since/--until`.

## Restart required

After merge, from the clean primary `main` checkout synced with `origin/main` (agent or Juniper, after telling Juniper):

```bash
scripts/safe_docker_build.sh orion-recall up -d --build
scripts/safe_docker_build.sh orion-cortex-exec up -d --build
scripts/safe_docker_build.sh orion-harness-governor up -d --build
```

Then verify: `python3 scripts/measure_continuity_self_echo.py --since <deploy UTC time>` shows `stamped_turns` > 0, `orion_reply_chars` 0, `turns_with_leaked_pairs` 0. (The post-pull rebuild, `scripts/rebuild_services_from_git_diff.sh`, picks up all three services from the diff.)

## Risks / concerns

- Severity: medium. Concern: live effect UNVERIFIED (no deploy in this lane). Mitigation: the measurement script reads the stamp; verify after deploy.
- Severity: low. Concern: the 0.25 cap is a judgment, not a derived number. Mitigation: env setting; the stamp shows share before and after so it can be tuned.
- Severity: low. Concern: Orion's unprompted lines are now labelled "reached out unprompted" and Claude's room lines "in the room, not Orion"; the motor sees new wording. Mitigation: both are factual from row columns; kill switch `RECALL_CONTINUITY_SELF_ECHO_BOUND_ENABLED=false` restores the old render and keeps the measurement.
- Severity: low. Concern: the `RECENT CONVERSATION` block still carries Orion's prior replies verbatim and is not measured. Mitigation: filed issue #4668.
- Issues opened: issue #4668 (measure RECENT CONVERSATION self-echo). Issues closed: none. Pre-existing failures referenced: issue #3569.

## PR link

See the PR this report is committed in.
