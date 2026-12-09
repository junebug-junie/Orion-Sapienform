# Belief lane: label Orion's earlier replies and cap their share (issue #4743)

## Why this exists

Orion's "Durable beliefs" memory block showed Orion's own old chat replies with no sign of who said them. When recall pulls an older chat turn because it names someone in the message, it cuts the turn to a short window around that name. The cut often removed both labels ("ExactUserText:" and "OrionResponse:"). On 2026-12-08, Orion's PR-review rounds carried 9,356 characters of chat text in this block with no author, and nothing limited how much of it was Orion's old prose. That invites Orion to echo its earlier phrasing as if it were fresh.

## The broader arc

The cognition-walls arc (docs/superpowers/specs/2026-12-04-cognition-walls-from-embodiment-chat-design.md), Epic 4 "Continuity anti-rot": keep Orion from feeding on its own prior prose. Epic 4 fixed the continuity thread (the recent-turns block). This finishes the same job for the belief block, which issue #4743 left open as a choice between two options.

## What came before

- PR #4679 (merged) built the continuity self-echo bound: each line's author comes from the chat row, and Orion's share is capped (25% of the thread, never below 280 chars, never below each reply's opening sentence). This PR reuses that exact rule.
- PR #4741 (merged) put the continuity stamp on every recall reply, took FalkorDB out of the continuity profile, and added the `belief_*` numbers to the measure script that found this problem.

## Related tickets

- issue #4743: the belief block still shows Orion's old replies, unlabeled and uncapped; option A strips them, option B keeps them labeled and capped. This PR is option B. Fixes #4743.

## What this changes

- Orion still sees what Orion said before about a topic ("what did I tell you about X"), but every reply now reads as Orion's own earlier words with a date: `ExactUserText: "..." Orion (earlier, 2026-11-30): "..."`. A peer AI's reply reads `Claude (in the room, not Orion, ...)`; an AI Town line reads `Orion (in AI Town, ...)`.
- When the window cuts a turn, each kept half keeps its label, with an ellipsis where it was cut.
- Orion's share of chat text in the block is capped with the continuity rule before the block's size cut. No reply is dropped; each keeps at least its opening sentence.
- Each belief recall writes a stamp (`belief_authorship.v1`) to the recall read log, `recall_telemetry.belief_authorship`, so the measure script can show the cap firing on live turns.

## What this does not do

- It does not remove Orion's past replies from the belief block (that was option A).
- It does not change the continuity thread.
- AI Town lines in their own `[ai-town] Name: ...` shape, and `rdf_chat` lines, are not re-parsed; they still count as unknown or as Orion's reply by default.
- The stamp does not ride the bus reply to cortex-exec or harness-governor; it lives in recall's own read log (only orion-recall deploys).
- Verified on the running system after the rebuild: see metric-gate item 4.

## Summary

- `fusion._window_with_labels` / `_window_pair`: the word window around a matched name re-attaches the label of each kept half; it splits prompt from reply at the exact prompt end (`meta.pair_user_chars`, set by the FalkorDB fetch and the entity injector); it keeps the matched name when it sits at the end of the row.
- New `app/belief_authorship.py`: parses each belief chat line, labels the reply by its real author (from `reply_author:*` tags built from `client_meta`), caps Orion's share with `continuity_authorship.orion_allowance` + `cut_bodies` (extracted from the continuity bound, not copied), and stamps the result.
- `continuity_authorship.py`: `response_author`, `reply_tags`, `reply_author_tags`, `item_reply_author`; the allowance math moved into `orion_allowance` / `cut_bodies` with identical behaviour (continuity tests unchanged and green).
- `worker.py`: stamp into `recall_debug.pcr.belief_authorship` and `recall_telemetry.belief_authorship` (boot DDL + additive migration); reply-author tags on FalkorDB, injected and sql_chat pair candidates.
- `scripts/measure_continuity_self_echo.py`: reads the new labels, joins the stamp by corr_id, prints `belief_stamped_turns`, `belief_turns_bound_fired`, `belief_turns_rendered_over_allowance`, before/after Orion chars, labels re-attached.

## Outcome moved

Unlabeled chat characters in the belief block (`belief_unknown_chars`), and Orion's uncapped reply share there. Before (live, since 2026-12-08 00:00 UTC): session_roundup 9,356 unknown chars over 36 turns with chat lines; Hub chat 613 unknown chars over 4 turns. Replay eval after: 0 unknown chars; whole-row replies cut from 17,703 to 1,611 Orion chars by the cap.

## Current architecture

Belief recall (`pcr_fuse_belief_candidates`) ranked concept-region, cards, RDF and FalkorDB chat turns, cut entity-injected turns to a word window that ignored labels, and rendered the full `ExactUserText/OrionResponse` pair with no cap and no author stamp.

## Architecture touched

orion-recall only: `app/fusion.py`, `app/belief_authorship.py` (new), `app/continuity_authorship.py`, `app/worker.py`, `app/sql_chat.py`, `app/storage/falkor_chat_adapter.py`, `app/snippet_dedupe.py`; recall_telemetry table (one nullable jsonb column); measure script.

## Files changed

- `services/orion-recall/app/belief_authorship.py`: new; parse, label, cap, stamp.
- `services/orion-recall/app/fusion.py`: label-keeping window; belief bound in both belief paths; stamp re-checked on rendered lines.
- `services/orion-recall/app/continuity_authorship.py`: reply-author helpers; allowance extracted into `orion_allowance` / `cut_bodies`.
- `services/orion-recall/app/worker.py`: reply tags and `pair_user_chars` on injected turns and sql_chat pairs; stamp into recall_debug and recall_telemetry.
- `services/orion-recall/app/sql_chat.py`: `ChatItem.reply_author`.
- `services/orion-recall/app/storage/falkor_chat_adapter.py`: reply tags, `pair_user_chars`.
- `services/orion-recall/app/snippet_dedupe.py`: render dedupe also reads the new Orion label.
- `services/orion-recall/sql/recall_telemetry.sql`, `services/orion-sql-db/manual_migration_recall_telemetry_belief_authorship_v1.sql`: new column.
- `scripts/measure_continuity_self_echo.py`: new labels, stamp join, new numbers.
- `services/orion-recall/tests/test_belief_self_echo_bound.py`: new regression tests (real-shaped falkor_chat line cut mid-label).
- `services/orion-recall/evals/run_belief_self_echo_replay_eval.py` + fixture + pytest wrapper: replay on live row lengths.
- `services/orion-recall/tests/test_falkor_chat_adapter.py`, `test_recall_telemetry_persist.py`, `test_continuity_stamp_bus_reply.py`: expectations for the new tag, meta, column and query.
- `.github/workflows/lived-memory-recall-tests.yml`: runs the belief tests and eval on recall changes.
- `services/orion-recall/README.md`: section on the belief labels and bound.

## Schema / bus / API changes

- Added: `recall_telemetry.belief_authorship jsonb` (nullable); `recall_debug.pcr.belief_authorship`; candidate tags `reply_author:*`, `reply_author_name:*`; candidate `meta.pair_user_chars`.
- Removed: none.
- Renamed: none.
- Behavior changed: belief digest chat lines are re-labelled and capped (see above). Shorter capped lines can let more chat lines fit the belief word budget than before.
- Compatibility notes: no bus schema change. The insert writes the new column only once boot DDL or the migration has added it.

## Env/config changes

- Added keys: `RECALL_BELIEF_SELF_ECHO_BOUND_ENABLED=true`, `RECALL_BELIEF_MAX_ORION_SHARE=0.25`, `RECALL_BELIEF_ORION_FLOOR_CHARS=280` (orion-recall; settings.py, .env_example, docker-compose.yml; Orion r1 q7).
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes (orion-recall)
- local `.env` synced: yes, `sync_local_env_from_example.py --all-keys orion-recall`, then `--check`
- skipped keys requiring operator action: none

## Metric quality gate (belief_authorship.v1 stamp)

1. Provenance: `belief_authorship.apply_belief_bound` + `fusion._stamp_rendered` on the items render actually emitted; author of each half from the row's `client_meta` (`continuity_authorship.response_author`), never from position.
2. Independence: same allowance rule as the continuity stamp, but a different line set (belief digest vs continuity thread; the belief profile has `sql_chat_top_k: 0`, so the lines rarely overlap). It is not a new signal fed to any model; it is an audit of what the prompt held.
3. Theory anchor: self-echo (Epic 4 of the cognition-walls design): a model re-reading its own unattributed prose in context repeats it; attribution plus a share cap is the same intervention PR #4679 measured on continuity.
4. Live data: before numbers above come from real `harness_turn_trace` rows. The stamp's rest state is `bound_fired: false` with `unknown_chars: 0` (a digest whose Orion text is within its room), which the replay eval reaches on the injected pass. Live since the 04:03Z deploy (read-only query of `recall_telemetry.belief_authorship`, 2026-12-09 08:11Z): 30 stamps, all on `chat.belief.open_loop.v1`; `unknown_chars` 0; `bound_fired` in 26 of 30; Orion chat chars 16,310 before the cap and 3,670 after, against 4,093 user chars; `orion_share` mean 0.472, p50 0.4985, max 0.619 (23 stamps with user words). The 280-char floor decided all 26 fired caps: the 25% share never binds, because the median digest holds 164 user chars (share room 54 chars). Orion's own read at 29 stamps gave the same picture (PR #4786, round 3).
5. Existing mechanism: reuses `continuity_authorship` (no duplicate rule) and recall's existing read log.
6. Reversibility: `RECALL_BELIEF_SELF_ECHO_BOUND_ENABLED=false` turns the cap off (labels stay). The column is nullable; drop it only after recall runs code without it (order in the migration file).

## Tests run

```text
cd services/orion-recall && PYTHONPATH=.:<worktree> .venv/bin/python -m pytest -q -p no:cacheprovider tests evals
  -> all pass except 2 that fail the same way on main (test_recall_policy_harness::test_process_recall_diagnostic_contains_gating_suppression_and_selection,
     test_recall_vector_amputation::test_worker_and_recall_v2_import_without_vector_adapter)
focused: tests/test_belief_self_echo_bound.py tests/test_pcr_purposeful_entity_injection.py tests/test_pcr_belief.py
  tests/test_continuity_self_echo_bound.py tests/test_continuity_stamp_bus_reply.py tests/test_falkor_chat_adapter.py
  tests/test_recall_telemetry_persist.py evals/test_belief_self_echo_replay_eval.py -> 104 passed
python3 scripts/check_migration_required_by.py -> OK
python3 scripts/apply_post_pull_migrations.py --dry-run <migration> -> would apply (single transaction, lock_timeout=10s)
```

## Evals run

```text
python3 services/orion-recall/evals/run_belief_self_echo_replay_eval.py   (56 live row shapes, 2026-12-01..07)
  injected pass: 32 chat lines rendered, unknown_chars 0, labels re-attached 23, over_allowance 0
  recency pass:  bound fired 12/14 groups, Orion chars 17,703 -> 1,611, unknown_chars 0
python3 scripts/measure_continuity_self_echo.py --since 2026-12-08T00:00 [--workflow 'session_roundup%']   (live, before deploy)
  chat: belief_unknown_chars 613, belief_orion_reply_chars 617, belief_user_chars 443
  session_roundup: belief_unknown_chars 9,356, belief_orion_reply_chars 1,514, belief_user_chars 3,750
  belief_stamp_column: unavailable (migration not applied yet)
```

## Docker/build/smoke checks

```text
Not run: no Dockerfile, requirements or compose change. The service image needs a rebuild to pick up the code.
```

## Review findings fixed

- Finding: a peer reply from sql_chat pairs would be labelled as Orion's (no reply-author tag there).
  - Fix: `ChatItem.reply_author` + `reply_tags` on sql_chat pair candidates.
  - Evidence: `test_prompted_peer_reply_from_sql_chat_tags_is_not_orions`.
- Finding: an AI Town reply would be labelled "Orion (earlier)" and the NPC prompt counted as Juniper's words.
  - Fix: `Orion (in AI Town, ...)` label, counted as npc on both halves.
  - Evidence: `test_ai_town_row_is_not_labelled_as_orions_chat_reply`.
- Finding: shrinking the window for a re-attached label could drop a name at the end of the row.
  - Fix: the window shifts its start instead when the matched word would fall out.
  - Evidence: `test_window_keeps_a_name_at_the_very_end_of_the_row`.
- Finding: a prompt containing the word "OrionResponse:" was split at the wrong place.
  - Fix: exact prompt end from `meta.pair_user_chars`; fallback to the first quote-anchored label; parser regexes anchored.
  - Evidence: `test_prompt_quoting_the_reply_label_is_split_at_the_real_boundary`.
- Finding: `over_allowance` is 0 by construction; render's budget cut could leave the rendered block Orion-heavy unseen.
  - Fix: `rendered_allowance_chars` / `rendered_over_allowance` re-checked on rendered lines; measure script reports `belief_turns_rendered_over_allowance`.
  - Evidence: `test_stamp_rechecks_allowance_on_rendered_lines`.
- Finding: README promised ~0 unknown chars for every line shape; metric gate not recorded.
  - Fix: README scoped to FalkorDB pair lines; gate written above.

## Orion review round 1 (fixed)

- q1, numbers covered only two workflows: the measure script now accepts `--workflow '%'` and prints `belief_by_workflow` (per workflow family). 2026-12-08 UTC, all workflows: 12,561 unlabelled body chars over 52 turns in 9 families (session_roundup 8,703, endogenous_outreach 985, world_pulse_read 790, chat 613, reminiscence 607, curiosity_* 863).
- q2, cost of the cap on real text: new read-only `evals/run_belief_self_echo_live_replay.py` replays 163 real belief recalls of 2026-12-08. Window path: Orion chars 32,242 -> 30,916, cap fired in 23 calls. Whole-row path: the cap fired in 151 calls and cut 436 replies to their opening; the rendered digest went from 24 chat lines to 374, Orion chars from 8,876 to 36,907, Juniper chars from 2,806 to 20,191 (without the cap, long rows overflow the 128-word budget and the rest of the block is dropped). Cut sentences do include decisions ("Buy the Cursor.", "I'll take that.").
- q3, rdf_chat reply defaulted to Orion: an untagged reply now reads `Reply (author unknown, <date>)` and counts as unknown. rdf_chat appeared in 0 of 1,079 belief recalls in 3 days (RECALL_FALKOR_IN_CHAT=true).
- q4, two measurements on different line sets: the script's belief lines now use the same sources as the stamp. Acceptance number: the stamp's `unknown_chars` (exact boundary); the text count is a cross-check.
- q5, exact boundary lost after the window: the boundary now rides on the item as a `pair_user_chars:N` tag, recomputed by the window and by the relabel, and the split uses it. Multi-line prompt that pastes `x" OrionResponse: "y` tested end to end; the replay eval now sets `pair_user_chars`, adds peer replies (every 5th row) and pasted-label prompts (every 4th row).
- q6, empty shells: a cut reply always keeps words (`_never_bare`); a row with no words in either half is counted (`empty_chat_lines`) and `chat_lines_not_rendered` is stamped.
- q7, knob existed nowhere: RECALL_BELIEF_* settings, wired like the continuity bound.
- q8, insert before migration / rollback: the insert writes the column only after the boot check confirms it (boot DDL adds it). Dropping the column under running code fails every recall_telemetry insert until restart, and a restart re-adds it; the migration file now states the rollback order.

## Restart required

```bash
# Deploy list: orion-recall (rebuild). The post-pull rebuild applies the migration first
# (additive, allowlisted). By hand, from clean primary main after merge:
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < services/orion-sql-db/manual_migration_recall_telemetry_belief_authorship_v1.sql
scripts/safe_docker_build.sh orion-recall up -d --build
# Verify:
python3 scripts/measure_continuity_self_echo.py --since <deploy UTC> --workflow 'session_roundup%'
```

## Risks / concerns

- Severity: low. Concern: the belief block's chat lines get slightly longer per kept half (labels and dates) and shorter where the cap cuts; more chat lines may fit the word budget than before. Mitigation: replay eval; profile kill switch for the cap.
- Severity: low. Concern: a reply that itself quotes `" OrionResponse:` on the recency path (no `pair_user_chars` after fusion) can still be split at the first quote-anchored label. Mitigation: injected turns use the exact boundary; recency rows render whole pairs where the first anchored label is the real one unless the prompt quotes a digest.
- Severity: low. Concern: the live path was unproven before deploy; it is now read live (metric-gate item 4). Mitigation: `belief_stamp_column`, `belief_stamped_turns` and `belief_unknown_chars` in the measure script.
- Issues opened: none. Issues closed: issue #4743 (on merge).

## PR link

(filled in after `gh pr create`)
