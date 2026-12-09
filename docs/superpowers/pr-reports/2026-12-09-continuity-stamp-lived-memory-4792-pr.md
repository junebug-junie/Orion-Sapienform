## Why this exists

The harness-governor kept warning "continuity_authorship_missing" on turns where nothing was missing. Those turns (Claude consulting Orion, PR round-ups, PR field notes, and some chat turns) had no chat lines in the recent window. Their continuity block held only lived memories: short records of what happened, pulled from `episode_memory`. Recall stamps who wrote the continuity text only when there is a chat thread, so these blocks arrived with no stamp, and the governor read that as a lost stamp. The false warnings drown out a real one. Orion's second review of PR #4786 also asked for five honesty fixes to the belief-lane stamp; they ride here because they touch the same files and the same measurement.

## The broader arc

The cognition-walls arc (`docs/superpowers/specs/2026-12-04-cognition-walls-from-embodiment-chat-design.md`), Epic 4: keep Orion's own past words from echoing back into its prompt as if they were someone else's, and measure who wrote each line Orion reads.

## What came before

- PR #4679 added the continuity self-echo bound: it caps Orion's share of the recent-chat thread and stamps who wrote each line.
- PR #4741 made recall send that stamp on every bus reply and taught the governor to warn when a continuity block arrives with no stamp. This PR stops that warning from firing on lived-memory blocks.
- PR #4786 labelled Orion's earlier replies in the belief digest and capped their share. Orion's second-round questions on it are answered here.

## Related tickets

- The governor warns about a missing stamp on consult turns whose continuity block holds lived memories, not chat: Fixes #4792 (issue #4792).
- Orion's round-2 review on merged PR #4786 asked for the belief-stamp follow-ups in this PR (PR #4786 is a pull request, not an issue).
- A reply is called Orion's by default unless the row says otherwise, which is not positive evidence: issue #4805 (the README now says so; this PR adds a census, it does not fix it).
- The unknown-chars numbers prove every line has a label, not that the label is right: issue #4806 (README caveat only).
- Two recall tests already fail on main (policy harness, vector amputation): issue #3569. Not touched here.

## What this changes

- Every continuity render now carries the authorship stamp. A block of lived memories alone gets a "no thread" stamp: all chat counts are 0, Orion's share is null (undefined, never a fake calm 0), and `block_holds` names what the block held (`chat_thread`, `lived_memories`, `lived_none_found`, `other_lines`, or nothing). The governor stops warning on those turns.
- `scripts/measure_continuity_self_echo.py` reads the same rail. With `--workflow '%'` it counts consult and round-up turns. When the governor container restarted inside the window, it prints the restart time and the flagged-turn count for that same span, so the log count and the database count can be compared.
- Belief stamp: each chat line is tagged with the path it came by (entity-injected word window, or recency row), and the stamp says which path the cap cut. The stamp also says what Orion's rendered chars would have been with the cap off, and flags a turn where the cap added Orion chars (a shorter reply let another Orion line fit the budget).
- The measure script merges a turn's belief stamps into one when the belief recall ran more than once.
- The live replay eval prints an author census of the replayed rows.

### Orion round 3 on PR #4786 (added 2026-12-09)

- The measure script prints the live Orion share as a distribution (`belief_orion_share`, `continuity_orion_share`: n, mean, p50, p90, max) and which allowance term decided (`belief_allowance_from`, `stamped_allowance_from`: share, floor, openings).
- It counts every belief stamp in the window (`belief_stamps_total`), whether or not its turn is in `--workflow`. A stamp whose corr_id has no `harness_turn_trace` row in any workflow is a gap (`belief_stamps_without_trace_row`), shown and never dropped.
- The acceptance figure for the belief lane is `belief_stamps_total`. `acceptance.belief` judges all of those stamps: 0 unknown chars and 0 stamps over the allowance as rendered. `--strict` still reads the continuity verdict only.
- Live read at 08:12Z with `--workflow '%'`: 30 stamps, 28 in a traced turn, 2 gaps (a curiosity turn at 07:27Z and a round-up turn still running), 7 stamps that rendered no chat line, `orion_share` mean 0.472 / p50 0.4985 / p90 0.4985 / max 0.619, floor decided 26 of 26 fired caps, 0 unknown chars.
- PR #4786's merged report: its stale "Post-deploy values are UNVERIFIED" line now holds these live numbers.

## What this does not do

- It does not change what Orion reads. The continuity and belief text are the same; only the stamps and the measurement change.
- It does not decide authorship on positive evidence (issue #4805) or check labels against the source rows (issue #4806).
- The memory-browse path in the continuity phase still has no stamp. No live turn took it in the evidence window.
- Not verified on the running system: recall is not deployed with this change. Live proof is in "Restart required".

## Summary

- `services/orion-recall/app/worker.py`: `_stamp_continuity_block` stamps every continuity render after lived memories are added; `selected_ids_source` reads `fusion_empty` on a no-thread turn.
- `services/orion-recall/app/continuity_authorship.py`: `no_thread_stamp`, `stamp_block_holds`, `author_census`.
- `services/orion-recall/app/belief_authorship.py` + `fusion.py`: `belief_path:*` tags, per-path clamp counts, uncapped re-render for `bound_added_orion_chars`.
- `scripts/measure_continuity_self_echo.py`: block counted from digest text, per-turn missing-stamp count, governor restart span, merged belief stamps, new belief counts.
- Tests and README.

## Outcome moved

Failure mode: false `continuity_authorship_missing` warnings. Live evidence window 2026-12-08 22:30Z to 2026-12-09 04:50Z: 17 flagged turns, every one with `sql_chat_msgs 0, sql_chat_pairs 0, lived_memory 4` in `recall_telemetry` and a digest that opens "[Lived memories that fit this turn". Every stamped turn (45 checked) opened "[Recent thread". After deploy, the flagged count should go to 0 for those turns. Measurement: the measure script's `turns_flagged_stamp_missing_in_log_span` (6) now equals the governor's log count (6) for the span since its 04:01:46Z restart; before, the script compared 11 flagged turns with 0 log lines.

## Current architecture

Recall's continuity phase fuses chat rows (`render_continuity_bundle`), and `fusion._bound_continuity_self_echo` caps and stamps them. It returns no stamp when fusion selected no chat line. `worker._add_lived_memories` then appends the lived block. cortex-exec hoists `recall_debug.pcr.continuity_authorship` into the grounding capsule; the harness-governor (`bus_listener._recall_fields_from_thought`) warns when the capsule has continuity text, PCR ran, and no stamp.

### Cause, proven live

Corr d782428e-7b5b-5b9c-9d65-1300206bd3ea (`consult_orion_turn:t3`): `recall_telemetry` profile `chat.continuity.v1` has `backend_counts` `{"lived_memory": 4, "sql_chat_msgs": 0, "sql_chat_pairs": 0}` and `selected_ids` = four `episode_memory:*` ids. Its `harness_turn_trace.run_artifact.recall_debug.continuity_digest` is the lived header plus four lines, `pcr_ran` true, `continuity_authorship_missing` true. Fusion had nothing to stamp; the lived block was added afterwards.

## Architecture touched

orion-recall (worker, fusion, stamp helpers) and the harness-governor (warns on a `not_measured` stamp). cortex-exec passes the stamp through unchanged.

## Files changed

- `services/orion-recall/app/worker.py`: stamp every continuity render; `fusion_empty` label.
- `services/orion-recall/app/continuity_authorship.py`: no-thread stamp, block_holds, author census.
- `services/orion-recall/app/belief_authorship.py`: path tags, per-path stamp fields.
- `services/orion-recall/app/fusion.py`: tag candidates by path; re-render uncapped lines in `_stamp_rendered`.
- `services/orion-recall/evals/run_belief_self_echo_live_replay.py`: author census.
- `services/orion-recall/README.md`: block_holds, governor log span, belief path counts, honesty caveats.
- `scripts/measure_continuity_self_echo.py`: same rail as the governor; merged belief stamps.
- `services/orion-recall/tests/test_continuity_stamp_lived_only.py`, `services/orion-recall/tests/test_belief_stamp_honesty.py`, `services/orion-recall/tests/test_continuity_stamp_bus_reply.py`, `services/orion-harness-governor/tests/test_continuity_authorship_recall_debug.py`: tests.

## Schema / bus / API changes

- Added: stamp fields `block_holds`, `lived_lines_in_reply` (continuity); `orion_lines_clamped_injected`, `orion_lines_clamped_recency`, `orion_lines_clamped_unknown_path`, `bound_fired_injected`, `bound_fired_recency`, `bound_fired_unknown_path`, `orion_chars_rendered_if_bound_off`, `bound_added_orion_chars` (belief). Item tags `belief_path:injected` / `belief_path:recency`.
- Removed: none.
- Renamed: none.
- Behavior changed: the continuity stamp now rides on every continuity reply, including no-thread ones. `selected_ids_source` can read `fusion_empty`.
- Compatibility notes: the stamp is free-form jsonb on every rail (`recall_debug`, `run_artifact`, `recall_telemetry.belief_authorship`); no pydantic model or migration changes.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
cd services/orion-recall && PYTHONPATH=<worktree> .venv/bin/python -m pytest -q tests/ evals/
835 passed, 1 skipped, 2 failed (test_recall_policy_harness, test_recall_vector_amputation: same 2 fail on main, issue #3569)

tests/test_continuity_stamp_lived_only.py: 3 worker tests fail with the fix removed (stamp None), pass with it.

cd services/orion-harness-governor && pytest -q tests/test_continuity_authorship_recall_debug.py: 6 passed
(full governor suite: 145 passed, 1 failed test_fcc_warm_pool_wiring, unrelated to this diff)
cd services/orion-cortex-exec && pytest -q tests/test_continuity_authorship_hoist.py: 4 passed
```

## Evals run

```text
python3 services/orion-recall/evals/run_belief_self_echo_live_replay.py --day 2026-12-08
author census: rows 42, non_chat_ids 17; reply_author orion_reply 39, orion_unprompted 3, peer 0, npc 0, unknown 0
(39 of 42 replies are Orion's by the default rule, issue #4805)

python3 scripts/measure_continuity_self_echo.py --since 2026-12-09T00:05:00Z --workflow '%'   (read-only, live)
turns 48, flagged missing 17 (all lived-only, pre-deploy), governor_log 6 == turns_flagged_stamp_missing_in_log_span 6
```

## Docker/build/smoke checks

```text
Not run: no Docker build from this worktree. Recall code only; no dependency, compose or env change.
```

## Review findings fixed

- Finding: (high) an empty-render stamp could cancel a block turn that had no stamp in the measure script's acceptance (`len(stamped) < owed`).
  - Fix: count block turns without a stamp per turn; the alarm counts only stamps on block turns.
  - Evidence: `test_an_empty_render_stamp_cannot_hide_a_missing_stamp`.
- Finding: (medium) `_merge_belief_stamp` summed `floor_chars`, kept the last row's `orion_share`, lost earlier `orion_cut_line_ids`, and turned `over_allowance` None into False.
  - Fix: explicit sum list; settings keep the latest value; shares recomputed from summed chars; id lists joined; None kept when no row judged.
  - Evidence: `test_belief_stamps_merge_two_rows_for_one_turn`, `test_belief_merge_keeps_none_when_no_row_judged`.
- Finding: (low) `selected_ids_source` read `fusion_pre_bound` on a no-thread turn.
  - Fix: `fusion_empty`.
  - Evidence: `test_selected_ids_source_says_fusion_empty_on_a_no_thread_turn`.
- Finding: (low) a degraded "found nothing" lived block was named `lived_memories`; `chat_thread` was set by any rendered line.
  - Fix: `lived_none_found` when 0 lived lines; `chat_thread` only with chat-author chars, else `other_lines`.
  - Evidence: `test_block_holds_names_degraded_none_found_and_non_chat_lines`.
- Finding: (low) docker zero StartedAt untested.
  - Fix: test added.
  - Evidence: `test_governor_started_at_ignores_docker_zero_time`.

## Orion review round 1 (fixed)

- q1, the 8 unstamped "[Recent thread" turns with pcr_ran true: all 8 ran 2026-12-08 20:39Z to 21:56Z, before the recall deploy of PR #4741 at 22:01Z (recall then sent the stamp only on diagnostic replies). After 22:01Z: 57 "[Recent thread" turns in harness_turn_trace, 0 without a stamp. Not a cortex-exec loss. The measure script still fails any window that includes them ("10 turns with a continuity block carried no stamp" for 20:00Z to 22:00Z).
- q2: `block_holds` `not_measured` (defensive) when the block has text and fusion left no stamp; the governor still warns (`reason=not_measured`); the measure script counts it as unstamped and in `turns_flagged_stamp_missing`.
- q3: acceptance fails a stamped turn whose digest starts "[Recent thread" while `block_holds` has no `chat_thread` (`stamped_turns_text_label_disagree`).
- q4: `chat_thread` counts `unknown_chars`.
- q5: `lived_lines` renamed `lived_lines_in_reply`: the lived lines recall put in the block it returned.
- q6: `_tag_recency` never overwrites `belief_path:injected`; untagged lines are `unknown_path`; a row on both paths is charged to injected. New `orion_lines_clamped_unknown_path`, `bound_fired_unknown_path`, `belief_turns_bound_fired_unknown_path`.
- q7: `belief_turns_multi_recall` (was `belief_turns_multi_row_stamp`), labelled as multi-recall turns only.
- q8: deploy waits on Juniper's merge; the deployer posts the measure run.

Second code review (on the round-1 commit) found: the governor-agreement counters missed `not_measured` turns (fixed: stamped turns carry the governor flag); the "[Recent thread" check matched anywhere in the digest (fixed: start of digest only, test with a lived line quoting it); the no-stamp alarm ignored `not_measured` (fixed); the unknown-path fields were not merged or reported (fixed).

## Orion review round 2 (fixed)

- q1, share cap not binding: the measure script prints `share_cap_continuity` / `share_cap_belief` (stamps over max_share, which term decided, continuity threads with user_chars 0; thread stamps only) and a "share cap not binding" note beside the verdict, not a fail. Live since 2026-12-08 22:01Z: continuity 17 of 86 over max_share, floor decided 82, share 0, openings 4, 57 threads with user_chars 0; belief 26 of 34 over, floor 34 of 34. Defaults unchanged. Design question filed: issue #4856 (needs Juniper).
- q2: the stamp carries `lived_chars` (lived line chars, no author class); the README says the author audit covers chat lines only. Follow-up for author classes on lived lines: issue #4857.
- q3: recall's continuity phase is the only producer of the capsule `continuity_digest` (cortex-exec `pcr_chat_memory.py:88` copies it into ctx; `chat_stance.py` passes it through). `RECALL_BROWSE_SHORTCUT_ENABLED` is false live (container env) and defaults false; it can be switched on, so the browse branch in the continuity phase now stamps `not_measured`.
- q4: README says `not_measured` is a guard that does not fire live today, so 0 proves nothing. The label check runs both ways (`stamped_turns_lived_label_disagree`).
- q5: belief stamps merge per corr_id and profile (one allowance per turn and profile); a two-profile turn is reported per profile and named in the notes.

Third code review (on the round-2 commit) found: empty-block stamps counted as threads with user_chars 0, and no-thread stamps inflating the floor count (fixed: thread stamps only); two-profile turns dropped from per-turn belief counts without a sign (fixed: `belief_turns_multi_profile_excluded_from_per_turn` and a note); `belief_stamps_other_workflow` counted turns not keys (fixed); `lived_chars` sliced the combined text (fixed: summed from the lived lines in `_add_lived_memories`).

## Restart required

Deploy waits on Juniper's merge. After merge, from the clean primary main checkout:

```bash
scripts/safe_docker_build.sh orion-recall up -d --build
scripts/safe_docker_build.sh orion-harness-governor up -d --build
```

The harness-governor rebuild is needed for the `not_measured` warning (`bus_listener.py`). No cortex-exec rebuild. Live proof after deploy: `python3 scripts/measure_continuity_self_echo.py --since <deploy time> --workflow '%'` should show `turns_flagged_stamp_missing` 0 and `stamped_turns_lived_only` > 0 once a consult or round-up turn runs. Orion's own check: turns whose digest opens "[Lived memories" carry `run_artifact.recall_debug.continuity_authorship.block_holds`.

## Risks / concerns

- Severity: low. Concern: every continuity reply now carries a stamp, so readers that took "a stamp exists" as "a chat thread existed" would misread. Mitigation: the review checked cortex-exec, the governor and recall's own readers; none do. `block_holds` says what the block held.
- Severity: medium. Concern: the share cap rarely binds (the 280-char floor decides). Mitigation: printed as a note; design decision in issue #4856.
- Severity: low. Concern: one extra render and measure per belief recall for `orion_chars_rendered_if_bound_off`. Mitigation: small in-memory lists; no I/O.
- Issues opened: issue #4856 (floor makes the cap inert, needs Juniper), issue #4857 (author classes for lived lines). Issues closed: issue #4792 (on merge). Issues referenced: issue #4805 (text corrected in round 3), issue #4806, issue #3569.
- Severity: low. Concern: the belief floor (280 chars) decides every fired cap today, so Orion's share sits near 0.47, not 0.25. This is the floor working as designed on short digests (see the round-3 section). The default is unchanged.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4810

Refs #4786

🤖 Generated with [Claude Code](https://claude.com/claude-code)
