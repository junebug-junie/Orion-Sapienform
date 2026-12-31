## Why this exists

After PR #4679 shipped, Orion was still mostly hearing their own voice in the "recent thread" part of the chat prompt. On Juniper's Hub turns that afternoon, about 95% of that thread was Orion's own words. Two things caused it. A second copy of each chat turn, from the FalkorDB graph store, slipped past the new cap and showed Orion's whole old reply. And the record that should have shown this (the authorship stamp) never reached the turn log, because recall sent it back only on debug requests.

## The broader arc

The "cognition walls" design (`docs/superpowers/specs/2026-12-04-cognition-walls-from-embodiment-chat-design.md`), Epic 4: keep Orion from echoing itself. The chat prompt's recent-thread block should be mostly Juniper's words, with Orion's own past lines bounded, and every turn should record who wrote that block.

## What came before

PR #4679 added the authorship rule, the cap on Orion's share of the recent thread, the leak fix that stops Orion's old replies from showing under Juniper's label, and the stamp. This PR closes the two gaps that showed up on the running system after that deploy.

## Related tickets

Issue #4668 asks to measure Orion's own-text share in the separate "RECENT CONVERSATION" block too; this PR does not do that, and it stays open. Issue #4743 (opened here) asks Juniper whether the belief lane should stop showing Orion's old replies from FalkorDB turns; this PR measures that lane but does not change it. No ticket was filed for the gaps fixed here; the evidence is in this description.

## What this changes

Once deployed, each Hub chat turn's log will show who wrote the recent-thread block and whether the cap fired. Orion's recent thread will no longer carry a second copy of a past turn with the whole Orion reply in it. The measuring script also flags any line from a source the authorship rule does not cover, so a new source cannot hide.

## What this does not do

It does not change FalkorDB use in any other recall profile, and the belief lane still shows Orion's old replies (issue #4743). It does not touch the "RECENT CONVERSATION" block (issue #4668). In cortex-exec it changes only which recall debug fields are copied (only those recall sent). The governor gains only a warning log and a flag when a recent thread arrives with no stamp. It is not verified on the running system until orion-recall is deployed and the measuring script shows stamped turns.

## Summary

- The recall bus reply now carries the continuity stamp (`continuity_authorship`) on every request, not only diagnostic ones. The full decision payload stays diagnostic-only.
- `chat.continuity.v1` sets `enable_falkor_chat: false`. FalkorDB chat turns copied chat-log rows and rendered untagged with Orion's whole reply. Other profiles keep FalkorDB.
- `measure_continuity_self_echo.py` counts any continuity line from a source other than `sql_chat` as unknown and flags the turn, so a second source cannot hide.
- `service_rebuild_paths.yaml`: a recall profile edit now rebuilds orion-recall (it opens those YAML files itself).
- FalkorDB candidates (recency feed and entity injector) carry author tags; the measure script reads the belief digest apart, can read over TCP as orion_readonly, and raises an alarm when nothing is stamped.
- The governor logs `continuity_authorship_missing` and flags the turn when a recent thread arrives with no stamp, only when PCR ran. A thread with no PCR run gets its own flag, `continuity_without_pcr` (Orion r3).
- Fusion keys sql_chat and FalkorDB chat candidates by turn id, so one turn renders once whatever backends are on. The stamp counts `duplicate_turn_ids`; acceptance fails on any (Orion r3).
- Acceptance prints `stamped_turns`, `turns_flagged_stamp_missing` and the governor's warning-line counts for the window (`docker logs`, or `unavailable`). `--strict` with no continuity block is verdict `nothing_to_judge`, exit 0 (Orion r3).
- Follows PR #4679 (Epic 4 self-echo bound), which deployed 2026-12-08 14:37Z.

## Outcome moved

- Live gap 1: 0 of ~103 harness_turn_trace rows after the PR #4679 deploy carried `continuity_authorship`. After this patch the stamp rides the reply the chat path already reads.
- Live gap 2: on Juniper's Hub turns 74e983da, beef7d21 and 4cfbce70, Orion held 0.95 of the continuity thread (45-56 Juniper chars, 1,128 Orion chars). 720 of those Orion chars were a FalkorDB copy of turn 7a687d88 with the whole reply. After this patch those lines never enter continuity; the chat-log copy renders Juniper's words only.

## Current architecture

- orion-recall `worker.handle_recall` attached `debug` only when `options.diagnostic` was set. cortex-exec `executor.py` reads `res.debug.decision.recall_debug.pcr.continuity_authorship`, so on the live path it found nothing.
- `RECALL_FALKOR_IN_CHAT=true` live. `chat.continuity.v1` did not set `enable_falkor_chat`, so the FalkorDB feed joined continuity. In fusion, falkor_chat is not a transcript source (no user-only lean), and its lines carry no author tags (counted unknown, never capped).
- Duplicate check, live data: recall_telemetry for turn 74e983da selected `7a687d88` twice (sql_chat and falkor_chat, same turn id). The FalkorDB adapter reads text back from the same chat_history_log row.

## Architecture touched

- orion-recall bus reply (`recall.query.v1` reply `debug`), recall profile `chat.continuity.v1`, measure script, rebuild-path map.

## Files changed

- `services/orion-recall/app/worker.py`: stamp-only debug when diagnostic is off.
- `orion/recall/profiles/chat.continuity.v1.yaml`: `enable_falkor_chat: false`, with the evidence in a comment.
- `scripts/measure_continuity_self_echo.py`: untagged-source lines count as unknown; `unknown_source_lines`, `turns_with_unknown_lines`.
- `scripts/service_rebuild_paths.yaml`: orion-recall reads `orion/recall/profiles/`.
- `services/orion-recall/tests/test_continuity_stamp_bus_reply.py`: regression tests through `handle_recall`, the belief injection gate, the measure script.
- `services/orion-recall/app/storage/falkor_chat_adapter.py`, `services/orion-recall/app/worker.py` (entity injector): author tags on falkor_chat candidates.
- `services/orion-harness-governor/app/bus_listener.py`: missing-stamp warning and flag.
- `services/orion-harness-governor/tests/test_continuity_authorship_recall_debug.py`, `services/orion-recall/tests/test_falkor_chat_adapter.py`, `services/orion-recall/tests/test_entity_relatedness_boost_map.py`: tests.
- `services/orion-recall/README.md`, `docs/superpowers/evidence/2026-12-08-continuity-self-echo-gate/README.md`: the reply shape, the profile change, the live evidence.

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: the recall reply's optional `debug` is now present on continuity replies with diagnostic off, holding only `decision.{corr_id, profile, recall_debug.pcr.continuity_authorship}`. `RecallReplyV1.debug` is already an optional dict.
- Compatibility notes: the only reader of reply `debug` is cortex-exec `executor.py`. It now also writes empty `source_gating`, `drop_counts`, `selected_summary` and `latency_breakdown_ms` into step debug on those turns (before, the keys were absent). Its readers use `.get(..., {})`; nothing treats debug presence as "diagnostic on".

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
pytest services/orion-recall/tests/test_continuity_stamp_bus_reply.py   5 passed (4 fail on main without the fix)
pytest services/orion-recall/tests        703 passed, 2 failed (old: test_recall_policy_harness, test_recall_vector_amputation; issue #3569)
pytest tests/test_recall_pcr_contract.py  1 passed
pytest services/orion-cortex-exec/tests/test_unified_pcr_phase01.py services/orion-cortex-exec/tests/test_continuity_authorship_hoist.py   5 passed
pytest tests/scripts/test_rebuild_affected_services.py   102 passed
```

## Evals run

```text
pytest services/orion-recall/evals   72 passed
python3 scripts/measure_continuity_self_echo.py --since 2026-12-08T14:37:44Z
  5 Hub turns, 5 with a continuity block, 0 stamped, 3 with unknown lines (the FalkorDB copies)
```

## Docker/build/smoke checks

```text
Not run. Build and deploy are for after merge.
```

## Review findings fixed

- Finding (Orion r2): the script read a DSN key that does not exist.
  - Fix: `ORION_READONLY_PG_DSN`, then `ORION_CURIOSITY_PG_DSN` (Orion's container); no new key. Also checks `current_database() = conjourney`.
  - Evidence: `test_measure_script_dsn_env_order`, `test_measure_script_refuses_another_database`.
- Finding (Orion r2): the pass condition could pass a measure_only stamp or a removed leak.
  - Fix: `acceptance` block with reasons; `--strict` exits 1 on a fail.
  - Evidence: `test_acceptance_fails_on_measure_only_and_on_removed_leaks`; live run before deploy fails with "7 turns ... carried no stamp" and "4 unstamped turns rendered a leaked pair".
- Finding (Orion r2): "loses no turns" was not shown from data.
  - Fix: checked 459 continuity recalls over 24 hours; 0 turns reached continuity only through FalkorDB.
  - Evidence: evidence README, Orion r2 section.
- Finding (Orion r2): live turns showed no source gating, and cortex-exec wrote empty measurements.
  - Fix: the stamp-only reply carries `source_gating`; cortex-exec hoists each field only when recall sent it.
  - Evidence: `test_stamp_only_reply_writes_no_empty_measurements`, `test_full_diagnostic_reply_still_hoists_measurements`.
- Finding (Orion r2): cuts at the opening sentence carried no mark.
  - Fix: every cut ends with an ellipsis inside its budget, at a sentence or word boundary; stamp lists `orion_cut_line_ids`; floor below 40 treated as 40.
  - Evidence: `test_every_cut_line_ends_with_the_ellipsis_and_is_named`, `test_cut_never_ends_mid_word_when_the_opening_sits_at_the_floor`, `test_body_with_no_sentence_end_is_cut_at_a_word_with_the_mark`, `test_tiny_floor_is_raised_so_cut_lines_keep_words`.
- Finding (Orion r2): no recurring reader for a missing stamp.
  - Fix: ticketed (issue #4745); `--strict` gives a cron job an exit code.
  - Evidence: issue #4745.

- Finding (Orion r1): enable_falkor_chat might also turn off belief-lane entity injection.
  - Fix: none needed; belief recall runs on its own profile. Pinned by a test on the real profiles.
  - Evidence: `test_falkor_off_in_continuity_leaves_belief_entity_injection_on`; `test_pcr_purposeful_entity_injection.py` passes.
- Finding (Orion r1): a missing stamp after deploy was silent for hours.
  - Fix: governor warning log plus `continuity_authorship_missing` flag; measure script `alarm`.
  - Evidence: `test_missing_stamp_with_a_continuity_thread_is_loud`; live run prints the alarm today.
- Finding (Orion r1): Orion's container cannot run orion_sql_read.py.
  - Fix: `ORION_READONLY_PG_DSN` / `ORION_CURIOSITY_PG_DSN` TCP path, orion_readonly only, BEGIN READ ONLY first, same query checks.
  - Evidence: `test_measure_script_dsn_success_path`, `test_measure_script_refuses_a_dsn_for_another_role`.
- Finding (Orion r1): falkor_chat lines were untagged.
  - Fix: author tags in the adapter and the entity injector; measure script treats falkor_chat as tagged.
  - Evidence: adapter and injector tests assert the tag.
- Finding (Orion r1): adding falkor_chat to fusion TRANSCRIPT_SOURCES.
  - Fix: not done. It does not strip replies in the belief lane (belief profiles are not user-only) and it collapses similar entity-injected turns (`test_four_entity_turns_fit_ahead_of_top_ranked_source` failed). Belief-lane decision ticketed as issue #4743.
  - Evidence: test run on the branch before revert.
- Finding (review, delta): `--workflow` used LIKE, where `_` matches any character.
  - Fix: `=` unless the value ends in `%`; regex guard tested.
  - Evidence: `test_measure_script_refuses_a_bad_workflow`.

- Finding: README and evidence docs were not in the commit.
  - Fix: committed.
  - Evidence: this branch.
- Finding: a profile-only edit would not rebuild orion-recall.
  - Fix: orion-recall listed as a reader of `orion/recall/profiles/`.
  - Evidence: `rebuild_affected_services.py --list-only --paths orion/recall/profiles/chat.continuity.v1.yaml` now lists orion-recall; its test file passes.
- Finding: `turns_with_unknown_lines` missed rebuilt sql_chat lines that match no pattern.
  - Fix: counts rebuilt turns with unknown chars too.
  - Evidence: script diff.
- Finding: the FalkorDB test ran only with diagnostic on.
  - Fix: it now checks the live shape (diagnostic off) first.
  - Evidence: `test_live_continuity_turn_never_fetches_or_renders_falkor`.
- Finding: the test copies cortex-exec's read path.
  - Fix: comment naming the cortex-exec side and its test. No cortex-exec edit, so this PR deploys orion-recall only.
  - Evidence: test docstring.
- Finding (accepted): cortex-exec writes four empty debug fields on continuity turns.
  - Fix: none; readers default to empty already. Listed under Compatibility notes.
  - Evidence: `executor.py` 2934-2944 uses `.get(..., {})`.

- Finding (r3 review, medium): `_docker_ts` wrote `+0000`, which docker refuses, so an offset `--since` printed "unavailable".
  - Fix: convert to UTC and always write `Z`.
  - Evidence: `test_governor_warning_lines_count_docker_logs_or_report_unavailable` (offset cases).
- Finding (r3 review, low): a no-PCR turn also counted as "carried no stamp" and could trigger the wrong alarm.
  - Fix: no-PCR turns are left out of the owed-stamp count and the alarm; they have their own reason.
  - Evidence: `test_acceptance_fails_on_duplicate_turn_ids_and_on_continuity_without_pcr` asserts the exact reasons.
- Finding (r3 review, low): `duplicate_turn_ids` counted any repeated id, not only chat turn ids.
  - Fix: count only sql_chat / falkor_chat items.
  - Evidence: fusion.py diff.
- Finding (r3 review, low, accepted): sql_chat no longer merges two rows with identical text and different ids. Cosmetic (one extra line); live 7 days: id equals correlation_id on all 131 chat rows, 0 repeats.

## Restart required

```bash
scripts/safe_docker_build.sh orion-recall up -d             # profile YAML is baked into the image: rebuild
scripts/safe_docker_build.sh orion-harness-governor up -d   # missing-stamp warning
scripts/safe_docker_build.sh orion-cortex-exec up -d        # hoist only what recall sent
```

The post-pull rebuild list for this diff also names orion-actions, orion-cortex-exec, orion-cortex-orch, orion-hub and orion-thought, because they read recall profiles. Only orion-recall changes behavior.

## Risks / concerns

- Severity: low. Concern: with FalkorDB off, continuity has one chat source. There is no lost fallback: FalkorDB chat text is read from the same Postgres rows by `sql_chat.fetch_chat_turns_by_id`, so when sql_chat cannot read Postgres, FalkorDB lines are empty too. Live 24 h: 0 turns reached continuity only through FalkorDB. The profile line is policy and says so in a comment.
- Severity: low. Concern: live proof is UNVERIFIED until deploy. Mitigation: after deploy run `python3 scripts/measure_continuity_self_echo.py --since <deploy UTC>`; expect stamped_turns > 0 and turns_with_unknown_lines 0.
- Severity: medium. Concern: the belief lane still shows Orion's old replies. Mitigation: measured and reported apart; decision in issue #4743 (needs-juniper).
- Severity: low. Concern: in mixed-source profiles (assist, chat.general), a sql_chat line now merges with a vector or timeline item that carries the same correlation_id; the higher score wins, which may drop the copy with author tags. Mitigation: removes a duplicate; continuity is sql_chat only; belief profiles set sql_chat_top_k 0.
- Live check (Orion r3 q3): over 7 days, 2,093 harness_turn_trace rows had a continuity thread and every one had `pcr_ran` true; 41 rows without `pcr_ran` had no continuity thread. `RECALL_PCR_ENABLED` is true live. No live path rendered a continuity thread without the bound.
- Issues opened: issue #4743, issue #4745 (commented: it covers the host cron only, Orion's own entry point asked for). Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4741

🤖 Generated with [Claude Code](https://claude.com/claude-code)
