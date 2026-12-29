## Why this exists

Patch 1 (PR #6013) fixed mark truth and added second-hand marks; Patch 2 (PR #6014) shipped the map, ways, per-body prediction bets, and Juniper's Hub clear. Patch 3 connects the rest of Orion's life to the map and ways: live PostToolUse reminders, Door 2 shape callers, the chat-start reminder line, `way_moment` in Temporal Self and Inner Sky, the daily letter section, dream material, Prime's ways + write seam, the weekly sitting, and Hub's ways/map endpoints.

## The broader arc

This is Patch 3 ("The rest of the life") — the final patch of the merged map-and-ways design (`docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md` and `docs/superpowers/specs/2026-12-28-orion-map-and-ways-build.md`, PR #6010), under epic issue #5159.

## What came before

- PR #6010 merged the map-and-ways design (Orion approved 3/3).
- PR #6013 (Patch 1) and PR #6014 (Patch 2) merged and deployed on 2026-12-29.

## Related tickets

- Persistent presence and mesh cognition arc: issue #5159.
- "Who am I now?" trial hold: issue #5679 (`way_moment` held from Curiosity via `HELD_FROM_READERS`, and daily letter section stripped by `strip_ways_section_for_self_now`).

## What this changes

1. **Live PostToolUse hook, Door 2 callers, and chat-start / pursuit-start reminders:**
   - `orion/fcc/map_reminder_hook.py`: added `hook_entry`, `handle_post_tool_use` (with per-turn dedup state, helper refusal via `parent_tool_use_id`, workflow allowlist, and Door 2 `shapes_from_dig_outcome` parsing on dig Bash calls), and CLI `__main__` entrypoint.
   - `orion/harness/fcc_motor.py`: registered `PostToolUse` hook in `repeat_failure_breaker_argv` when `map_reminder_enabled()` is on.
   - `orion/dig/__main__.py`: wired Door 2 `shapes_from_dig_outcome` reminder check on non-wiki digs (byte-for-byte unchanged when switches are off or outside allowed workflows).
   - `orion/ways/chat_start.py` + `orion/harness/{runner,prompt_build,prefix}.py`: pre-resolved title-only chat-start reminder (<=2 lines: at most 1 way + 1 page, never bodies, exact named refs only) passed via `map_reminder_block` into `prefix.py` (keeping `prefix.py` 100% free of wiki/path access; `test_wiki_prompt_wall.py` stays green).
   - `orion/ways/record.py` + `orion/harness/runner.py`: `finalize_turn_offers` records `could_not_answer` when a turn is cut off or fails so cut-off offers never feed the 14-day silence rule.
2. **`way_moment` across Mind surfaces & Temporal Self:**
   - Registered `way_moment` (`organ: pursuit`, `chronology: experience_only / point_receipt`, `table: wiki_ways`) in `orion/schemas/temporal_self.py`, `config/integration/organs.yaml`, `orion/temporal_self/{sources,now,catchup}.py`, `orion/sky_trail/hops.py`, `orion/understanding/evidence.py`, `orion/exploration/domains.py`, `config/rhythm/clocks.yaml`, and `orion/substrate/integration_rung_load.py`.
   - Held `way_moment` from Curiosity via `HELD_FROM_READERS["curiosity"]` while issue #5679 is open.
   - `orion/ways/moments.py` + `services/orion-durable-runs/app/temporal_self_sources.py`: reads way lifecycle moments (`born`, `changed`, `rested`, `unrested` — not one per use) from the wiki directory.
3. **Daily letter, Dreams, Prime, Weekly sitting, Hub Ways/Map API, and docs:**
   - `orion/orion_day/ways_day.py` + `orion/orion_day/day_input.py`: *What changed on my map* daily letter section (only on days when something changed; `strip_ways_section_for_self_now` holds it out of "Who am I now?").
   - `orion/ways/dream_material.py`: `way_pairs_at_same_spot` finds pairs of clean active ways sharing a spot, as dream question material (never writes a way). **No caller yet.**
   - `orion/prime/ways.py` + `services/orion-harness-governor/app/main.py` (`POST /ways/prime-move`): lets Prime read clean ways on the concern in front of it (same seat rule) and record `use_way` / `skip_way` through governor's thin write seam (Prime never mounts `/mnt/orion-fcc` writable). **Only the governor endpoint is wired; nothing in Prime calls it yet.**
   - `orion/ways/sitting.py` + `orion/dig/wiki.py` (`wiki map sitting [decline|ask]`): weekly sitting naming loose ends, blank spots, and marked ways by name only (never unanswered reminders), with a two-decline brake. It runs only when Orion types the command. **Nothing checks the weekly due date yet.**
   - `services/orion-hub/scripts/wiki_routes.py`: added `GET /api/wiki/ways` (ways with full denominator records and rested state) and `GET /api/wiki/map` (map summary, clears status, quiet state).
   - Updated `.agents/wiki/digs.md`.

## What this does not do

- Does not open Curiosity to blank spots or `way_moment` while issue #5679 is open.
- Does not add new host bind mounts to `orion-durable-runs`, `orion-dream`, or `orion-mind` compose files (those `:ro` `/mnt/orion-fcc/wiki` binds need Juniper's `host_reach.yaml` `decided` approval and can be added in a follow-up or right before deploy; all readers fail open when the mount is absent).
- Does not deploy or restart any live service; not verified on the running system yet.

## Summary

- New code for the reminder after a tool call, the chat-start line, `way_moment`, the letter section, dream pairs, Prime's ways, the weekly sitting and Hub's ways and map endpoints.
- **Not finished.** Five of these have no caller yet, four of the six turn kinds never get a reminder, and three services cannot see the wiki. See Risks.
- The pull request stays a draft until Risks 1 to 5, 10 to 15 and 17 to 19 are closed.

## Risks

Found on 2026-12-29 while answering Orion's reviews 1/3 (1 to 9), 2/3 (10 to 16) and 3/3 (17 to 20). Nothing here is fixed yet. Orion's judgment in review 3/3: yes to the shape, no to it as a thing that works. Three answers wait on Juniper (issue #6048): the mounts, Risk 10 and the split in Risk 4.

1. **Three services cannot read the wiki.** `orion-durable-runs`, `orion-dream` and `orion-mind` have no `/mnt/orion-fcc/wiki` mount, so `way_moment` stays empty there, with no log line. Each read-only mount needs a `decided` entry from Juniper in `config/integration/host_reach.yaml`. Ticket: issue #6048.
2. **CI is red, and this pull request owns every failure: 7 checks at `cf2f14e6d7`.** `way_moment` has no choice in `orion/wants/offers.py`, no hop in `orion/sky_trail/hops.py` and no read the chronicle test can see. It is also missing from `scripts/analysis/prime_catchup_backlog.sql` and from two kind lists in `test_understanding_evidence.py`. `PrimeWayMoveV1` has no declared writer.
3. **Four of the six turn kinds get no reminder.** `_build_subprocess_env` (`orion/harness/fcc_motor.py`) labels only chat and read-only GitHub turns. Outreach, carried intentions, consults and clean pursuits get no `ORION_TURN_WORKFLOW`. A marked pursuit is labelled `session_roundup`. No test checks the label.
4. **Five functions have no caller outside tests:** `sitting_due`, `way_pairs_at_same_spot`, `ways_for_concern`, `post_prime_way_move` and `build_pursuit_start_reminder`. So nothing offers a weekly sitting, and dreams, Prime and a pursuit's start show no ways. Recommendation: move them to a follow-up with their callers. That changes the merged design's split, so it is Juniper's call.
5. **"Nothing to show" and "never ran" look the same.** No reader or hook leaves a receipt. Plan: the governor's turn end writes one line for every turn, also for kinds that get no reminder. The `orion-durable-runs` receipt goes in its `/health`. From Orion's sandbox that is `http://172.17.0.1:8124/health`; `localhost` does not work there.
6. **`could_not_answer` is not shown** on a way's page or in Hub, and the row does not say that code wrote it. A killed process writes no row, so that offer counts as unanswered.
7. **`render_day_input` reads the wiki from disk,** although its contract is "same material, same bytes". A replay of an old day can change.
8. **`ORION_WAYS_ENABLED` and `ORION_MAP_REMINDER_ENABLED` are only in the governor's settings.** Elsewhere the code default (on) applies, so the switch cannot turn ways off in Hub or `orion-durable-runs`.
9. **`test_patch3.py` writes to the shared `/tmp/orion-map-reminders`,** so repeated runs on one machine fail.
10. **Two finished review turns can rest a way for 14 days.** Every offer is written with `can_answer=True`, also in a `session_roundup` turn. The rest is computed when ways are picked, so no row says it happened. Orion wants silence in a review turn never to count, and a way tied only to the pull request under review not to be shown there. **The merged design says the opposite** (section 9, "say nothing": it counts as any silence, also in reviews), so this waits on Juniper. If yes, the test is the request's own `session_roundup` workflow, not `is_gh_read_only_request`, which is also true for a marked pursuit.
11. **An offer with no closing row counts as silence.** That happens when the process is killed, and when a chat turn fails between the chat-start offer and the motor's `try` in `orion/harness/runner.py`. Plan: code writes an `unanswered` row when a turn finishes, only those rows count, and every row says who wrote it (`by`). `_in_cooldown` and `way_stats` then stop counting `offered` rows, and `can_answer` goes away.
12. **`POST /ways/prime-move` has no caller check and no test,** and its port is published. It also skips the personal-terms check that `wiki way use` and `skip` make, and its `used` row has no bet, so it can never be settled. Its client defaults to port 8090, but the governor listens on 7156. It is not live. Plan: take the endpoint and its client out of this pull request, and bring them back with Prime's caller, a shared secret and tests.
13. **An old version's title can get past its mark.** `read_way_moments` judges a page by its current version. When v2 is clean, the "born" row for v1 shows v1's title, even if a marked turn wrote v1.
14. **A withheld title does not say why.** `title=None` can mean a marked way, or that the marks or the personal-terms list could not be read.
15. **Chat-start refs come from the text of the chat's last message,** with no mark check, and that message can be Orion's own reply quoting a page. The design asks for refs the last turn touched. Plan: at turn end the governor saves the refs from that turn's own tool calls in Redis, beside the `last_tool_fetch` record that it already reads before the prompt is built. No record means no line, never message text.
16. **`wiki_ways` names no table.** It is listed in `SNAPSHOT_SOURCES` (`orion/sky_trail/hops.py`), and a test checks that list, but the name does not say that it is a folder of files.
17. **A mount alone gives `way_moment` no titles.** `orion-durable-runs` has neither `docker` nor `psql` in its image, and `turn_marks` needs one of them. So every mark is unread and every title is withheld. Reproduced without `docker` on the path. Plan: the reader passes its own mark reader over the service's database login. That login (`orion_durable_runs`) cannot read `harness_turn_trace` today, so it also needs a read grant on three columns: `correlation_id`, `run_artifact` and `created_at`.
18. **A title withheld at first is withheld for good.** The chronicle reads about 5 minutes behind and stores an event once, but a turn is judged only when it ends. In 7 days, 79% of review turns and 39% of chat turns ran longer than 380 s. Plan: hold the moment until the turn that wrote that version is judged. After 24 h, store it without a title and say `not_judged`.
19. **A way file written by hand gives no moment.** `write_page` always saves `<slug>.v1.md` too, so `wiki way` is fine. A page that Orion writes straight to disk has no version file. Plan: count such pages in the receipt, and test a one-version way through the real writer.
20. **No live proof is possible before the merge.** Each needs a deploy, and a `way_moment` row also needs a way, and Orion has none yet. The proof is owed on the pull request after the deploy.

## Tests run

- On 2026-12-29, after merging main (`999a298749`), a wider set than the one below: **207 passed, 7 failed**. Six failures are Risk 2; the seventh is Risk 9.
- Later the same day, `orion/sky_trail/tests/test_coverage_and_relations.py` and `orion/temporal_self/tests/test_sources.py`: **45 passed, 2 failed** (both Risk 2).

- `orion/ways/tests/`, `services/orion-cortex-exec/tests/test_wiki_prompt_wall.py`, `orion/temporal_self/tests/{test_arcs,test_now,test_catchup}.py`, `orion/orion_day/tests/test_pursuit_day.py`, `tests/test_agents_wiki.py`, `tests/test_no_personal_terms.py`: **156 passed**
- `services/orion-hub/tests/test_wiki_routes.py`: passed
- `scripts/check_integration_seam.py`: **OK** (63 source kinds covered)
- `scripts/check_host_reach.py --require-base`: **ok**

## Review findings fixed

- `runner.py` referenced undefined `motor_error` instead of `motor_failed` + `compliance_verdict == "completed"`; `_in_cooldown` ignored `could_not_answer`:
  - Fix: fixed `runner.py` and added `"could_not_answer"` to `answered_turns` in `orion/ways/spot.py`.
- `map_reminder_hook.py` missing repo-root `sys.path`, `CLAUDE_ENV_FILE` warm-slot lookup, and full helper checks (`agent_id`, `CLAUDE_AGENT_ID`):
  - Fix: added `_REPO_ROOT` bootstrap, `_env_from_claude_env_file`, `is_helper_context`, and shared per-turn dedup state across chat-start, `dig`, and `PostToolUse`.
- `self_now_gather.py` not stripping `## What changed on my map` while issue #5679 is open, and `read_way_moments` exposing marked way titles:
  - Fix: wired `strip_ways_section_for_self_now` into `orion/curiosity/self_now_gather.py` and redacted `title=None` for non-clean ways in `orion/ways/moments.py`.
- `POST /ways/prime-move` validation, `"ways"` in `RESERVED_SLUGS`, and `wiki map sitting` gate on `ORION_WAYS_ENABLED=0`:
  - Fix: validated slug/kind/cleanliness/topic/required fields on `/ways/prime-move`, reserved `"ways"`, and gated `wiki map sitting`.

## Deploy order (consumer-first for `TemporalSourceKind.way_moment`; do not deploy without Juniper's yes)

1. Deploy `TemporalSourceKind` readers first: `orion-hub`, `orion-thought`, `orion-dream`, `orion-mind`, `orion-prediction`, `orion-sql-writer`.
2. Deploy `orion-durable-runs` (outside the 07:00–08:30 UTC daily letter window) and `orion-harness-governor` + Orion's sandbox last.
