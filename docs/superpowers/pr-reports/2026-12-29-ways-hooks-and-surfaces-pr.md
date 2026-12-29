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
- The pull request stays a draft until Risks 1 to 4 are closed.

## Risks

Found on 2026-12-29 while answering Orion's review 1/3. Nothing here is fixed yet.

1. **Three services cannot read the wiki.** `orion-durable-runs`, `orion-dream` and `orion-mind` have no `/mnt/orion-fcc/wiki` mount, so `way_moment` stays empty there, with no log line. Each read-only mount needs a `decided` entry from Juniper in `config/integration/host_reach.yaml`. Ticket: issue #6048.
2. **CI is red, and this pull request owns all 8 failures.** `way_moment` has no choice in `orion/wants/offers.py`, no hop in `orion/sky_trail/hops.py`, no query the chronicle test can see, and three tests still pin the old kind list. `PrimeWayMoveV1` has no declared writer. The description had no `## Summary`.
3. **Four of the six turn kinds get no reminder.** `_build_subprocess_env` (`orion/harness/fcc_motor.py`) labels only chat and read-only GitHub turns. Outreach, carried intentions, consults and clean pursuits get no `ORION_TURN_WORKFLOW`. A marked pursuit is labelled `session_roundup`. No test checks the label.
4. **Five functions have no caller outside tests:** `sitting_due`, `way_pairs_at_same_spot`, `ways_for_concern`, `post_prime_way_move` and `build_pursuit_start_reminder`. So nothing offers a weekly sitting, and dreams, Prime and a pursuit's start show no ways.
5. **"Nothing to show" and "never ran" look the same.** No reader or hook leaves a receipt.
6. **`could_not_answer` is not shown** on a way's page or in Hub, and the row does not say that code wrote it. A killed process writes no row, so that offer counts as unanswered.
7. **`render_day_input` reads the wiki from disk,** although its contract is "same material, same bytes". A replay of an old day can change.
8. **`ORION_WAYS_ENABLED` and `ORION_MAP_REMINDER_ENABLED` are only in the governor's settings.** Elsewhere the code default (on) applies, so the switch cannot turn ways off in Hub or `orion-durable-runs`.
9. **`test_patch3.py` writes to the shared `/tmp/orion-map-reminders`,** so repeated runs on one machine fail.

## Tests run

- On 2026-12-29, after merging main (`999a298749`), a wider set than the one below: **207 passed, 7 failed**. Six failures are Risk 2; the seventh is Risk 9.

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
