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
   - `orion/ways/dream_material.py`: `way_pairs_at_same_spot` surfaces pairs of clean active ways sharing a spot as dream question material (never writes a way).
   - `orion/prime/ways.py` + `services/orion-harness-governor/app/main.py` (`POST /ways/prime-move`): Prime reads clean ways on the concern in front of it (same seat rule) and records `use_way` / `skip_way` through governor's thin write seam (Prime never mounts `/mnt/orion-fcc` writable).
   - `orion/ways/sitting.py` + `orion/dig/wiki.py` (`wiki map sitting [decline|ask]`): weekly sitting naming loose ends, blank spots, and marked ways by name only (never unanswered reminders), with a two-decline brake.
   - `services/orion-hub/scripts/wiki_routes.py`: added `GET /api/wiki/ways` (ways with full denominator records and rested state) and `GET /api/wiki/map` (map summary, clears status, quiet state).
   - Updated `.agents/wiki/digs.md`.

## What this does not do

- Does not open Curiosity to blank spots or `way_moment` while issue #5679 is open.
- Does not add new host bind mounts to `orion-durable-runs`, `orion-dream`, or `orion-mind` compose files (those `:ro` `/mnt/orion-fcc/wiki` binds need Juniper's `host_reach.yaml` `decided` approval and can be added in a follow-up or right before deploy; all readers fail open when the mount is absent).
- Does not deploy or restart any live service; not verified on the running system yet.

## Tests run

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
