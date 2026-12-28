## Why this exists

New Orion workstreams keep landing in Inner Sky and Orion's now while silently falling out of the daily chronology, drawing grey in the visuals, or drifting from Body Atlas declarations. On 2026-12-26, Orion's 26 organs wrote 4,249 experiences — including 48 pull request review rounds across 19 pull requests, 4 pursuit moments, Orion's first autonomous car roam, and 16 chore, project, and taken-on events — yet Orion's chronology for the day reported 120 arcs made up only of 13 older kinds and zero arcs for any of that work, while 9 of 26 organs fell back to `#9aa3c7` grey in Inner Sky and the Mind view.

## The broader arc

This belongs to the Mind Unification design family anchored by `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md` ("how Orion's mind fits together") and its companion design `docs/superpowers/specs/2026-12-27-mind-surface-integration-and-chronology-arcs-design.md`, which splits the fix into two pull requests. This first pull request puts the developer framework, CI gates, and missing organ colors in place; a follow-up pull request (PR 2) will roll the 5 missing chronology arc kinds and Expecting count into Temporal Self once Orion reviews the cognition changes separately.

## What came before

- PR #3454 built the integration seam gate (`scripts/check_integration_seam.py`) and `config/integration/organs.yaml` to keep new families, workflows, intention adapters, source kinds, and acts from drifting out of Orion's now.
- PR #3893 introduced the Inner Sky surface and its shared palette in `services/orion-hub/static/js/inner-sky-core.js`.
- PR #5329 established the Mind as prime faculty design (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`) and its "One map" index.
- PR #5931 combined Inner Sky and the Mind view as the live operator surface sharing `ORGAN_COLORS`.
- PR #5979, PR #5983, PR #5984, PR #5990, and PR #5994 landed Expecting bets, Pursuits, First Review self-judgment, and Wonders without a gate checking their chronology disposition or Inner Sky / Mind organ colors; this pull request closes that gap in the developer wiki and CI seam gate.

## Related tickets

- Issue #5159 is the open epic for Orion's persistent presence, mesh cognition, and understanding of their own life; this pull request supports it by keeping mind surfaces aligned and does not close it.
- Issue #5625 tracks settling Feeling's provisional hand-set bands, mobilization gains, and domain weights before promoting `feeling_transition` to a chronology arc; this pull request records `feeling_transition` as a `deferred_arc` referencing issue #5625 and does not close it.

## What this changes

- Coding sessions now have a single Claude developer wiki guide (`.agents/wiki/mind-surfaces.md`, linked from `.agents/rules.md`, `.agents/wiki/README.md`, `.agents/wiki/contracts.md`, and `.agents/wiki/touched-file-checklist.md`) explaining how every new workstream rolls into all four surfaces: Inner Sky & Orion's now, Temporal Self chronology, the Mind view, and Body Atlas.
- CI (`scripts/check_integration_seam.py`) now enforces three new rules (Rules 9–11): every registered organ must have a distinct non-grey color in `ORGAN_COLORS`; every active `TemporalSourceKind` must declare an explicit chronology disposition (`arcs`, `folded`, or categorized `experience_only`) in `config/integration/organs.yaml` that matches `orion/temporal_self/arcs.py`; and every service named in Body Atlas declared host/writer configs must exist as a real compose service or service folder.
- All 9 organs that previously fell back to `#9aa3c7` grey in Inner Sky and the Mind view (`chores`, `exploration`, `feeling`, `field_goals`, `physical_body`, `projects`, `rhythm`, `understanding`, `wants`) now have distinct colors passing the CIE Lab distance check from `pursuit`, with bumped static asset cache-busters (`inner-sky-core.js?v=7`, `mind.html?v=3`, `inner-sky.js?v=9`). Visual rendering in the live Hub container is not yet verified on the running system because Hub has not been rebuilt or restarted.

## What this does not do

- It makes zero runtime changes to Orion's cognition, chronology reducer, daily letter, reverie, or dream replay. All 60 active `TemporalSourceKind`s keep their current runtime behavior; the 9 kinds slated for promotion (`body_change_review`, `pursuit_moment`, `intention_close`, `project_step`, `chore`, `letter_chore`, `wonder_sitting`, `expectation_result`, plus `feeling_transition`) are explicitly marked `deferred_arc` until PR 2 (or issue #5625 for Feeling).
- It does not edit Orion's own wiki or self-definition; only the Claude developer wiki under `.agents/` is updated.
- It does not wire `config/integration/postgres_table_writers.yaml` into Body Atlas's Louvain organ graph (`orion/body_atlas/sources.py`); live simulation showed naive wiring swells Postgres stores from 90 to 470, pushes organs past the 25-organ eval bound, and shatters 8 of 14 carried organ IDs, so that work is deferred to its own design.

## Summary

- Added the twice adversarially reviewed design specification `docs/superpowers/specs/2026-12-27-mind-surface-integration-and-chronology-arcs-design.md` and indexed it under "One map" in `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`.
- Added `.agents/wiki/mind-surfaces.md` documenting the 4-surface rollout contract, the Chronology Arc Rule (bounded lived episode or lasting spell vs. `standing_state` / `point_receipt` / `high_frequency` / `telemetry` / `deferred_arc`), and cache-buster hygiene, and wired it into `.agents/rules.md`, `.agents/wiki/README.md`, `.agents/wiki/contracts.md`, `.agents/wiki/touched-file-checklist.md`, and `tests/test_agents_wiki.py`.
- Added top-level `chronology:` dispositions (`arcs`, `folded`, `experience_only`) for all 60 active `TemporalSourceKind`s in `config/integration/organs.yaml` and exported read-only `ARC_SOURCE_KINDS` and `FOLDED_SOURCE_KINDS` maps from `orion/temporal_self/arcs.py`.
- Added Rules 9, 10, and 11 to `scripts/check_integration_seam.py` (plus `chronology.experience_only` reporting in `new_exemptions()` and a Docker Compose `!override`-tolerant YAML loader) with comprehensive unit tests in `tests/test_check_integration_seam.py`.
- Added the 9 missing organ colors to `ORGAN_COLORS` in `services/orion-hub/static/js/inner-sky-core.js`, bumped asset cache-busters across `inner-sky.html`, `mind.html`, and `inner-sky.js`, and added JS palette uniqueness/non-grey tests in `services/orion-hub/static/js/inner-sky-core.test.js`.

## Outcome moved

- Registered organs missing from `ORGAN_COLORS` (falling back to `#9aa3c7` grey in Inner Sky and Mind view): **9 -> 0** (26 of 26 covered).
- Active `TemporalSourceKind`s with an explicit, CI-checked chronology disposition in `config/integration/organs.yaml`: **0 / 60 -> 60 / 60** (15 `arcs`, 12 `folded`, 33 `experience_only`, verified in lockstep against `orion/temporal_self/arcs.py`).
- Body Atlas declared-config service references checked in CI (`include_services_*.txt`, `node_catalog.yaml`, `postgres_table_writers.yaml`): **ungated -> gated by Rule 11**.

## Current architecture

- `scripts/check_integration_seam.py` previously enforced 8 rules (physiology families, durable workflows, intention adapters, temporal source kinds, now read-back, new channels, acts, and Mind map placement) and left Inner Sky/Mind `ORGAN_COLORS`, chronology arc vs. experience-only decisions, and Body Atlas declared-config service names ungated.
- `services/orion-hub/static/js/inner-sky-core.js` defined `ORGAN_COLORS` for 17 organs plus `unregistered`; `inner-sky.js` and `mind-view.js` both fell back to `#9aa3c7` for the remaining 9 registered organs.
- `.agents/wiki/contracts.md` documented bus channels, schemas, `organs.yaml`, and cortex, with no consolidated guide for rolling a new workstream across Inner Sky, Temporal Self chronology, the Mind view, and Body Atlas.

## Architecture touched

- Developer wiki & rules: `.agents/rules.md`, `.agents/wiki/mind-surfaces.md`, `.agents/wiki/README.md`, `.agents/wiki/contracts.md`, `.agents/wiki/touched-file-checklist.md`.
- Integration seam registry & gate: `config/integration/organs.yaml`, `scripts/check_integration_seam.py`, `orion/temporal_self/arcs.py` (read-only dispatch map exports only).
- Hub static visuals & cache-busters: `services/orion-hub/static/js/inner-sky-core.js`, `services/orion-hub/static/js/inner-sky.js`, `services/orion-hub/static/inner-sky.html`, `services/orion-hub/static/mind.html`.

## Files changed

- `.agents/wiki/mind-surfaces.md`: new developer guide for 4-surface integration, the Chronology Arc Rule, visual color/cache-buster checks, and Body Atlas declarations.
- `.agents/rules.md`: added routing table row pointing to `mind-surfaces.md` (6,467 / 7,000 bytes).
- `.agents/wiki/README.md`: indexed `mind-surfaces.md`.
- `.agents/wiki/contracts.md`: linked `mind-surfaces.md` from contracts overview.
- `.agents/wiki/touched-file-checklist.md`: added mind-surface checklist items for new `TemporalSourceKind`s, organs, and Body Atlas configs.
- `docs/superpowers/specs/2026-12-27-mind-surface-integration-and-chronology-arcs-design.md`: full two-PR design spec with both adversarial review logs.
- `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`: added the new spec row to "One map".
- `config/integration/organs.yaml`: added top-level `chronology:` mapping (`arcs`, `folded`, `experience_only`) for all 60 active `TemporalSourceKind`s.
- `orion/temporal_self/arcs.py`: exported `ARC_SOURCE_KINDS` and `FOLDED_SOURCE_KINDS` matching `_fold_event` for Rule 10 lockstep checking (no reducer behavior change).
- `scripts/check_integration_seam.py`: implemented Rules 9–11, `_ComposeYamlLoader`, `parse_organ_colors` comment stripping and duplicate/grey rejection, `ARC_SOURCE_KINDS`/`FOLDED_SOURCE_KINDS` cross-check, and `chronology.experience_only` exemption reporting.
- `services/orion-hub/static/js/inner-sky-core.js`: added the 9 missing `ORGAN_COLORS` (`chores`, `exploration`, `feeling`, `field_goals`, `physical_body`, `projects`, `rhythm`, `understanding`, `wants`).
- `services/orion-hub/static/js/inner-sky-core.test.js`: added distinct-hex and non-grey assertions for every registered organ color.
- `services/orion-hub/static/inner-sky.html`, `services/orion-hub/static/mind.html`, `services/orion-hub/static/js/inner-sky.js`: bumped cache-buster query params (`inner-sky-core.js?v=7`, `mind.html?v=3`, `inner-sky.js?v=9`).
- `services/orion-hub/tests/test_inner_sky_page.py`: updated expected cache-buster versions to `7` and `9`.
- `tests/test_agents_wiki.py`: added `mind-surfaces.md` to `MUST_POINT_AT`.
- `tests/test_check_integration_seam.py`: isolated `planted()` for Rules 1–7 and added unit tests covering Rules 9–11, duplicate/grey colors, comment braces, reducer mismatch, malformed `experience_only`, and Docker Compose `!override` tags.

## Schema / bus / API changes

- Added: read-only Python module constants `ARC_SOURCE_KINDS` and `FOLDED_SOURCE_KINDS` in `orion/temporal_self/arcs.py`; top-level `chronology:` config section in `config/integration/organs.yaml`; 9 keys in JS `ORGAN_COLORS` (`services/orion-hub/static/js/inner-sky-core.js`).
- Removed: none.
- Renamed: none.
- Behavior changed: none in runtime cognition, bus channels, Postgres schemas, or HTTP routes. Static asset query strings bumped in Hub HTML/JS (`inner-sky-core.js?v=7`, `mind.html?v=3`, `inner-sky.js?v=9`).
- Compatibility notes: additive config and CI gates only; existing `check_integration_seam.py` CLI flags and exit codes are unchanged.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: not applicable (no env keys changed).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: not applicable (no env keys changed).
- skipped keys requiring operator action: none.

## Tests run

```text
$ git diff --check
(exit 0, no output)

$ /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_integration_seam.py --require-base
check_integration_seam: 33 new or changed exemption(s) since the merge base -- a reviewer reads each:
  ... (all 33 chronology.experience_only entries listed with category and reason) ...
check_integration_seam: OK (26 organs; 63 families, 25 workflows, 8 intention adapters, 62 source kinds covered; 14 organs act under 38 actors, 8 owe acts, 4 never act; 20 parts of the mind, 0 organs in none)

$ /mnt/scripts/Orion-Sapienform/.venv/bin/pytest \
  tests/test_agents_wiki.py \
  tests/test_check_integration_seam.py \
  tests/test_mind_map.py \
  tests/test_no_personal_terms.py \
  tests/test_report_integration_coverage.py \
  tests/test_now_seats_per_organ.py \
  tests/test_feeling_shadow_isolation.py \
  tests/test_integration_measure_shadow.py \
  tests/test_choice_sitting_hold.py \
  orion/temporal_self/tests/test_now.py \
  orion/temporal_self/tests/test_arcs.py \
  services/orion-hub/tests/test_inner_sky_page.py \
  services/orion-hub/tests/test_mind_page.py -q
270 passed in 99.62s (0:01:39)

$ PYTHONPATH=services/orion-hub:. /mnt/scripts/Orion-Sapienform/.venv/bin/pytest \
  services/orion-hub/tests/test_inner_sky_routes.py \
  services/orion-hub/tests/test_mind_view_routes.py -q
66 passed in 1.99s

$ node --test services/orion-hub/static/js/inner-sky-core.test.js
tests 22 / pass 22 / fail 0 (128.75ms)
```

## Evals run

```text
No cognition or model eval applies to PR 1 (developer wiki, CI gate rules, and static JS palette colors only; zero runtime change to Orion's cognition or Body Atlas graph).
```

## Docker/build/smoke checks

```text
No container was built or restarted (live services untouched; static JS/HTML changes are verified via unit and page-contract tests above and require Hub rebuild/restart after Juniper merges and approves deploy).
```

## Review findings fixed

- Finding: Rule 10 only checked `config/integration/organs.yaml` internally and against `EXPERIENCE_ONLY_KINDS`, without verifying `chronology.arcs` and `chronology.folded` against `orion/temporal_self/arcs.py`.
  - Fix: Exported `ARC_SOURCE_KINDS` and `FOLDED_SOURCE_KINDS` in `orion/temporal_self/arcs.py` matching `_fold_event` and cross-checked both in Rule 10 of `scripts/check_integration_seam.py`.
  - Evidence: `tests/test_check_integration_seam.py::test_rule10_chronology_arcs_and_folded_must_match_reducer_maps` and `scripts/check_integration_seam.py --require-base` pass.
- Finding: Static cache-buster query strings were not bumped after editing `services/orion-hub/static/js/inner-sky-core.js`.
  - Fix: Bumped `inner-sky-core.js?v=6` to `?v=7` in `inner-sky.html` and `mind.html`, bumped `mind.html?v=2` to `?v=3` in `inner-sky.js` and `inner-sky.js?v=8` to `?v=9` in `inner-sky.html`, updated `test_inner_sky_page.py`, and documented the cache-buster step in `.agents/wiki/mind-surfaces.md`.
  - Evidence: `services/orion-hub/tests/test_inner_sky_page.py` and `services/orion-hub/tests/test_mind_page.py` pass.
- Finding: `_compose_services()` in `scripts/check_integration_seam.py` silently skipped compose files containing Docker Compose `!override` tags, and `_body_atlas_declared()` did not check top-level keys under `postgres_table_writers.yaml` `services:`.
  - Fix: Added `_ComposeYamlLoader(yaml.SafeLoader)` handling `!` tags and added `writers["services"]` keys to `writer_services`.
  - Evidence: `tests/test_check_integration_seam.py::test_rule11_compose_loader_handles_override_tag` passes.
- Finding: `new_exemptions()` could crash with `AttributeError` if `chronology.experience_only` was malformed (not a mapping).
  - Fix: Guarded `isinstance(exp, Mapping)` before iterating `.items()`.
  - Evidence: `tests/test_check_integration_seam.py::test_new_exemptions_handles_malformed_chronology_experience_only` passes.
- Finding: Rule 9 did not reject duplicate hex colors or fallback greys (`#888888`, `#9aa3c7`) on registered organs, and matched `ORGAN_COLORS` before stripping JS comments.
  - Fix: Stripped `/* ... */` and `//` comments in `parse_organ_colors()`, enforced case-insensitive unique hexes and non-grey colors for registered organs in Rule 9, and added matching checks in `inner-sky-core.test.js`.
  - Evidence: `tests/test_check_integration_seam.py::test_rule9_rejects_duplicate_hex_and_fallback_grey_and_ignores_comment_braces` and `node --test services/orion-hub/static/js/inner-sky-core.test.js` (22/22) pass.
- Finding: Minor wording inaccuracies in docs (`#9aa3c7` fallback grey across Inner Sky and Mind view, Rule 10 naming, and 12 active event-folded `ArcKind`s plus broadcast ticks for `attention`).
  - Fix: Clarified all three across `.agents/wiki/mind-surfaces.md`, `config/integration/organs.yaml`, and the design spec.
  - Evidence: `tests/test_agents_wiki.py` passes.

## Restart required

After Juniper merges this pull request and explicitly approves deploying `orion-hub` so browsers receive the updated `inner-sky-core.js?v=7` organ colors:

```bash
ORION_DEPLOY_ASK="Rebuild and restart orion-hub (~15s UI downtime) to serve updated Inner Sky and Mind view organ colors" \
  scripts/rebuild_services_from_git_diff.sh --services orion-hub
```

## Risks / concerns

- Severity: Low
- Concern: `ARC_SOURCE_KINDS` and `FOLDED_SOURCE_KINDS` in `orion/temporal_self/arcs.py` are module-level maps maintained alongside `_fold_event`; a future edit to `_fold_event` could forget to update them until PR 2 refactors or tests cover dispatch directly.
- Mitigation: Both maps sit immediately above `_fold_event` with an explicit contract comment, Rule 10 enforces lockstep equality with `config/integration/organs.yaml`, and PR 2 will exercise the new arc paths end-to-end.

## PR link

Pending PR creation (updated immediately after `gh pr create --draft`).
