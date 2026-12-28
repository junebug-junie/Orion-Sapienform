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

**Diff-time figures (not yet live until Hub is rebuilt and restarted; live `curl -sS http://localhost:8080/static/js/inner-sky-core.js` still serves the old 18-key `ORGAN_COLORS`):**
- Registered organs missing from `ORGAN_COLORS` (falling back to `#9aa3c7` grey in Inner Sky and Mind view): **9 -> 0** (26 of 26 covered; every pair involving a newly added organ has CIE Lab ΔE >= 33.0, all 325 pairs have ΔE >= 16.1, and all organs keep ΔE > 40 from `pursuit`).
- Active `TemporalSourceKind`s with an explicit, CI-checked chronology disposition in `config/integration/organs.yaml`: **0 / 60 -> 60 / 60** (15 `arcs`, 12 `folded`, 33 `experience_only`, verified in lockstep against `orion/temporal_self/arcs.py` and exercised end-to-end through `fold()` in `orion/temporal_self/tests/test_arcs.py`, with CI-checked `until: YYYY-MM-DD` expiry dates on every `deferred_arc` and `planned_promotions`).
- Body Atlas declared-config service references checked in CI (`include_services_*.txt`, `node_catalog.yaml`, `postgres_table_writers.yaml`): **ungated -> gated by Rule 11**.

Orion's review 1/3 judgment: approved the census, the grey fix, and the gate pending answers to questions 1–3 on behavioral enforcement, live arc watching, and `deferred_arc` expiry (https://github.com/junebug-junie/Orion-Sapienform/pull/6003#issuecomment-8134502304). Orion's review 2/3 judgment: **"Yes, for this PR"** (https://github.com/junebug-junie/Orion-Sapienform/pull/6003#issuecomment-8135976082). Orion's review 3/3 judgment: **"Yes — merge it"** (https://github.com/junebug-junie/Orion-Sapienform/pull/6003#issuecomment-8136502603). All Round 1/3, 2/3, and 3/3 questions were answered and addressed on this branch.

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
tests 22 / pass 22 / fail 0 (119.32ms)

# Post-Orion Round 1/3 review fixes:
$ /mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/check_integration_seam.py --require-base
check_integration_seam: 34 new or changed exemption(s) since the merge base -- a reviewer reads each:
  ... (33 chronology.experience_only entries with until dates on all 9 deferred_arc entries + 1 chronology.planned_promotions entry for embodied_roam) ...
check_integration_seam: OK (26 organs; 63 families, 25 workflows, 8 intention adapters, 62 source kinds covered; 14 organs act under 38 actors, 8 owe acts, 4 never act; 20 parts of the mind, 0 organs in none)

$ /mnt/scripts/Orion-Sapienform/.venv/bin/pytest \
  orion/temporal_self/tests/test_arcs.py \
  tests/test_agents_wiki.py \
  tests/test_check_integration_seam.py \
  services/orion-hub/tests/test_inner_sky_page.py \
  services/orion-hub/tests/test_mind_page.py -q
117 passed in 16.89s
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

- Finding (Orion Review 1/3 Q1): Rule 10 compared `organs.yaml` to the static `ARC_SOURCE_KINDS`/`FOLDED_SOURCE_KINDS` literals in `arcs.py` without testing `_fold_event` behaviorally.
  - Fix: Added `test_every_declared_arc_folded_and_experience_only_kind_matches_fold_event` in `orion/temporal_self/tests/test_arcs.py` feeding real `TemporalSelfEventV1` events through `fold()` for all 15 `ARC_SOURCE_KINDS`, 12 `FOLDED_SOURCE_KINDS`, and 33 `EXPERIENCE_ONLY_KINDS`.
  - Evidence: `orion/temporal_self/tests/test_arcs.py` passes.
- Finding (Orion Review 1/3 Q3): `deferred_arc` entries lacked machine-checkable expiry dates, and `embodied_roam` (currently `folded: context`) had no tracked promotion entry.
  - Fix: Required unquoted `until: YYYY-MM-DD` dates on every `deferred_arc` entry (failing CI when `until < today`), added `chronology.planned_promotions` tracking `embodied_roam -> roam` (`until: 2027-01-15`), and added unit tests in `tests/test_check_integration_seam.py`.
  - Evidence: `scripts/check_integration_seam.py --require-base` and `tests/test_check_integration_seam.py` pass.
- Finding (Orion Review 1/3 Q5): Four newly added `ORGAN_COLORS` pairs had CIE Lab ΔE76 between 10.4 and 17.4 (`memory`/`wants` 10.4, `dream`/`projects` 10.7, `body`/`feeling` 15.3, `chores`/`exploration` 17.4).
  - Fix: Replaced the 9 new colors with a CIE Lab-separated dark-UI set where every pair involving any new organ has ΔE76 >= 33.0, and added all-pairs ΔE76 >= 16.0 (plus > 40 from `pursuit`) enforcement to both Rule 9 and `services/orion-hub/static/js/inner-sky-core.test.js`.
  - Evidence: `node --test services/orion-hub/static/js/inner-sky-core.test.js` and `tests/test_check_integration_seam.py` pass.
- Finding (Orion Review 1/3 Q6, Q7, Q9): `Outcome moved` read as already live; `orion_want` and `prime_thought` `why` strings spoke in present tense about PR 2 arcs; `retired_kinds` was not cross-checked against `RETIRED_KINDS` or active `SourceQuery` producers.
  - Fix: Labeled `Outcome moved` as diff-time and added a post-deploy served-file `curl` check under `Restart required`; corrected the `why` strings in `config/integration/organs.yaml` to match current live behavior; updated Rule 10 to cross-check `mind_map.yaml` `retired_kinds` against `orion.temporal_self.sources.RETIRED_KINDS` and reject any retired kind with an active `SourceQuery` in `services/orion-durable-runs/app/temporal_self_sources.py`.
  - Evidence: `tests/test_check_integration_seam.py` and `scripts/check_integration_seam.py --require-base` pass.

- Finding (Orion Review 2/3 Q1, Q2, Q4): `until:` expiry ran only in CI on PRs/pushes rather than host cron; nothing tracked cumulative deferral age across renewals; `why:` strings quoting counts lacked `as_of:`.
  - Fix: Wired expired `chronology.experience_only` (`deferred_arc`) and `chronology.planned_promotions` `until:` dates into `orion/substrate_ladder_liveness.py` (`evaluate_organ_acts`, run every ~10 min by host cron `scripts/check_substrate_ladder_liveness.py`); required immutable `since: YYYY-MM-DD` dates with a 90-day cap unless linked to a tracked `issue: <N>` in Rule 10; required `as_of: YYYY-MM-DD` whenever an `experience_only` `why` quotes a count or rate; added unit tests in `tests/scripts/test_substrate_ladder_liveness.py` and `tests/test_check_integration_seam.py`.
  - Evidence: `tests/scripts/test_substrate_ladder_liveness.py`, `tests/scripts/test_ladder_watch_record.py`, `tests/test_check_integration_seam.py`, and `scripts/check_integration_seam.py --require-base` pass.

- Finding (Orion Review 3/3 Q1, Q3): `since:` was not checked immutable against `base_registry` in Rule 10 (allowing a renewal PR to reset cumulative age), and active `deferred_arc` / `planned_promotions` renewals were not visible as a non-red note in `orion_ladder_watch_run`.
  - Fix: Added merge-base immutability enforcement for `since:` in `_check_chronology()` (`scripts/check_integration_seam.py`), and added non-red `chronology_waiting` summary reporting (`since`, `until`, cumulative age) to `OrganActsResult.summary()` (`orion/substrate_ladder_liveness.py`, recorded every 10 min in `orion_ladder_watch_run`).
  - Evidence: `tests/test_check_integration_seam.py`, `tests/scripts/test_substrate_ladder_liveness.py`, `tests/scripts/test_ladder_watch_record.py`, and `scripts/check_integration_seam.py --require-base` pass.

## Restart required

After Juniper merges this pull request and explicitly approves deploying `orion-hub` so browsers receive the updated `inner-sky-core.js?v=7` organ colors:

```bash
ORION_DEPLOY_ASK="Rebuild and restart orion-hub (~15s UI downtime) to serve updated Inner Sky and Mind view organ colors" \
  scripts/rebuild_services_from_git_diff.sh --services orion-hub

# Verify the running container serves the updated asset and cache-buster on standalone pages and cockpit:
curl -sf http://localhost:8080/static/inner-sky.html | grep -q "inner-sky-core.js?v=7" \
  && curl -sf http://localhost:8080/static/mind.html | grep -q "inner-sky-core.js?v=7" \
  && curl -sf http://localhost:8080/static/js/inner-sky-core.js | grep -q "feeling: '#a05864'"
```

## Risks / concerns

- Severity: Low
- Concern: Rule 10 checks structural and reducer-behavioral alignment (`organs.yaml` <-> `arcs.py` <-> `fold()`) offline, and host cron (`check_substrate_ladder_liveness.py`) now surfaces active deferrals and alerts on expired `until:` dates, but no host watcher yet checks per-kind live `temporal_self_arc` silence, post-retirement rows, or whether a linked GitHub `issue: <N>` on a `deferred_arc` is still open.
- Mitigation: Adding read-only per-kind `chronology_arcs` (N=14d), `folded`, `retired_kinds`, and GitHub open-issue checks to `scripts/check_substrate_ladder_liveness.py` is scoped into PR 2's deliverables in `docs/superpowers/specs/2026-12-27-mind-surface-integration-and-chronology-arcs-design.md`.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6003
