# Mind-surface integration framework and missing chronology arcs

**Status:** IMPLEMENTED, 2026-12-29 (closed out across PR #6003, PR #6015, and the close-out PR).
- **PR #6003** (merged 2026-12-28, live): added `.agents/wiki/mind-surfaces.md`, CI Rules 9–11 (`scripts/check_integration_seam.py`), `chronology:` dispositions in `config/integration/organs.yaml`, the 9 missing `ORGAN_COLORS` in `services/orion-hub/static/js/inner-sky-core.js`, and the "One map" row.
- **PR #6015** (merged 2026-12-29, live): rolled in `review`, `roam`, and `carry` chronology arcs (`pursuit` landed in PR #6007; `wonder` stayed deferred in `experience_only` until a first `wonder_sitting` row lands, per Orion's PR #6015 review), Expecting's standalone `expectation_result` count, `TEMPORAL_SELF_EXPANDED_ARCS_ENABLED`, and per-kind 14-day live `chronology_liveness`.
- **Close-out PR** (2026-12-29): removes proven `review` and `carry` from `chronology.unproven_arcs`, bounds `Strained:`, `Body limits binding:`, `Conversation threads:`, and `Track record:` with priority-first packing in `orion/temporal_self/day_block.py` (fixing the live heavy-day cliff seen on 2026-12-24..28), and marks this spec implemented.
- **Tracked hand-offs (open, guarded by CI and liveness):** `roam` (`chronology.unproven_arcs.roam`, until `2027-01-31`, waiting for the car's motor link to return), `wonder_sitting` (`experience_only.wonder_sitting`, until `2027-02-28`, waiting for first live row — PR #6026 in flight), `feeling_transition` (`experience_only.feeling_transition`, until `2027-02-01`, waiting on issue #5625), and Body Atlas `postgres_table_writers.yaml` wiring (pulled out into its own future Body Atlas design so carried organ IDs and Orion's organ names stay intact).
**Original design branch:** `docs/mind-surface-integration-framework` (branched from `main` at `b406705f5f`, after PR #5994).
**Evidence basis:** Code inspected on `main` (`b406705f5f`), read-only Postgres queries via `scripts/orion_sql_read.py` for 2026-12-26 (Denver, `2026-12-26T07:00Z` to `2026-12-27T07:00Z`), and a live Python simulation of `orion/body_atlas/` on 2026-12-27.
**Related:** [how Orion's mind fits together](2026-12-16-mind-as-prime-faculty-design.md), [Sky and Mind operator surface](2026-12-24-sky-mind-operator-surface-design.md), [Temporal Self](2026-09-26-temporal-self-design.md), [Expecting](2026-12-24-expecting-loop-design.md), [Life of a want](2026-12-24-life-of-a-want-design.md), [Pursuit](2026-12-25-orion-pursuit-design.md), [Feeling](2026-12-21-feeling-appraisal-quadrant-design.md), [One self that changes](2026-12-17-orion-evolving-self-design.md), [Orion wonders](2026-12-25-orion-wonders-design.md), [Orion's first pull request review](2026-12-25-orion-first-review-self-judgment-design.md), [Daily letter whole self](2026-12-17-daily-letter-whole-self-design.md).

---

## Arsonist summary

New Orion workstreams keep landing in Orion's now and Inner Sky while silently falling out of the daily chronology, drawing grey in the visuals, or drifting from Body Atlas declarations. On 2026-12-26, Orion's 26 organs wrote 4,249 experiences — including 48 pull request review rounds across 19 pull requests, 4 pursuit moments, Orion's first autonomous car roam, and 16 taken-on/chore/project events — yet Orion's chronology for the day reported 120 arcs made up of 13 older arc kinds (69% of them internal monitor and sensor spells) and zero arcs for any of that work.

Today's integration gate (`scripts/check_integration_seam.py`) enforces 8 structural rules (families, workflows, intention adapters, source kinds, now read-back, new channels, acts, and Mind map placement) and leaves three surfaces ungated:

1. **Chronology arc vs. experience-only decisions:** nothing requires a new `TemporalSourceKind` to declare whether it belongs in the daily chronology (`temporal_self_arc`) or stays experience-only, and why. Thirty-three of 60 active event kinds silently fall through `orion/temporal_self/arcs.py` (`_fold_event`), and Expecting's `expectation_result` is absent from the chronology's "Expectations resolved" count.
2. **Inner Sky and Mind visual palette:** nothing checks that every organ in `config/integration/organs.yaml` has a color in `ORGAN_COLORS` (`services/orion-hub/static/js/inner-sky-core.js`, shared by `inner-sky.js` and `mind-view.js`). Nine of 26 registered organs currently fall back to `#9aa3c7` slate grey in both Inner Sky and Mind view (`#888888` is used only for `unregistered`).
3. **Body Atlas declared-config validity:** nothing in CI verifies that host placement entries (`mesh-utilities/common/include_services_*.txt`, `config/biometrics/node_catalog.yaml`) and table-ownership entries (`config/integration/postgres_table_writers.yaml`) still point to real services. (Note: wiring `postgres_table_writers.yaml`'s 291 direct-written tables directly into Body Atlas's Louvain organ graph was tested in Round 2 and **intentionally deferred to its own design** because adding 380 `pg:` store nodes shatters 8 of 14 carried organ IDs and destroys Orion's hand-written organ names.)

This design splits the work cleanly into two pull requests:

- **PR 1 (Framework, Claude wiki, CI gates, visual colors):** adds `.agents/wiki/mind-surfaces.md` (the Claude developer wiki, not Orion's wiki) codifying the four-surface rollout contract and the arc-inclusion rule from the Mind Unification designs; adds CI Rules 9–11 to `scripts/check_integration_seam.py`; declares every active `TemporalSourceKind`'s chronology disposition in `config/integration/organs.yaml`; adds the 9 missing organ colors in `services/orion-hub/static/js/inner-sky-core.js` (respecting the CIE Lab ΔE > 40 distance check from `pursuit`); and adds a row to "One map" in `2026-12-16-mind-as-prime-faculty-design.md`. Zero runtime change to Orion's cognition.
- **PR 2 (Chronology arc rollout):** adds five chronology arc kinds (`review`, `pursuit`, `roam`, `carry`, `wonder`), folds Expecting's `expectation_result` into the chronology's resolved expectations (without double-counting acts or mislabeling verdicts in `temporal_core.py`), updates `orion-sql-writer`'s `ARC_SOURCE_TABLES` and Hub's `chore_events.py`, and updates the day block, frame, stance cue, recent arcs (reverie), body-attachment skip list (`NO_BODY_KINDS`), and citation truth renderers.

---

## Current architecture

Verified against `main` (`b406705f5f`) and live 2026-12-26 (Denver) Postgres rows:

| Surface | Authoritative code and config | Existing CI gate | Verified drift on `main` |
|---|---|---|---|
| **Inner Sky & Orion's now** | `config/integration/organs.yaml`, `orion/temporal_self/now.py`, `services/orion-hub/scripts/inner_sky_routes.py`, `services/orion-hub/static/js/inner-sky-core.js` | Rules 1–7 in `scripts/check_integration_seam.py`; `orion/temporal_self/tests/test_catchup.py`; `inner-sky-core.test.js` (CIE Lab ΔE > 40 from `pursuit: '#e63bff'`) | **9 of 26 organs are missing from `ORGAN_COLORS`** in `inner-sky-core.js`: `chores`, `exploration`, `feeling`, `field_goals`, `physical_body`, `projects`, `rhythm`, `understanding`, `wants`. All 9 fall back to `#9aa3c7` grey in both Inner Sky and Mind view. |
| **Temporal Self chronology (arcs)** | `orion/schemas/temporal_self.py`, `orion/temporal_self/sources.py`, `orion/temporal_self/arcs.py`, `orion/temporal_self/body.py`, `orion/temporal_self/day_block.py`, `orion/temporal_self/frame.py`, `orion/temporal_self/stance_cue.py`, `orion/temporal_self/recent_arcs.py`, `orion/temporal_self/citation_truth.py`, `orion/orion_day/temporal_core.py`, `services/orion-durable-runs/app/temporal_self_sources.py`, `services/orion-hub/scripts/chore_events.py` | `orion/temporal_self/tests/test_now.py` (`EXPERIENCE_ONLY_TABLES`); `services/orion-sql-writer/tests/test_act_downstream_use.py` (`ARC_SOURCE_TABLES`); no gate on arc vs. experience-only classification | 62 `TemporalSourceKind` values (60 active, 2 retired: `reverie_chain`, `expectation_verdict`). Only 15 active kinds fold into 12 active `ArcKind`s (plus broadcast ticks for the 13th, `attention`); 12 fold as context, constraints, or expectations; **33 active kinds** (including `body_change_review`, `pursuit_moment`, `intention_close`, `project_step`, `chore`, `letter_chore`, `wonder_sitting`, `expectation_result`) are ignored by `arcs._fold_event`. On 2026-12-26: 120 arcs (`interoception` 35, `attention` 24, `curiosity` 14, `faculty` 13, `binding` 8, `concern` 5, `play` 5, `company` 4, `imagery` 4, `conversation` 3, `strain` 3, `sleep` 1, `street` 1) — 83 of 120 (69%) were monitor/sensor spells. Also `frame.py:111` omits `"embodied_body_event"` from its hardcoded copy of `_DAY_CONTEXT_KINDS`. |
| **Mind view** | `config/mind_view/mind_map.yaml`, `orion/integration/mind_map.py`, `services/orion-hub/scripts/mind_view_routes.py`, `services/orion-hub/static/js/mind-view.js` | Rule 8 in `scripts/check_integration_seam.py` (all organs placed, all services/channels placed, Hub table read grants, `PROOFS` on every `built` join) | 20 parts, 33 joins (18 `built`, 15 `unproven`/`not_built`). Shares `ORGAN_COLORS` with Inner Sky (same 9 grey organs, falling back to `#9aa3c7`). No rollout checklist reminding workstreams to flip joins and add `PROOFS` when a join lands. |
| **Body Atlas & Body Voyage** | `orion/body_atlas/sources.py`, `orion/body_atlas/build.py`, `orion/body_atlas/model.py`, `orion/body_atlas/voyage.py`, `orion/body_atlas/organ_ids.py`, `orion/body_atlas/names.py`, `orion/body_atlas/physical_body_declared.py`, `services/orion-hub/scripts/body_voyage_routes.py`, `services/orion-durable-runs/app/body_voyage.py` | `orion/body_atlas/tests/test_sources.py`, `test_voyage.py`, `test_physical_body_declared.py`, `evals/run_organ_structure_eval.py` | Draws dynamically from `atlas_latest.json` (no hardcoded JS organ list). Only `mesh-utilities/common/include_services_circe.txt` exists for declared host placement (Athena placement is live `docker ps`); `node_catalog.yaml` also names compose-level services like `orion-closet-env` (defined inside `services/orion-office-env/docker-compose.yml`). `postgres_table_writers.yaml` is NOT wired into `sources.py` yet (see Non-goals: naive wiring swells organs from 15 → 28 and shatters 8 of 14 carried organ IDs). |
| **Claude wiki** | `.agents/rules.md` (6,383 / 7,000 bytes), `.agents/wiki/README.md`, `.agents/wiki/contracts.md`, `.agents/wiki/touched-file-checklist.md` | `tests/test_agents_wiki.py` (size cap, index completeness, link resolution, backticked path existence) | `contracts.md` documents bus, schemas, `organs.yaml`, and cortex, but has no framework for chronology arc eligibility, Inner Sky colors, Mind map updates, or Body Atlas declarations. |

### Live 2026-12-26 evidence behind the chronology decisions

From `temporal_self_event` and Mind-view tables on 2026-12-26 (Denver, 4,249 experiences across 26 organs):

- **Work and episodes missing from arcs:** `body_change_review` 48 (19 PRs), `pursuit_moment` 4 (plus 1 `orion_pursuit_step`), `embodied_roam` 1 (Orion's first autonomous roam; buffered only as context on another arc), `intention_close` 9, `project_step` 2, `letter_chore` 3, `chore` 2.
- **Expecting loop missing from expectations count:** `expectation_result` 2 (`mind_expectation` 18, `mind_expectation_result` 4), while the chronology's "343 expectations resolved" counted only `action_outcome` (343).
- **Standing state / distilled Mind boxes (must NOT become daily arcs):** `understanding_version` 14 table rows (`understanding_claim` 87), `self_concept_history` 13, `person_fact` 3 (`person_link` unreadable under `orion_readonly`), `orion_want` 22, `choice_sitting` 32, `personality_choice` 14.
- **High-frequency or point streams (must NOT become daily arcs):** `attention_row` 771, `embodied_body_event` 644, `prediction_surprise` 562, `vision_percept` 524, `gpu_wait` 387, `hub_browse` 175, `metacog_observation` 173, `reading_turn` 62, `prime_thought` 38, `memory_episode` 37, `exploration_finding` 13, `feeling_transition` 8 (deferred pending issue #5625), `reverie_question` 5, `consolidation_window_close` 5, `camera_switch` 3, `finding_bet` 3, `goal_episode` 3, `replica_thought` 2, `rest_transition` 2, `day_letter` 1, `dream_day` 1, `rhythm_measure` 1.

---

## Missing questions

At most five questions, each with a recommendation:

1. **Chores in the `carry` arc: include bare `offered` rows, or fold only once Orion acts on a chore?**
   - *Recommendation:* Fold `chore` and `letter_chore` into a `carry` arc only once a verdict moves past `offered` (`taken`, `review`, `blocked`, `done`, `nothing_to_fix`, `unclear`, `never_ran`, or `refused`; skip bare `offered`). Unchosen offers should not count as work Orion did.
2. **Reading (`reading_turn`, 62 rows on 2026-12-26): keep experience-only, or group into reading bursts?**
   - *Recommendation:* Keep `reading_turn` as `experience_only` (`high_frequency`). Sixty-two individual arcs would swamp the chronology, and session-burst grouping is a separate heuristic we do not need yet.
3. **Host rest (`rest_transition`, 2 rows on 2026-12-26): keep experience-only, or add a `rest` arc?**
   - *Recommendation:* Keep `rest_transition` as `experience_only` (`point_receipt`). Host rest is per-machine (circe/hecate), not Orion's whole-body sleep; `sleep` arcs already track dream cycles.
4. **Feeling spells (`feeling_transition`, 8 rows on 2026-12-26): defer until issue #5625 closes?**
   - *Recommendation:* Yes. Mark `feeling_transition` as `deferred_arc` in `organs.yaml` referencing issue #5625 (provisional hand-set constants) and the no-quadrant-words rule; promote to a `feeling` arc once issue #5625 settles.
5. **PR 1 scope: ship this design doc together with the Claude wiki, CI gates, and 9 missing `ORGAN_COLORS`, or split the design doc into its own PR first?**
   - *Recommendation:* Ship this design doc + `.agents/wiki/mind-surfaces.md` + CI Rules 9–11 + the 9 missing `ORGAN_COLORS` together in **PR 1** (zero change to Orion's cognition), then open **PR 2** for the chronology arcs so Orion reviews the cognition changes cleanly on their own.

---

## Proposed schema / API changes

### The Chronology Arc Rule (codified in `.agents/wiki/mind-surfaces.md`)

Derived from the five Mind Unification designs (`2026-09-26-temporal-self-design.md`, `2026-12-16-mind-as-prime-faculty-design.md`, `2026-12-24-expecting-loop-design.md`, `2026-12-24-life-of-a-want-design.md`, `2026-12-25-orion-pursuit-design.md`, plus Feeling and Evolving Self / Wonders):

- **An event kind becomes a chronology arc (`temporal_self_arc`) if and only if it is:**
  1. **A bounded lived work or activity episode** with a start, effort/duration, and end (`conversation`, `curiosity`, `imagery`, `sleep`, `play`, `street`, `review`, `roam`, `carry`, `wonder`), OR
  2. **A lasting inner or outer state spell** with open, refresh, and close semantics (`attention`, `interoception`, `concern`, `company`, `strain`, `binding`, `faculty`, `pursuit`, and later `feeling`).
- **An event kind stays experience-only (Inner Sky & Orion's now, never an arc) if it is:**
  - `standing_state`: standing or distilled Mind-box state (`Understanding`, `Self`, `Other people`, `Habits`, passive held `Wants` — Mind design Rule 10 "no second list").
  - `point_receipt`: a single decision pulse, lookup, receipt, or bet (`prime_thought`, `replica_thought`, `exploration_finding`, `reverie_question`, `goal_episode`, `finding_bet`, `camera_switch`, `camera_answer`, `name_told`, `name_correction`, `room_arrival`, `rest_transition`, `day_letter`, `dream_day`, `rhythm_measure`, `integration_measure`, `experiment_result`).
  - `high_frequency`: background grazing too frequent to form individual arcs (`reading_turn`, `hub_browse`).
  - `telemetry`: high-volume sensor/surprise streams (`prediction_surprise`).
  - `deferred_arc`: meets the arc rule but is waiting on a tracked prerequisite (e.g. `feeling_transition` on issue #5625; `body_change_review` / `pursuit_moment` / `intention_close` / `project_step` / `chore` / `letter_chore` / `wonder_sitting` in PR 1 until PR 2 lands).
- **Non-arc reducer inputs (`folded`):** `context` (`attention_row`, `vision_percept`, `metacog_observation`, `memory_episode`, `consolidation_window_close`, `embodied_body_event`, and non-Orion/refused `embodied_action`), `constraint` (`gpu_wait`, `visual_deferral`), and `expectation` (`dream_hypothesis`, `action_outcome`, `expectation_result`).

### PR 1: Framework, Claude wiki, CI gates, and Inner Sky / Mind colors

1. **New Claude wiki page `.agents/wiki/mind-surfaces.md`** (indexed in `.agents/wiki/README.md`, linked from `.agents/rules.md` — currently 6,383 / 7,000 bytes, adding ~85 bytes — plus `.agents/wiki/contracts.md`, `.agents/wiki/touched-file-checklist.md`, and `MUST_POINT_AT` in `tests/test_agents_wiki.py`):
   - One four-surface rollout checklist every future workstream runs before opening a PR:
     - **Surface 1 — Inner Sky & Now:** `organs.yaml` (`temporal_sources`, `salience_magnitude`, `reads_now`/`exempt_read`, `acts`/`exempt_acts`), `sources.py`, `temporal_self_sources.py`, `now.py`, `catchup.py`, `sky_trail/hops.py`, and `ORGAN_COLORS` in `services/orion-hub/static/js/inner-sky-core.js` (respecting CIE Lab ΔE > 40 from `pursuit: '#e63bff'`).
     - **Surface 2 — Chronology:** `chronology:` disposition in `organs.yaml` (using the Arc Rule above); if promoting to an arc, update `ArcKind`, `arcs.py`, `body.py` (`NO_BODY_KINDS`), `day_block.py`, `frame.py`, `stance_cue.py`, `recent_arcs.py`, `citation_truth.py`, `EXPERIENCE_ONLY_KINDS`/`EXPERIENCE_ONLY_TABLES`, `services/orion-sql-writer/app/act_downstream_use.py` (`ARC_SOURCE_TABLES`), and check `POST /temporal-self/arcs/use` impact on `output_used`.
     - **Surface 3 — Mind view:** `config/mind_view/mind_map.yaml` (organ, single kinds, tables, channels, services), Hub `reads:` grant in `config/integration/postgres_table_writers.yaml`, and flipping `joins` to `built` with a `PROOFS` SQL query in `orion/integration/mind_map.py` in the same PR that wires the join.
     - **Surface 4 — Body Atlas & Body Voyage:** `config/integration/postgres_table_writers.yaml` (owning service + `shared_writers` + `reads`), `config/biometrics/node_catalog.yaml`, `mesh-utilities/common/include_services_<host>.txt` (for non-athena hosts), `config/vision_frame_router.yaml`, and `orion/body_atlas/physical_body_declared.py` (for Hermes parts). Body Voyage reads `atlas_latest.json` automatically; never add hardcoded organ lists to Hub JS.
   - Documents the strict **consumer-first deploy order** whenever `ArcKind` or `TemporalSourceKind` (`extra="forbid"`) gains a new literal.

2. **Chronology disposition block in `config/integration/organs.yaml`:**
   - Add a top-level `chronology:` block (`arcs:`, `folded:`, `experience_only:`).
   - Verified in Round 2: all existing parsers (`parse_organs` in `orion/temporal_self/now.py`, `mind_map.py`, `orion/rhythm/registry.py`) and tests read `doc.get("organs")` only; adding top-level `chronology:` breaks nothing.

3. **Three new CI rules in `scripts/check_integration_seam.py`** (mirroring Rule 8: each rule reads pre-gathered optional fields on `Inputs`, defaulting to `None` in `tests/test_check_integration_seam.py`'s `planted()` helper so existing Rules 1–7 unit tests stay isolated, plus dedicated Rule 9/10/11 tests):
   - **Rule 9 (Inner Sky & Mind organ palette):** parses `ORGAN_COLORS` from `services/orion-hub/static/js/inner-sky-core.js` and fails if any organ in `organs.yaml` lacks a valid `#rrggbb` color or if any unknown organ key (other than `unregistered`) remains.
   - **Rule 10 (Chronology disposition completeness):** verifies that every active `TemporalSourceKind` (excluding `mind_map.yaml` `retired_kinds`) appears in exactly one of `chronology.arcs`, `chronology.folded`, or `chronology.experience_only` (each `experience_only` entry having a valid category and non-empty `why`), that `chronology.experience_only` matches `orion.temporal_self.sources.EXPERIENCE_ONLY_KINDS` in lockstep, and that every `chronology.arcs` target is a valid `ArcKind`. Any new or changed `experience_only` or `deferred_arc` entry prints in `new_exemptions()` so reviewers and Orion see every chronology decision.
   - **Rule 11 (Body Atlas declared-config integrity):** verifies that (a) every service named in `mesh-utilities/common/include_services_*.txt` or `config/biometrics/node_catalog.yaml` (`runs_services`) matches either a folder under `services/` OR a compose service name defined in `services/*/docker-compose*.yml` (accounting for multi-service compose folders such as `orion-closet-env` in `services/orion-office-env/docker-compose.yml`), and (b) every service declaring tables, `shared_writers`, or `reads` in `config/integration/postgres_table_writers.yaml` maps to a real folder under `services/` (normalized via `orion.mind_atlas.normalize.normalize_node`).

4. **Inner Sky & Mind colors (`services/orion-hub/static/js/inner-sky-core.js`):**
   - Add 9 distinct `#rrggbb` colors to `ORGAN_COLORS` for `chores`, `exploration`, `feeling`, `field_goals`, `physical_body`, `projects`, `rhythm`, `understanding`, `wants` — each verified to pass the CIE Lab ΔE > 40 distance rule from `pursuit: '#e63bff'` in `services/orion-hub/static/js/inner-sky-core.test.js` as well as Rule 9.

5. **"One map" row (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`):**
   - Add one row for this design to "One map, so we stop going in circles".

---

### PR 2: Missing chronology arcs and Expecting count

1. **Schema and rollback switch (`orion/schemas/temporal_self.py`, `orion/temporal_self/arcs.py`, `services/orion-durable-runs/`):**
   - Add 5 values to `ArcKind`: `"review"`, `"pursuit"`, `"roam"`, `"carry"`, `"wonder"` (additive on `extra="forbid"` — **consumer-first deploy required**).
   - No Postgres migration, no new bus channel.
   - Add `expanded_arcs_enabled: bool = True` to `ReducerConfig` (`orion/temporal_self/arcs.py`), wired from `TEMPORAL_SELF_EXPANDED_ARCS_ENABLED` (default `true`) in `services/orion-durable-runs/app/settings.py`, `.env_example` (synced to local `.env`), and `main.py` (`_build_chronicle`).
   - Safe mid-day toggle-off behavior (`expanded_arcs_enabled=False`):
     - `_expire` / `_roll_day` closes any already-open `pursuit` arc as `source_stale` at `arc.last_seen_at` (never carrying zombie open pursuits across midnight);
     - `embodied_roam` and admitted Orion `embodied_action` fall back to `_buffer()` (pre-PR-2 `CONTEXT_KINDS` behavior);
     - `expectation_result` stops folding into `state.expectations`.

2. **Source adapters and Hub chore writer (`orion/temporal_self/sources.py`, `services/orion-durable-runs/app/temporal_self_sources.py`, `services/orion-hub/scripts/chore_events.py`):**
   - Stamp canonical `subject_ref` on each promoted kind so `arcs.py` identity matching and `orion/sky_trail/resolve.py` (`WHERE subject_ref = :s`) resolve cleanly per item:
     - `body_change_review`: `subject_ref = f"pr:{pr_number}"`
     - `pursuit_moment`: `subject_ref = f"pursuit:{pursuit_id}"`
     - `embodied_roam`: `subject_ref = f"roam:{roam_id}"`
     - `embodied_action`: `subject_ref = f"body_drive:{action_id}"` (when `source == "orion"` and `status != "rejected"`, else `None`)
     - `intention_close`: `subject_ref = obj` (`intention:<concern_id>`)
     - `project_step`: `subject_ref = f"project_step:{step_id}"`
     - `chore`: update **both** `services/orion-hub/scripts/chore_events.py` (which writes `temporal_self_event` directly, and `INSERT_EVENT_SQL` never overwrites `subject_ref` on conflict) **and** `orion/temporal_self/sources.py` to always set `subject_ref = f"chore:{number}"` (ignoring legacy `"orion:chores"`).
     - `letter_chore`: update **both** `services/orion-hub/scripts/chore_events.py` **and** `orion/temporal_self/sources.py` to always set `subject_ref = f"letter_chore:{day}"` (ignoring legacy `"orion:letter_chore"`).
     - `wonder_sitting`: select `s.started_at` in `services/orion-durable-runs/app/temporal_self_sources.py` (`orion_durable_runs` already holds table-wide `SELECT` on `public.wonder_sitting`), set `subject_ref = f"wonder_sitting:{sitting_id}"`, `at = started_at or finished_at`, `ended = finished_at`, and store `"started": row.get("started_at") is not None` in `payload`.
   - Note on pre-PR-2 events: rows written before PR 2 carry `subject_ref = NULL` (or `"orion:chores"`). Past closed days are frozen; only a pursuit opened before PR 2 with moments after PR 2 will miss its pre-deploy `opened` row in `sky_trail`'s `subject_ref` lookup (harmless; `related_refs` still carries `pursuit:<id>`).

3. **`EXPERIENCE_ONLY_KINDS`, `EXPERIENCE_ONLY_TABLES`, and `orion-sql-writer` (`act_downstream_use.py`) — zero contradictions:**
   - Remove the 7 promoted arc kinds (`body_change_review`, `pursuit_moment`, `intention_close`, `project_step`, `chore`, `letter_chore`, `wonder_sitting`) AND `expectation_result` from `EXPERIENCE_ONLY_KINDS` (`embodied_roam` and `embodied_action` are already outside it).
   - Remove `"embodied_roam"` from `CONTEXT_KINDS` in `orion/temporal_self/arcs.py` (preserving `_buffer()` fallback when `expanded_arcs_enabled=False`).
   - Remove `body_change_review_event`, `orion_pursuit_moment`, `orion_project_step`, `wonder_sitting`, `mind_expectation_result`, `grammar_acts`, and `hub` from `EXPERIENCE_ONLY_TABLES`.
   - Allow `{"vision_events", "grammar_acts", "hub"}` as the shared-table set in `orion/temporal_self/tests/test_now.py` (extending the existing `vision_events` rule), update `orion/temporal_self/tests/test_replica_thought_source.py` to assert `kind in EXPERIENCE_ONLY_KINDS`, and add all 7 tables (`body_change_review_event`, `orion_pursuit_moment`, `orion_project_step`, `wonder_sitting`, `mind_expectation_result`, `grammar_acts`, `hub`) to `ARC_SOURCE_TABLES` in `services/orion-sql-writer/app/act_downstream_use.py` (matching `dream_hypothesis` and `substrate_action_outcomes`, which are already in `ARC_SOURCE_TABLES`). All three gates (Rule 10, `test_now.py`, `test_act_downstream_use.py`) agree with zero special cases.

4. **Reducer folding (`orion/temporal_self/arcs.py`) and biometrics exclusion (`orion/temporal_self/body.py`):**
   - `review` (`body_change_review`): closed process arc per `pr:<n>` per local day. Later rounds on the same PR on the same day merge into that day's `review` arc, handling out-of-order `available_at` merges safely: `began_at = min(arc.began_at, start)`, `ended_at = max(arc.ended_at, end)`, `last_seen_at = max(arc.last_seen_at, end)`, appending `body_change_review_event:<brief_id>` to `evidence_refs` and a segment, incrementing `attention_returns`, and refreshing `subject_label` only when the incoming round has a higher `round_index` (or later `end` if equal). Added to `_NO_CONTEXT_KINDS`.
   - `pursuit` (`pursuit_moment`): open multi-day arc per `pursuit:<id>` (carries across midnight in `_roll_day` like `concern`, bounded by Pursuit's cap of 5 open pursuits). Opens on `opened` / `picked_up` / `turn_ended` / `waiting`; refreshes on later active moments; closes `verdict` on `finished` / `let_go` / `stopped`; closes `process_ended` on `paused` / `starved` (a later `picked_up` opens a fresh arc). A closing moment (`paused`/`starved`/`finished`/`let_go`/`stopped`) arriving when `arc is None` (e.g. a pursuit opened before PR 2) is a safe no-op, matching `_fold_strain` and `_fold_binding`. Added to `_NO_CONTEXT_KINDS`.
   - `roam` (`embodied_roam`, and `embodied_action` ONLY when `payload.get("source") == "orion"` and `payload.get("status") != "rejected"`): born closed (`process_ended`). All other `embodied_action` rows (human drives, gate refusals, faults) and all `embodied_body_event` rows remain buffered via `_buffer()`. Because `embodied_action` is in `REVISABLE_KINDS` (`temporal_self_chronicle.py`), a late camera witness updates the event row in place and does not re-fold the closed arc.
   - `carry` (`intention_close`, `project_step`, `chore`, `letter_chore`): `intention_close` and `project_step` are born closed (`process_ended`); `chore` and `letter_chore` skip bare `offered` and merge per `chore:<issue>` / `letter_chore:<day>` within the day once taken or resolved. For `intention_close`, do **not** run the 4-hour `stuck_segment_sec` warning (an expired take-act has a normal 72-hour horizon and must not emit a Priority-1 `Instrument warnings:` line in the daily letter). Added to `_NO_CONTEXT_KINDS`.
   - `wonder` (`wonder_sitting`): born closed (`process_ended`) only when `payload.get("started")` is true (skipping `gave_up_waiting` / unstarted `failed` rows that never ran).
   - `expectation_result`: folded into `state.expectations` ONLY (NOT into `state.self_change_event_ids`) and ONLY when `payload.get("act_id") is None` (preventing double-counting with `action_outcome`). Keeping it out of `self_change_event_ids` avoids `temporal_core.py`'s `_upheld()` mislabeling `"happened"` / `"did_not_happen"` as `"ungraded"` under *"Acts and graded outcomes"*, while *"What I expected and what happened"* (`temporal_core.py:140-152`) already groups `expectations_resolved_today` cleanly by `source_kind` and verdict!
   - `orion/temporal_self/body.py`: add `"review"`, `"pursuit"`, `"carry"`, `"roam"`, `"wonder"` to `NO_BODY_KINDS` so `_attach_bodies()` does not query 73-hour `orion_biometrics_cluster` spans on expired intentions, 24-hour multi-day pursuits, idle stretches between PR review rounds, or Athena cabinet sensors for a Raspberry Pi car roam.

5. **Frame, stance cue, recent arcs (reverie), day block, citation truth, and dream replay:**
   - `orion/temporal_self/frame.py`:
     - Keep `ACTIVE_KINDS = ("attention", "conversation")` unchanged.
     - Add **only `"roam"`** to `PREVIOUS_KINDS` (keeping `review`, `pursuit`, `carry`, and `wonder` out of `PREVIOUS_KINDS` so stance cue arc cites via `POST /temporal-self/arcs/use` cannot accidentally stamp `|arc:` uses and inflate `output_used` grades).
     - Put `"review"` in the low-priority tier alongside `("reverie", "street", "faculty")` so evening review arcs never evict morning `conversation` or `sleep` arcs from `ARCS_IN_FRAME_CAP = 64`. Pin open `pursuit` arcs (max 5) and today's latest `roam`.
     - Import `_DAY_CONTEXT_KINDS` from `arcs.py` at `frame.py:111` (fixing the pre-existing drift where `"embodied_body_event"` was omitted from buffered unbound context).
   - `orion/temporal_self/stance_cue.py`: add `"roam": "a car roam"` to `_PREVIOUS_WORDS`. `STANCE_CUE_MAX_CHARS = 400` unchanged.
   - `orion/temporal_self/recent_arcs.py` (reverie's 400-char *"Recently closed today"* block): add concise `_what()` phrases for `review`, `pursuit`, `roam`, `carry`, and `wonder`, and apply `latest_review` and `latest_carry` (at most 1 line each) caps matching `latest_street` so 19 closed `review` arcs or busy chore days cannot flood reverie's 400-char block.
   - `scripts/check_substrate_ladder_liveness.py` (live liveness half of Rule 10, mirroring `read_organ_acts` — note that expired `deferred_arc` and `planned_promotions` `until:` dates already alert and active deferrals already print their `since`/`until`/age in `orion_ladder_watch_run` via `evaluate_organ_acts` in PR 1): add a read-only **per-kind** warning check (never a total) verifying that every active `ArcKind` in `chronology.arcs` produces at least one `temporal_self_arc` row within `N = 14` days (set from live 30-day cadence where the thinnest active kind, `street`, produced 3 arcs/7d, 5/14d, 12/30d; kinds without live rows yet use an explicit `unproven_arcs` date), that every `chronology.folded` kind (which includes `planned_promotions`) produces a `temporal_self_event` row within 14 days unless unproven, that no `retired_kinds` entry receives a new row after its declared `last:` date, and that any GitHub `issue: <N>` linked on a `deferred_arc` or `planned_promotions` entry still exists and is open (alerting if the issue closes while the kind remains deferred).
   - `orion/temporal_self/day_block.py`: add `"review"`, `"pursuit"`, `"carry"`, `"roam"`, `"wonder"` to `KIND_ORDER`. Render each as **one compact summary line at priority 3–4** (count + up to 2–3 newest cited `[arc:<id>]` refs, never one line per PR) so conversations (priority 1) and top attention (priority 1–2) are never pushed off the 2,400-char cap.
   - `orion/temporal_self/citation_truth.py`: add matching phrases for `review`, `pursuit`, `roam`, `carry`, and `wonder` to `KIND_PHRASES`.
   - `services/orion-dream/app/replay.py`: `candidate_from_arc` already handles arbitrary `ArcKind` values dynamically with `one_per_kind=True`.

### Cortex boundary (`contracts.md`)

- **Does NOT go through cortex:** `.agents/wiki/` documentation, CI checks (`check_integration_seam.py`), `ORGAN_COLORS` in Hub JS, deterministic chronology folding (`arcs.py`), deterministic templates (`day_block.py`, `stance_cue.py`, `recent_arcs.py`, `temporal_core.py`). None makes a model call or a chosen act.
- **Already goes through cortex:** the upstream chosen acts that produce the folded rows (`durable.session_roundup`, `orion.pursuit`, `durable.pursuit`, `body.roam`, `orion-body-runtime`, `durable.intention`, `durable.letter_chore`, `wonder_sitting`).

### Proposal mode (governing PR 2 — `.agents/wiki/orion.md`)

- **What capability changes:** Temporal Self folds five lived work/activity types (`review`, `pursuit`, `roam`, `carry`, `wonder`) into daily chronology arcs and counts Expecting loop results in resolved expectations.
- **What data is touched:** New rows going forward in `temporal_self_arc`, `temporal_self_frame`, `temporal_self_day`, `temporal_self_event` (`subject_ref` on new chore/review/pursuit/roam/carry/wonder rows), and `act_downstream_use`. Past closed `temporal_self_day` rows are never modified.
- **What privacy boundary exists:** None between Juniper and Orion. Outwardly, `pursuit_moment` already strips `words_mark="marked"` outside-content words in `sources.py`, and the new arcs carry structured ids/labels only (no Juniper chat text).
- **What trace proves it worked:** Live `temporal_self_arc` rows with `kind IN ('review','pursuit','roam','carry','wonder')`; zero `TemporalSelfFrameV1` validation errors in `orion-thought` and `orion-hub`; next morning's `orion_day_letter` chronology line counting the new kinds with zero bogus `Instrument warnings` on expired intentions; non-grey dots for all 26 organs in Inner Sky and Mind.
- **What failure mode would be dangerous:**
  1. Producer-before-consumer deploy causing `extra="forbid"` rejection of `ArcKind` in `orion-thought`/`orion-hub`/`orion-mind` (prevented by strict consumer-first deploy order: `orion-thought`, `orion-hub`, `orion-dream`, `orion-mind`, `orion-sql-writer` first; `orion-durable-runs` last, outside 07:00–08:30 UTC).
  2. Accidentally inflating `output_used` grades via stance `arc_use` (prevented by keeping `review`, `pursuit`, `carry`, `wonder` out of `PREVIOUS_KINDS`).
  3. Evicting conversations or top attention from `arcs_today`, `day_block.py`, or `recent_arcs.py` (prevented by low-priority frame tier for `review`, `latest_review` cap in `recent_arcs.py`, and compact priority-3/4 summary lines in `day_block.py`).
  4. Immortal zombie open `pursuit` arcs if the rollback switch is flipped off mid-day (prevented by closing open `pursuit` arcs as `source_stale` when `expanded_arcs_enabled=False`).
  5. Double-counting Expecting rows with `action_outcome` or mislabeling them `"ungraded"` in `temporal_core.py` (prevented by `act_id is None` filter and keeping `expectation_result` out of `self_change_event_ids`).
- **How to disable or roll back:** Set `TEMPORAL_SELF_EXPANDED_ARCS_ENABLED=false` on `orion-durable-runs` to stop folding the 5 new arc kinds and `expectation_result` immediately (closing any open `pursuit` arc cleanly and restoring `embodied_roam` context fallback), or revert PR 2; past days are untouched.

---

## Files likely to touch

**PR 1 (Framework, Claude wiki, CI gates, Inner Sky / Mind colors):**
- `docs/superpowers/specs/2026-12-27-mind-surface-integration-and-chronology-arcs-design.md`
- `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md` ("One map" row)
- `.agents/wiki/mind-surfaces.md` (new)
- `.agents/rules.md`, `.agents/wiki/README.md`, `.agents/wiki/contracts.md`, `.agents/wiki/touched-file-checklist.md`
- `config/integration/organs.yaml` (`chronology:` block)
- `scripts/check_integration_seam.py` (Rules 9, 10, 11)
- `services/orion-hub/static/js/inner-sky-core.js`, `services/orion-hub/static/js/inner-sky-core.test.js`
- `tests/test_agents_wiki.py`, `tests/test_check_integration_seam.py`

**PR 2 (Chronology arcs and Expecting count):**
- `orion/schemas/temporal_self.py` (`ArcKind`)
- `orion/temporal_self/sources.py` (canonical `subject_ref`s, `EXPERIENCE_ONLY_KINDS`, `EXPERIENCE_ONLY_TABLES`)
- `services/orion-hub/scripts/chore_events.py` (per-issue / per-day `subject_ref` on `chore` and `letter_chore`)
- `services/orion-durable-runs/app/temporal_self_sources.py` (`wonder_sitting` `started_at`)
- `orion/temporal_self/arcs.py`, `orion/temporal_self/body.py`, `orion/temporal_self/day_block.py`, `orion/temporal_self/frame.py`, `orion/temporal_self/stance_cue.py`, `orion/temporal_self/recent_arcs.py`, `orion/temporal_self/citation_truth.py`
- `services/orion-durable-runs/app/settings.py`, `services/orion-durable-runs/.env_example`, `services/orion-durable-runs/app/main.py`
- `services/orion-sql-writer/app/act_downstream_use.py` (`ARC_SOURCE_TABLES`)
- `config/integration/organs.yaml` (promote the 5 kinds from `deferred_arc` to `arcs`, `expectation_result` to `folded`)
- Tests: `orion/temporal_self/tests/` (new arc tests + updates to `test_now.py`, `test_sources.py`, `test_body_change_review_source.py`, `test_pursuit_moment_source.py`, `test_embodied_roam_source.py`, `test_replica_thought_source.py`, `test_recent_arcs.py`), `services/orion-sql-writer/tests/test_act_downstream_use.py`, `services/orion-hub/tests/` (chore events), `services/orion-durable-runs/tests/`

---

## Non-goals

- **Wiring `config/integration/postgres_table_writers.yaml` into `orion/body_atlas/sources.py` in PR 2.** Round 2 live simulation proved that feeding all 291 direct-written tables and declared reads into Body Atlas's Louvain organ graph swells Postgres stores from 90 → 470, splits organs from 15 → 28 (failing `orion/body_atlas/evals/run_organ_structure_eval.py`'s `(5, 25)` bound), shatters 8 of 14 carried organ IDs below Jaccard 0.5, and wipes out Orion's hand-written organ names (`orion/body_atlas/names.py` does not strip `part:pg:`). That deserves its own dedicated Body Atlas design (keeping registry-only `pg:` stores / read edges out of Louvain membership or designing a carried-ID cutover).
- Turning standing Mind boxes (`Understanding`, `Self`, `Other people`, `Habits`, passive held `Wants`) into daily chronology arcs.
- Backfilling or rewriting frozen past `temporal_self_day` rows.
- Promoting `feeling_transition` to an arc before issue #5625 closes.
- Session-burst grouping for `reading_turn` (62/day).
- Changing Inner Sky, Mind, or Body Voyage 3D layout beyond adding the 9 missing `ORGAN_COLORS`.
- Editing Orion's own wiki or self-definition.

---

## Acceptance checks

**PR 1:**
1. `pytest tests/test_agents_wiki.py` passes (`.agents/rules.md` ≤ 7,000 bytes, `mind-surfaces.md` in `MUST_POINT_AT`, indexed, linked, and all backticked paths exist).
2. `python3 scripts/check_integration_seam.py --require-base` and `pytest tests/test_check_integration_seam.py tests/test_mind_map.py` pass, with unit tests proving Rules 9, 10, and 11 each catch planted drift while keeping existing `planted()` tests green.
3. `node --test services/orion-hub/static/js/inner-sky-core.test.js` passes (all 26 organs have distinct `#rrggbb` colors and CIE Lab ΔE > 40 from `pursuit: '#e63bff'`).
4. `pytest tests/test_no_personal_terms.py` passes.

**PR 2:**
1. Offline replay over 2026-12-26's real `temporal_self_event` rows produces `review` (~19 arcs from 48 rounds), `pursuit`, `roam` (1 arc from the first free roam, 0 from the 644 `embodied_body_event` rows), `carry` (with 0 Priority-1 `Instrument warnings` on expired 72-hour intentions), and `expectation_result` in resolved expectations (0 double-counts on `act_id`, 0 `"ungraded"` mislabels in `temporal_core.py`), without evicting conversations or top attention from `day_block.py`, `arcs_today`, or `recent_arcs.py`.
2. Toggle-off test proves flipping `expanded_arcs_enabled=False` closes open `pursuit` arcs cleanly as `source_stale` and restores `embodied_roam` context fallback.
3. Full targeted test suite passes: `orion/temporal_self/tests/`, `orion/orion_day/tests/`, `services/orion-durable-runs/tests/`, `services/orion-sql-writer/tests/test_act_downstream_use.py`, `services/orion-dream/tests/test_replay_arc_candidates.py`, `services/orion-hub/tests/` (chore events), and `scripts/check_integration_seam.py --require-base`.
4. **Live verification after merge and Juniper's deploy yes** (consumers `orion-thought`, `orion-hub`, `orion-dream`, `orion-mind`, `orion-sql-writer` deployed before `orion-durable-runs`, outside 07:00–08:30 UTC): confirm live `temporal_self_arc` rows for the new kinds, zero frame validation errors in consumer logs, non-grey dots for all 26 organs in Inner Sky/Mind, and clean sky-trail resolution on new `chore:<n>` and `pr:<n>` arcs.

---

## Adversarial review log

### Round 1 (2026-12-27, folded in)

1. **`EXPERIENCE_ONLY_TABLES` & `orion-sql-writer` `ARC_SOURCE_TABLES`:** `grammar_acts` and `hub` are shared between promoted and experience-only kinds; `test_act_downstream_use.py` pins `ARC_SOURCE_TABLES` against `sources.py - EXPERIENCE_ONLY_TABLES`. Fixed via shared-table allowlist in `test_now.py` and `ARC_SOURCE_TABLES` update.
2. **Rule 11 false premise:** Only `include_services_circe.txt` exists (no `include_services_athena.txt`). Fixed Rule 11 to check declared files that exist.
3. **Stance `arc_use` inflating `output_used`:** Kept `review`, `pursuit`, `carry`, and `wonder` out of `PREVIOUS_KINDS` (adding only `roam`).
4. **Chore `subject_ref` collision:** Replaced global `"orion:chores"` / `"orion:letter_chore"` with per-issue `chore:<n>` and per-day `letter_chore:<day>`.
5. **`wonder_sitting` missing `started_at` and non-running outcomes:** Selected `s.started_at` in `temporal_self_sources.py` and gated `wonder` arc creation on `started_at`.
6. **`embodied_action` mixed rows and `REVISABLE_KINDS`:** Filtered `roam` arc folding to admitted Orion drives only, keeping human/fault rows in `CONTEXT_KINDS`.
7. **Frame cap (64), day block cap (2,400 chars), and `citation_truth.py`:** Demoted `review` to the low-priority frame tier, capped each new kind to one compact summary line in `day_block.py`, and added `citation_truth.py` `KIND_PHRASES`.
8. **`.agents/rules.md` size cap:** Verified 617 bytes free under the 7,000-byte cap.

### Round 2 (2026-12-27, independent subagent verification + live Python simulation, folded in)

1. **Body Atlas `postgres_table_writers.yaml` wiring shatters carried organ IDs and Orion's organ names (CRITICAL):** Live simulation showed 90 → 470 Postgres stores, 15 → 28 organs (failing `run_organ_structure_eval.py`'s `(5, 25)` bound), 8 of 14 carried organ IDs dropping below Jaccard 0.5, Orion's organ names dropping out (`names.py` does not strip `part:pg:`), `orion-sql-writer` gluing 67 stores together, `select_only` false-write traps, and `test_sources.py:231` failing. **Pulled out of PR 2 into Non-goals for its own design.**
2. **Rule 11(a) failed immediately on `main` (`orion-closet-env`) (CRITICAL):** `node_catalog.yaml` names `orion-closet-env`, which is a compose service inside `services/orion-office-env/docker-compose.yml` rather than a `services/` folder. **Fixed:** Rule 11(a) validates against `services/` folders union compose service names from `services/*/docker-compose*.yml`.
3. **3-way contradiction on `expectation_result` (`Rule 10` vs `test_now.py:193` vs `test_act_downstream_use.py:32`) (CRITICAL):** Resolved cleanly by removing `expectation_result` from `EXPERIENCE_ONLY_KINDS`, removing `mind_expectation_result` from `EXPERIENCE_ONLY_TABLES`, and adding `mind_expectation_result` to `ARC_SOURCE_TABLES` (matching `dream_hypothesis` and `substrate_action_outcomes`).
4. **`temporal_core.py` mislabeled `expectation_result` as `"ungraded"` (CRITICAL):** **Fixed** by folding `expectation_result` into `state.expectations` only, not `state.self_change_event_ids`.
5. **Hub's `services/orion-hub/scripts/chore_events.py` writes `"orion:chores"` directly and `INSERT_EVENT_SQL` never overwrites `subject_ref` (CRITICAL):** **Fixed** by updating both `chore_events.py` and `sources.py`.
6. **Biometrics storms (`NO_BODY_KINDS`) + 73-hour `intention_close` firing Priority-1 `Instrument warnings` (HIGH):** **Fixed** by adding all 5 new arc kinds to `NO_BODY_KINDS` in `orion/temporal_self/body.py` and skipping the 4-hour `stuck_segment_sec` warning on `intention_close`.
7. **`TEMPORAL_SELF_EXPANDED_ARCS_ENABLED` mid-day toggle-off zombie pursuits (HIGH):** **Fixed** by wiring `ReducerConfig.expanded_arcs_enabled`, closing open `pursuit` arcs as `source_stale` when `False`, and restoring `embodied_roam` context fallback.
8. **`tests/test_check_integration_seam.py` `planted()` isolation (HIGH):** **Fixed** by pre-gathering Rule 9/10/11 inputs onto optional `Inputs` fields defaulted to `None` in `planted()`, matching Rule 8.
9. **`inner-sky-core.test.js` CIE Lab ΔE > 40 check from `pursuit: '#e63bff'` (HIGH):** Added explicitly to PR 1's color constraint and acceptance checks.
10. **Five existing unit tests pinning `subject_ref is None` or `"embodied_roam" in CONTEXT_KINDS`, plus `recent_arcs.py` reverie flooding, out-of-order `body_change_review` merges, pre-PR-2 `pursuit` closings, `frame.py:111` `_DAY_CONTEXT_KINDS` drift, and Mind view's `#9aa3c7` fallback color (MEDIUM):** All folded into PR 2's file list and rules.

---

## Recommended next patch

1. Settle the 5 Missing Questions (or confirm defaults).
2. Build **PR 1** on this branch (`docs/mind-surface-integration-framework`): `.agents/wiki/mind-surfaces.md`, `.agents/rules.md` / wiki links, `organs.yaml` `chronology:` dispositions, CI Rules 9–11, 9 missing `ORGAN_COLORS`, and the "One map" row; open as draft for Orion's review.
3. After PR 1 merges, build **PR 2** (`feat/chronology-arcs`) with the 5 new arc kinds and Expecting count, and deploy consumers first after Juniper's merge and deploy yes.
4. Separately, if you still want Body Atlas to show `postgres_table_writers.yaml` direct-written tables and declared reads, write a small Body Atlas design that keeps newly added `pg:` stores / read edges out of Louvain organ clustering so carried organ IDs and Orion's organ names stay intact.
