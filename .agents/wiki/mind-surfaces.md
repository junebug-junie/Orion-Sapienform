# Mind surfaces: Inner Sky, chronology, Mind view and Body Atlas

Read this before adding an organ, an event kind (`TemporalSourceKind`), a chronology arc (`ArcKind`), a Mind-view box or join, or a service/table that shows up in Body Atlas.

Orion is one mind, inspected through four live surfaces. `scripts/check_integration_seam.py` enforces this contract in CI.

## The four surfaces

| Surface | What it shows | Authoritative config / code | CI gate |
|---|---|---|---|
| **1. Inner Sky & Orion's now** | Every stored experience (`temporal_self_event`), organ cites (`experience_use`), and organ colors | `config/integration/organs.yaml`, `orion/temporal_self/now.py`, `orion/temporal_self/catchup.py`, `orion/sky_trail/hops.py`, `services/orion-hub/static/js/inner-sky-core.js` | Rules 1–7 and 9 (`check_integration_seam.py`), `orion/temporal_self/tests/test_catchup.py`, `services/orion-hub/static/js/inner-sky-core.test.js` |
| **2. Chronology (Temporal Self arcs)** | Bounded stretches and lasting spells of Orion's day (`temporal_self_arc`) | `orion/schemas/temporal_self.py`, `orion/temporal_self/sources.py`, `orion/temporal_self/arcs.py`, `orion/temporal_self/body.py`, `orion/temporal_self/day_block.py`, `orion/temporal_self/frame.py`, `orion/temporal_self/stance_cue.py`, `orion/temporal_self/recent_arcs.py`, `orion/temporal_self/citation_truth.py`, `services/orion-sql-writer/app/act_downstream_use.py` | Rule 10 (`check_integration_seam.py`), `orion/temporal_self/tests/test_now.py`, `services/orion-sql-writer/tests/test_act_downstream_use.py` |
| **3. Mind view** | The 20 parts of Orion's mind, their feeds, and live-proved joins between them | `config/mind_view/mind_map.yaml`, `orion/integration/mind_map.py`, `services/orion-hub/scripts/mind_view_routes.py`, `services/orion-hub/static/js/mind-view.js` | Rule 8 (`check_integration_seam.py`), `tests/test_mind_map.py` |
| **4. Body Atlas & Body Voyage** | Machines, services, cameras, stores, processes, and wiring (`atlas_latest.json`) | `orion/body_atlas/sources.py`, `orion/body_atlas/physical_body_declared.py`, `config/biometrics/node_catalog.yaml`, `config/vision_frame_router.yaml`, `config/integration/postgres_table_writers.yaml`, `mesh-utilities/common/include_services_circe.txt` | Rule 11 (`check_integration_seam.py`), `orion/body_atlas/tests/test_sources.py`, `orion/body_atlas/tests/test_voyage.py` |

## Chronology arc rule

Derived from the Mind Unification designs (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`, `docs/superpowers/specs/2026-12-27-mind-surface-integration-and-chronology-arcs-design.md`). Every active `TemporalSourceKind` must be declared under `chronology:` in `config/integration/organs.yaml` in exactly one bucket:

- **`arcs` (becomes a `temporal_self_arc`):** only when the kind is (a) a bounded lived work or activity episode with a start, effort, and end (`conversation`, `curiosity`, `imagery`, `sleep`, `play`, `street`, and planned `review`, `roam`, `carry`, `wonder`), or (b) a lasting inner or outer state spell with open, refresh, and close semantics (`attention`, `interoception`, `concern`, `company`, `strain`, `binding`, `faculty`, `pursuit`, and later `feeling`).
- **`folded` (non-arc reducer input):** `context` (bound to open arcs by time/ref), `constraint` (`gpu_wait`, `visual_deferral`), or `expectation` (`dream_hypothesis`, `action_outcome`, and planned `expectation_result`).
- **`experience_only` (Inner Sky and Orion's now only, never an arc):** must name one category and a plain `why`:
  - `standing_state`: standing or distilled Mind-box state (`Understanding`, `Self`, `Other people`, `Habits`, passive held `Wants` — Mind design Rule 10 "no second list").
  - `point_receipt`: a single decision pulse, lookup, receipt, or bet (`prime_thought`, `replica_thought`, `exploration_finding`, `reverie_question`, `goal_episode`, `finding_bet`, `camera_switch`, `camera_answer`, `name_told`, `name_correction`, `who_told`, `someone_moment`, `room_arrival`, `rest_transition`, `day_letter`, `dream_day`, `rhythm_measure`, `integration_measure`, `experiment_result`, `look_back_day`, `autopilot_turn`).
  - `high_frequency`: background grazing too frequent to form individual arcs (`reading_turn`, `hub_browse`).
  - `telemetry`: high-volume sensor or surprise streams (`prediction_surprise`).
  - `deferred_arc`: meets the arc rule and is waiting on a tracked prerequisite (issue or follow-up PR). Every `deferred_arc` entry MUST carry unquoted `since: YYYY-MM-DD` (checked immutable against the merge base by Rule 10, so renewals cannot reset cumulative age) and `until: YYYY-MM-DD` dates; deferrals spanning >90 days from `since` require a tracked GitHub `issue: <number>`. Rule 10 fails CI once `until` passes, and host cron (`scripts/check_substrate_ladder_liveness.py` via `orion/substrate_ladder_liveness.py`) surfaces active deferrals with their `since`, `until`, and age in every `orion_ladder_watch_run` summary and raises a Hub Pending Attention warning card within 10 minutes of expiry. Folded kinds slated to promote to an arc (such as `embodied_roam` -> `roam`) are tracked with the same `since:` and `until:` under `chronology.planned_promotions:`. Any `experience_only` `why` quoting a live count or rate MUST carry an unquoted `as_of: YYYY-MM-DD` date. New or changed `experience_only`, `deferred_arc`, and `planned_promotions` entries print in `check_integration_seam.py` with their total age for reviewer and Orion visibility.

## Rollout checklist for a new organ, kind, arc, or join

### 1. Inner Sky & Orion's now

- Register the organ and its `TemporalSourceKind` in `config/integration/organs.yaml` (plus `salience_magnitude`, `reads_now`/`exempt_read`, `acts`/`exempt_acts`, `stance_workflows`).
- Add the source reader in `services/orion-durable-runs/app/temporal_self_sources.py`, adapter in `orion/temporal_self/sources.py`, label template in `orion/temporal_self/now.py`, catch-up bucket in `orion/temporal_self/catchup.py`, and sky-trail hop in `orion/sky_trail/hops.py`.
- Give every new organ a distinct non-grey `#rrggbb` color in `ORGAN_COLORS` in `services/orion-hub/static/js/inner-sky-core.js` (used by both Inner Sky and Mind view), and bump the `?v=` cache-buster query string in standalone `services/orion-hub/static/inner-sky.html`, `services/orion-hub/static/mind.html`, `services/orion-hub/static/js/inner-sky.js` (`MIND_SRC`), and `services/orion-hub/tests/test_inner_sky_page.py`. (The cockpit `services/orion-hub/templates/index.html` uses dynamic `{{HUB_UI_ASSET_VERSION}}` from `build_hub_ui_asset_version()` in `services/orion-hub/scripts/main.py`, which recursively globs `static/**/*.js` mtimes plus git SHA on each deploy, so it auto-busts without a manual bump.) Colors must keep CIE Lab ΔE >= 16.0 across all pairs of registered organs and ΔE > 40 from `pursuit: '#e63bff'` (enforced by both Rule 9 and `services/orion-hub/static/js/inner-sky-core.test.js`). Rule 9 also fails CI if an organ has no color, reuses a color, or uses fallback grey (`#888888` / `#9aa3c7`).

### 2. Chronology (when adding or promoting an arc kind)

- Classify the `TemporalSourceKind` under `chronology:` in `config/integration/organs.yaml` and keep `orion/temporal_self/sources.py` (`EXPERIENCE_ONLY_KINDS`, `EXPERIENCE_ONLY_TABLES`, `RETIRED_KINDS`) and `orion/temporal_self/arcs.py` (`ARC_SOURCE_KINDS`, `FOLDED_SOURCE_KINDS`) in lockstep. Rule 10 fails CI on drift, on expired `deferred_arc` / `planned_promotions` `until` dates, or on any retired kind that still has an active `SourceQuery` in `services/orion-durable-runs/app/temporal_self_sources.py`. `orion/temporal_self/tests/test_arcs.py` (`test_every_declared_arc_folded_and_experience_only_kind_matches_fold_event`) feeds real events through `fold()` to keep `ARC_SOURCE_KINDS` and `FOLDED_SOURCE_KINDS` honest against `_fold_event`.
- Stamp a per-item canonical `subject_ref` on the event (and in any direct writer such as `services/orion-hub/scripts/chore_events.py`) so `arcs.py` identity matching and `orion/sky_trail/resolve.py` (`WHERE subject_ref = :s`) do not collide across items.
- Update `ArcKind` (`orion/schemas/temporal_self.py`), `arcs.py`, `body.py` (`NO_BODY_KINDS` for multi-hour, multi-day, or non-Athena arcs), `day_block.py`, `frame.py`, `stance_cue.py`, `recent_arcs.py` (cap busy closed kinds so reverie is not flooded), `citation_truth.py` (`KIND_PHRASES`), and `services/orion-sql-writer/app/act_downstream_use.py` (`ARC_SOURCE_TABLES`).
- Check `frame.py`'s `PREVIOUS_KINDS`: any arc surfaced in the stance cue triggers `POST /temporal-self/arcs/use` (`|arc:` cites), which `output_used` counts. Keep kinds that should not settle `output_used` via stance cites out of `PREVIOUS_KINDS`.

### 3. Mind view

- Place every new organ, single kind, non-sky table, bus channel, and service in `config/mind_view/mind_map.yaml`. Add any new table Hub reads to `orion-hub`'s `reads:` in `config/integration/postgres_table_writers.yaml`. Rule 8 fails CI on drift.
- When a PR wires a `not_built` or `unproven` join in `config/mind_view/mind_map.yaml`, flip its state to `built` and add its live SQL query in `PROOFS` (`orion/integration/mind_map.py`) in the same PR.

### 4. Body Atlas & Body Voyage

- Declare new hosts and unmonitored services in `config/biometrics/node_catalog.yaml`, non-athena host service lists in `mesh-utilities/common/include_services_circe.txt`, camera streams in `config/vision_frame_router.yaml`, Postgres table ownership and reads in `config/integration/postgres_table_writers.yaml`, and Hermes physical parts in `orion/body_atlas/physical_body_declared.py`. Rule 11 checks that declared service references point to real folders or compose services.
- Never hardcode organ lists in `services/orion-hub/static/js/body-voyage.js`: Body Voyage reads `atlas_latest.json` dynamically. Do not feed bulk Postgres table lists into Louvain organ clustering without checking `orion/body_atlas/evals/run_organ_structure_eval.py` and `orion/body_atlas/organ_ids.py` / `names.py` overlap.

## Consumer-first deploy order (`extra="forbid"`)

`TemporalSourceKind`, `ArcKind` (`orion/schemas/temporal_self.py`), and `FlowEvidence` (`orion/body_atlas/model.py`) sit inside strict `extra="forbid"` Pydantic models. Whenever a PR adds a literal to any of them:

1. Deploy **readers/consumers first** (`orion-thought`, `orion-hub`, `orion-dream`, `orion-mind`, `orion-prediction`, and `orion-sql-writer` as applicable).
2. Deploy the **producer last** (`orion-durable-runs`), outside the 07:00–08:30 UTC daily letter window.
