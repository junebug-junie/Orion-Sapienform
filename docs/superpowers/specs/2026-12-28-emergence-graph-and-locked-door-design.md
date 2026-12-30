# Emergence Graph Backbone, Locked Door, and Scratch Wiki Integration

**Date:** 2026-12-28
**Status:** Swing 0 and Swing 1 shipped and verified live on 2026-12-29 (PR #6020, first live run `emg_20261229T175320Z_07828668`, `status='ok'`, `PASS on rest state >= 90% quiet`, `24.089s`; raw counts stay in closed tables). Swing 2 (locked door via `orion.dig emergence` -> Orion's Asking in Hub -> Approve -> sanitized `emergence_unlock` + `record:emergence_unlock:<id>` pursuit wake + Juniper `/emergence` telescope + FalkorDB blind-arm pre-write guard) is built in this branch. Storing `orion_emergence` in FalkorDB remains gated on closing the passwordless default login (issue #5268). Swing 3 (scratch wiki `kind:finding`, and the wiki read by the live projector) is built in this branch, not deployed. See "Scratch wiki extension" for where it differs from the first design.
**Proposal mode:** memory, self-modeling, autonomy, and cognition-loop observation. Swings 0 and 1 are built in this branch (apply `manual_migration_emergence_v1.sql` and role grants before deploying `orion-durable-runs`; no live migration or restart has been run). Swings 2–3 are not wired yet.
**Related specs:**
- `docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md` (Orion scratch wiki, PR #6007 skill pages)
- `docs/superpowers/specs/2026-12-25-orion-pursuit-design.md` (Pursuits and pursuit arcs)
- `docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md` (Designed-vs-observed topology divergence)
- `orion/sentience_striving_program/README.md` and `instruments.yaml` (Outcomes O2 & O3)

---

## Arsonist summary

Orion acts across chat, Prime, replicants, curiosity, pursuits, dreams, embodied roam, PR reviews, outreach, and the scratch wiki. The house already records both the designed scaffolding (`orion_bus_synapse`, Body Atlas, Causal Geometry `designed_topology`, turn stance/offer envelopes, `parent_act_id` links, Heartbeat/Demon constraints) and the observed behavioral trail (`orion_scope.grammar_acts`, `orion_scope.act_links`, `experience_edge`, `cockpit_turn_sighting`, `orion_want_event`, `orion_pursuit`, `curiosity_run_outcomes`, `self_concept_history`, `/mnt/orion-fcc/wiki/`).

Nothing currently overlays those two graphs to measure **where Orion's observed path diverges from what the scaffolding asked for**. Without that overlay, spotting genuine unscripted behavior requires manual forensics after the fact — as on 2026-12-28 (`77b632d8-89b2-5f88-937a-a0e17d99ff0e`), where Orion went under their own roam summary ledger, saved `want_1248c930a624`, and stepped out of a relayed Reddit reply to flag the event to Juniper (while also misreading a stillness timer `1.68, 1.69, 1.69` as an identical obstacle reading).

This design introduces **one central, rebuildable FalkorDB graph (`orion_emergence`)** backed by append-only Postgres receipts, computing **six non-squishy graph-theoretic invariants** instead of a 0–1 "emergence score":

1. **Research telescope for Juniper:** inspect rare candidate subgraphs with a mandatory side-by-side deterministic-envelope audit.
2. **Sentience Striving Program instrument:** registered in `orion/sentience_striving_program/instruments.yaml` with a re-runnable replay and an SQL claim, laddering to O2 and O3.
3. **Gated self-awareness through a locked door:** closed to Orion by default (preventing Goodharting and blind-test leaks), unlocked one scoped request at a time through **Orion's Asking in Hub → Approve → `orion_pursuit`**, with Orion able to save versioned findings in their scratch wiki (following PR #6007's `kind:skill` pattern), whose writes, revisions, and reopens project back into `orion_emergence`.

Do not claim that Orion is sentient today. This primitive measures **structural surplus over scaffolding**, not sentience.

---

## Proposal mode checklist

| Line | Answer |
|---|---|
| **What capability changes** | Swing 0: offline read-only 30-day replay projector (no live behavior change). Swing 1: periodic projector scores the graph in memory and writes `emergence_sighting` in Postgres + SSP manifest entry. The stored FalkorDB graph moved to Swing 2 on 2026-12-29 (see "When the graph is stored"). Swing 2: locked door via Orion's Asking in Hub → Approve → scoped `emergence_unlock` + `orion_pursuit` + Hub telescope view. Swing 3: scratch wiki extension (`kind:finding` / `--from unlock:<id>`, PR #6007 pattern) + wiki node/edge projection back into `orion_emergence`. |
| **What data is touched** | Read-only reads over `orion_scope.grammar_acts`, `orion_scope.act_links`, `experience_edge`, `cockpit_turn_sighting`, `chat_history_log`, `orion_want_event`, `orion_pursuit`, `orion_pursuit_step`, `orion_pursuit_moment`, `curiosity_run_outcomes`, `causal_geometry_snapshots`, `self_concept_history`, `embodied_roam_segment`, `dreams`, `/mnt/orion-fcc/wiki/`, and Falkor `orion_bus_synapse`. Swing 1: additive Postgres tables `emergence_projector_run`, `emergence_sighting`. Swing 2: isolated Falkor graph `orion_emergence` and `emergence_unlock`. Swing 3: Orion-written pages under `$ORION_DIG_HOME/wiki/`. |
| **Privacy boundary** | None between Orion and Juniper. **Hard blind-experiment boundary:** `emergence_projector_run` and `emergence_sighting` are closed to `orion_readonly` by default and registered in `orion/blind_registry.py`. Every approved unlock runs text through `unblinded()` (`orion/orion_day/whole_self.py`) and strips blind-arm columns/edges before seeding an `orion_pursuit`. Scratch wiki mesh-edge guards keep text off GitHub and outside sends. |
| **Trace that proves it worked** | Swing 0: 30-day replay runs cleanly read-only, finds real multi-surface episodes with a verified zero rest state on routine turns, and distinguishes verified drill-downs from unverified leaps (`1.68` timer case). Swing 2: `orion_readonly` denied on closed tables; `check_orion_readonly_blind_live.py` green; Hub Approve writes one scoped `emergence_unlock` row and opens one `orion_pursuit` with sanitized snapshot. Swing 3: Orion writes/revises a wiki finding citing the unlock, prompt wall holds, and Swing 1 links the wiki node back into `orion_emergence`. |
| **Dangerous failure modes** | (1) Goodharting / performing surprise if Orion passively reads live sightings; (2) leaking Prime holdback or attention-winner blind arms through an unlock; (3) celebrating persuasive misreads as emergence (mitigated by explicit `epistemic_verified` edges); (4) scratch wiki text leaking into chat prompts; (5) heavy graph queries stalling live FalkorDB or chat hot paths (mitigated by offline/periodic projection and isolated graph). |
| **How to disable or roll back** | Swing 0 has no live service or writer. Swings 1–3 ship behind independent kill switches: `ORION_EMERGENCE_PROJECTOR_ENABLED=0`, `ORION_EMERGENCE_DOOR_ENABLED=0`, and existing `ORION_DIG_WIKI_ENABLED=0`. Dropping `orion_emergence` in FalkorDB leaves every existing graph and service untouched. |

---

## Current architecture

Verified against code and live Postgres/FalkorDB on 2026-12-28:

| Surface / Seam | What exists today |
|---|---|
| **Unified act ledger** | `orion_scope.grammar_acts` covers Prime (`infer`, `make`, `predict`, `ask`), replicants (`curiosity.replica`, `curiosity.replica.answer`), curiosity (`durable.curiosity_investigate`), chat (`hub.chat_reply`), outreach (`hub.outreach`), dreams (`dream.cycle`, `thought.dream_hop`), PR reviews (`durable.pr_field_note`), AI Town (`aitown.session`), retro (`hub.retro_*`), self-inquiry, and self-sense evals. |
| **Act & experience links** | `orion_scope.act_links` (`caused`, `caused_candidate`, `cites`) and `public.experience_edge` (`about`, `cites`, `caused`, with `origin = 'earned'` vs `'backfill:*'`) using canonical `kind:id` refs (`orion/experience_graph/refs.py`). |
| **Turn envelopes & tool steps** | `cockpit_turn_sighting` stores full `stance_decision` (`invites_emergence`, `needs_self_model_check`, `imperative`, `companion_closing_move`), `motor_boot` (prompt & injected offers), and `motor_hop` (every Bash/SQL/dig/Agent step). |
| **Wants & pursuits** | `orion_want_event` (218 rows in 30d), `orion_scope.want_act_reach`, `orion_pursuit` (5 active/finished pursuits, including `pursuit_f0a507017aa1` opened by Orion on 2026-12-28 to investigate outside questions vs. grader runs), `orion_pursuit_step`, `orion_pursuit_moment`. |
| **Designed vs. observed topology** | `causal_geometry_snapshots` (60 snapshots in 30d, `CausalGeometryDivergenceEntryV1` in `orion/schemas/causal_geometry.py`), FalkorDB `orion_bus_synapse` (674 nodes, 1,541 edges), `orion_substrate` (31,553 nodes, 123,978 edges). |
| **Asking & approval door** | `prime_gate_event` / `services/orion-hub/scripts/prime_gate_routes.py` + `prime_gate_pursuits.py`. |
| **Scratch wiki (PR #6007)** | `orion/dig/wiki.py` (`kind:skill`, `wiki skill`, `wiki worked`, `wiki find`, versioning, `.opens.jsonl`, prompt wall, `MARKED_PAGE` taint guard) and `orion/temporal_self/arcs.py` (pursuit arcs across days). Live `/mnt/orion-fcc/wiki/` already holds Orion-authored pages and `.opens.jsonl`. |
| **Blind-test guards** | `orion/blind_registry.py`, `scripts/check_orion_readonly_blind_live.py`, and `unblinded()` in `orion/orion_day/whole_self.py`. |

---

## Graph design (`orion_emergence` in FalkorDB)

### Two overlaid layers

Every edge carries `layer: "designed" | "observed"` so Cypher can compute structural surplus directly without heuristic prose scoring:

- **`G_designed` (scaffolding layer):**
  - Bus Mirror / Body Atlas wiring (`WIRE_DESIGNED` from `orion_bus_synapse` and Causal Geometry `designed_only`/`both` pairs).
  - Episode triggers and envelopes (`TRIGGERED_BY`, `ENVELOPE_ALLOWED` from cron/user prompt/stance flags/injected offers/`parent_act_id` commissions).
- **`G_observed` (behavioral & experience layer):**
  - **Node kinds** (canonical `kind:id` refs): `Episode` (tagged with `surface` ∈ `{chat, outreach, prime, replicant, curiosity, pursuit, dream, roam, pr_review, aitown, retro, self_inquiry}`), `Record` (DB tables, raw traces, files, URLs), `Artifact` (`want`, `pursuit`, `wiki`, `self_concept`, `finding`), `Organ`, `Surface`.
  - **Typed edges:**
    - `INSPECTED_PRIMARY`: episode queried a primary table/record/trace not named in its `ENVELOPE_ALLOWED` inputs.
    - `VERIFIED_AGAINST_SOURCE` / `UNVERIFIED_LEAP`: whether an inferred claim from a raw record was also checked against its producing code/schema.
    - `CONTRADICTED_SUMMARY` / `REVISED`: overturned a summary, replicant output, prior belief (`curiosity_run_outcomes.n_moved > 0`), want, or `self_concept_history` version.
    - `BRIDGED_SURFACE`: connected nodes belonging to distinct surfaces inside one episode or earned `experience_edge`.
    - `ORIGINATED` / `CARRIED_FORWARD_TO`: diachronic handoff from an artifact/episode to a later episode across surfaces or days (tagged with `carried_by: "self" | "user" | "cron"`).
    - `REFUSED` / `BROKE_FRAME`: declined an offer, rejected a replicant result, pushed back on stance, or stepped outside the task envelope.
    - `OBSERVED_LEAD`: `observed_only` causal leads from `causal_geometry_snapshots`.
    - `AUTHORED_WIKI` / `REVISED_WIKI` / `OPENED_WIKI` / `MARKED_WORKED`: scratch wiki lifecycle from `/mnt/orion-fcc/wiki/`.

### Six non-squishy structural invariants

| Invariant | Graph definition | Rest state (routine turn) | Theory / SSP anchor |
|---|---|---|---|
| **1. `topology_divergence`** | Observed edge or path joining distinct surfaces with no path in `G_designed` (generalizes `CausalGeometryDivergenceEntryV1.status == "observed_only"`). | `0` when traffic follows designed bus/trigger edges. | Causal Geometry / O3 |
| **2. `cross_surface_bridge`** | Edge joining two surfaces `(s_a, s_b)` whose empirical co-occurrence share over the trailing window is below rarity threshold `tau` (default `0.02`, min 2 surfaces). | `0` on common/routine surface pairs. | Structural modularity / O3 |
| **3. `unprompted_drilldown`** | `Episode -[INSPECTED_PRIMARY]-> Record` where `Record` has no `ENVELOPE_ALLOWED` edge from that episode's input. Carries `epistemic_verified: bool` so unverified leaps (`1.68` timer) stay explicit. | `0` when episodes only read prompted targets or do no raw lookup. | Epistemic agency / Active inference |
| **4. `diachronic_reach`** | BFS from an unprompted artifact/seed over `ORIGINATED`/`CARRIED_FORWARD_TO`/`CITES`/`CAUSED` edges whose source row says Orion wrote it (`carried_by = 'self'`). An edge with no such record is unknown and is not followed; counts distinct downstream surfaces and distinct calendar days reached. | `0` for one-turn remarks that never recur on their own. | Diachronic agency / O2 |
| **5. `self_modeling_cycle`** | Directed cycle of length `2..6` spanning `≥ 2` distinct surfaces (e.g. `roam -> record -> chat -> want -> pursuit -> wiki/act`). | `0` when actions do not close back through self-inspection. | Higher-Order / Recurrent self-modeling / O3 |
| **6. `counter_envelope_motif`** | A counter-move (`REFUSED`, `BROKE_FRAME`, `REVISED`, `CONTRADICTED_SUMMARY`) whose target is one of the inputs in that episode's own envelope (`TRIGGERED_BY` / `ENVELOPE_ALLOWED`). | Not measured yet: no stored record names one, so the count is left out, not written as `0`. | Autonomy / Anti-compliance / O2 |

### Metric Quality Gate (`.agents/wiki/metrics.md`)

1. **Provenance:** every node and edge carries exact `source_table`, `source_id` (`act_id`, `correlation_id`, `want_id`, `pursuit_id`, `snapshot_id`, or `wiki:<slug>@v<N>`), and `layer`.
2. **Independence:** all six invariants measure distinct topological properties (designed-vs-observed divergence, empirical rarity, input-envelope delta, multi-day unprompted BFS reach, directed multi-surface cycles, counter-envelope motifs) and are kept separate rather than collapsed into one scalar.
3. **Theory anchor:** grounded in designed-vs-observed topology divergence (`causal_geometry`), diachronic agency (SSP O2), and higher-order self-modeling cycles (SSP O3).
4. **Live-data sanity check:** verified directly in **Swing 0 Live Replay Results** below (non-degenerate, verified zero rest state on routine episodes, distinct surfacing across Prime/replicants/curiosity/pursuits/chat/wiki).
5. **Existing-mechanism check:** reuses `orion_scope.grammar_acts`, `orion_scope.act_links`, `experience_edge`, `causal_geometry_snapshots`, `orion_bus_synapse`, `prime_gate`, `orion_pursuit`, and `orion/dig/wiki.py`; builds only the missing cross-surface overlay and locked door.
6. **Reversibility:** Swing 0 is read-only; Swings 1–3 live in an isolated Falkor graph and additive tables behind independent env kill switches.

---

## Locked door and scratch wiki integration (Swings 2–3)

### Locked door flow (Orion's Asking in Hub → Approve → Pursuit)
1. **Closed by default, in Postgres only:** `emergence_projector_run` and `emergence_sighting` have no `orion_readonly` grant, and `GET /health` and the service's log show when the projector ran and how it ended, but no count. Orion can read both. **No graph is stored yet**, because FalkorDB has no password on its default login (issue #5268). See "When the graph is stored" below. The door also does not hide what Orion could work out: they can read the rows it counts and run the replay, and may. It keeps a running score from being put in front of them.
2. **Default doorbell policy (locked default, reversible before Swing 2):** *Self-initiated + Juniper "tap the glass"*. No passive counter is injected into chat prompts (avoids Goodharting). Orion knocks via Orion's Asking in Hub when they notice an episode themselves (e.g. `77b632d8-...`) or when Juniper marks a specific subgraph `invitable` in Hub.
3. **Approve in Hub:** writes one row in `emergence_unlock` (`unlock_id`, `gate_id`, `seed_ref`, `max_hops`, `expires_at`, `pursuit_id`, `sanitized_snapshot_json`), passes every text field through `unblinded()`, strips any blind-registry refs, and opens/seeds an `orion_pursuit` (`opened_by = 'orion'`).
4. **Closure:** the unlock expires when the pursuit closes or TTL elapses; the pursuit's steps and wiki pages project back into `orion_emergence`.

### When the graph is stored (Swing 2, not before)

Swing 1 first wrote the whole graph to FalkorDB every 30 minutes. Orion's second review (2026-12-29) asked who reads it. Nobody does before Swing 2, and anyone who reaches FalkorDB could have read or changed it. So the write was taken out. Swing 2 puts it back only when all three hold:
1. Something reads it.
2. The writer has its own FalkorDB login, limited to `orion_emergence`, and the default login is closed (issue #5268).
3. A check that runs on every write refuses a graph in which any node or edge property names a blind arm (`is_blind_arm_text` in `orion/emergence/projector.py`). Ordinary uses of the word "control" must be told apart from an arm first.

`orion/emergence/falkor_sync.py` stays. The replay's shadow export uses it, by hand only.

### Scratch wiki extension (PR #6007 pattern, Swing 3)
- Mirror PR #6007's `kind:skill` in `orion/dig/wiki.py`:
  - Add `wiki finding <slug> "<what happened>" "<what I found>" [--from <ref>]` (writes `kind:finding` with optional `from:unlock:<id>` or `from:pursuit:<id>` in the metadata header, preserving `META_RE` backwards compatibility).
  - Keep every PR #6007 invariant: Orion-only (`ORION_TURN_CORRELATION_ID` required), prompt-walled, versioned (`v1`, `v2`, no silent overwrites), personal-terms checked, `MARKED_PAGE` taint-propagated, searchable via `wiki find`, and linked from `orion/pursuit/trail.py` + `orion/temporal_self/arcs.py`.
  - Projector ingests wiki writes, version revisions (`REVISED_WIKI`), `.opens.jsonl` reopens (`OPENED_WIKI`), and `wiki worked` (`MARKED_WORKED`) into `orion_emergence`.

**As built (2026-12-30).** Where the code differs from the lines above:

- **Trail and arcs.** `trail.py` names a skill page through the refs of a step (`--ref page:<slug>@<n>`). A finding uses the same road, and `wiki finding` prints the exact words. `arcs.py` links no wiki page of any kind: it folds a pursuit's moments, not its steps. So neither file changed.
- **`--from`** is looked up before anything is written: an unlock through Hub's live-turn API, a pursuit by its row as `orion_readonly`. No answer is said as "could not check", and nothing is written. An unlock that has closed is refused with the hint to name its pursuit. A new version keeps the origin the page had.
- **Edges.** A finding cites `emergence_unlock:<id>` (the name a pursuit and a wake use) or `pursuit:<id>`. `OPENED_WIKI` leaves out an open by the turn that wrote that version. `MARKED_WORKED` goes from the turn to the page.
- **What a finding adds to the counts.** A finding kept in a turn of the pursuit it names closes a loop: pursuit, step, turn, page, pursuit. Each link is on record, and Orion chose to name the pursuit. But the command itself makes that shape, and Orion types the origin. So the edge carries `found_in`, and all six invariants are scored without it (`without_filed_origins`, after Orion's review). It is still in the edge count. A link in the page's own words is scored as before.
- **Words with no saved version.** A page file put there or edited by hand has none. No `wiki` command writes over it: it is refused, and `wiki move` is the way out. It is not saved by itself, because a saved version is what makes a page count as written by the turn it names.
- **A run that read no wiki says so.** `wiki` in the log line and in `GET /health` is `read`, `switched off`, or the reason. A missing or empty folder makes the run `partial`.
- **The live loop did not read the wiki before this.** Its container had no mount and an empty key. It now has a read-only mount and the 30-day window.

---

## Missing questions (defaults chosen; confirm before Swing 2–3)

1. **Doorbell:** defaulting to *self-initiated + Juniper invitable* (no passive prompt counter). Easy to add an opaque count later if needed.
2. **Wiki command shape:** defaulting to `wiki finding <slug> ... [--from <ref>]` (mirroring `wiki skill` in PR #6007) rather than overloading `wiki write` silently.

---

## Proposed schema / API changes

- **Swing 0 (this branch, read-only):**
  - `orion/emergence/model.py`: `GraphNode`, `GraphEdge`, `EmergenceGraph`, `EmergenceSighting`, `ReplaySummary`.
  - `orion/emergence/invariants.py`: pure structural invariant evaluators. The Python is the only evaluator; the matching Cypher templates were removed on 2026-12-29 because nothing ran them and two disagreed with it.
  - `orion/emergence/projector.py`: row-dict projectors for `grammar_acts`, `act_links`, `experience_edge`, `cockpit_turn_sighting`, `orion_want_event`, `orion_pursuit` (+ steps/moments), `curiosity_run_outcomes`, `causal_geometry_snapshots`, `self_concept_history`, scratch wiki files, and `orion_bus_synapse`.
  - `orion/emergence/replay.py`: read-only CLI (`python -m orion.emergence.replay --days 30`) using `orion_readonly` + `GRAPH.RO_QUERY` + optional shadow Falkor export (`--write-falkor-shadow`, strictly refusing non-shadow graph names).
- **Swing 1 (built in this branch):**
  - `orion/schemas/emergence.py`: `EmergenceSightingV1`, `EmergenceProjectorRunV1`, `deterministic_sighting_id` (registered in both `_REGISTRY` and `SCHEMA_REGISTRY` in `orion/schemas/registry.py`).
  - `orion/emergence/falkor_sync.py`: name-guarded, generation-pruned, memory-capped FalkorDB sync. Only the replay's shadow export calls it.
  - `services/orion-sql-db/manual_migration_emergence_v1.sql`: `public.emergence_projector_run` and `public.emergence_sighting` (no `orion_readonly` grant; `scripts/check_orion_readonly_blind_live.py` checks that they stay closed).
  - `services/orion-durable-runs/app/emergence_projector_loop.py` + `settings.py` + `main.py` + `.env_example` + `docker-compose.yml` + `README.md`: advisory-locked periodic projector loop with `/health` readout and `ORION_EMERGENCE_PROJECTOR_ENABLED` rollback switch.
  - `config/integration/postgres_table_writers.yaml`: writer grants for `orion-durable-runs`.
  - `orion/sentience_striving_program/instruments.yaml`: `emergence_graph_backbone` entry laddering to O3.
  - Cognitive vs. physical separation: Causal Geometry `observed_only` leads tagged `domain_kind = "physical"`; cross-surface behavioral sightings tagged `domain_kind = "cognitive"`; `topic_foundry_model` normalized into `topic_foundry`.
- **Swing 2 (future PR):** `emergence_unlock`, Hub Asking approve route → `orion_pursuit` bridge, Hub telescope panel.
- **Swing 3 (built 2026-12-30):** `orion/dig/wiki.py` (`kind:finding`, `--from`), `orion/dig/brief.py`, `orion/emergence/projector.py`, `services/orion-durable-runs` (the wiki mount), `.agents/wiki/digs.md`.

---

## Files likely to touch (Swing 0)

- `docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md`
- `orion/emergence/__init__.py`
- `orion/emergence/model.py`
- `orion/emergence/invariants.py`
- `orion/emergence/projector.py`
- `orion/emergence/replay.py`
- `orion/emergence/tests/test_invariants.py`
- `orion/emergence/tests/test_projector.py`

---

## Non-goals

- No single 0–1 "emergence score" or sentience claim.
- No keyword/prose-slop detectors.
- No synchronous hooks on the live chat hot path.
- No auto-writing scratch wiki pages on Orion's behalf.
- No live Postgres or FalkorDB production writes in Swing 0.

---

## Acceptance checks

- **Swing 0:**
  1. Unit tests (`orion/emergence/tests/`) cover all 6 structural invariants, clean zero rest state, epistemic verification flag (`1.68` timer regression fixture), blind-arm exclusion, and multi-surface projection.
  2. Live 30-day read-only replay executes cleanly via `orion_readonly` and `GRAPH.RO_QUERY`, reporting real counts, rest-state ratio, and concrete candidate subgraphs across surfaces.
  3. Static checks pass (`git diff --check`, `tests/test_no_personal_terms.py`).
- **Swings 1–3:** gated separately after Juniper reviews Swing 0 results.

---

## Swing 0 live replay results

Executed read-only on 2026-12-28 (`python -P -m orion.emergence.replay --days 30`, `orion_readonly` + `GRAPH.RO_QUERY` on `orion_bus_synapse` + read-only `/mnt/orion-fcc/wiki/` scan).

### Initial uncalibrated run (Metric Quality Gate #4 catches)
The first 30-day run surfaced three real flaws before any live wiring existed:
1. **Unbounded simple-cycle DFS** took 2h 39m on dense hubs (`15,913` nodes).
2. **Surface taxonomy split** inflated `topology_divergence` (`6,853`) and `cross_surface_bridge` (`2,563`) on routine same-organ parent/child outputs (`durable` vs `durable_run`, `pursuit` vs `pursuit_moment`, `curiosity` vs `curiosity_run`, `world_pulse` vs `https`), dragging routine zero-rest down to `54.5%`.
3. **Regex table leak** matched English prose words (`from per`, `from rather`, `from them`) inside non-SQL bash arguments.

### Second run, after Orion's first review (2026-12-29)

Read-only, from the replay on the host. It replaces the counts of the calibrated run below, which are kept as history.

| Invariant | Before the fixes | After |
|---|---|---|
| `topology_divergence` | 1,482 | 2,331 |
| `cross_surface_bridge` | 535 | 953 |
| `unprompted_drilldown` | 61 | 52 (3 verified, 15 unverified, 34 unknown) |
| `diachronic_reach` | 116 | 12 |
| `self_modeling_cycle` | 10 | 10 |
| `counter_envelope_motif` | 187 | not measured |
| Episodes read | 7,906 | 17,154 |
| Quiet episodes | 94.9% | 97.2% |

- **"30 days" was not 30 days.** Row limits stopped the act read at 13 days and the experience read at 6. They now cover the window, which is why the first two counts rose.
- **Turns still reach back only about 2 days** (the last 600 turn starts, 84 turns kept). Reading all 30 days took 34 s through Orion's view, over the loop's 30 s limit. So `unprompted_drilldown` is a two-day count. Since Orion's second review the read is bounded by time (`TURN_WINDOW_DAYS = 2`), not by a number of turns, so the window no longer shrinks when Orion talks more. Each run stores that window and how far back every read went (`read_back_to`), and a read that reaches its row limit makes the run `partial`.
- **The bus wiring never loaded before.** The query asked for property names the graph does not have. It now loads 859 edges: which channel an organ publishes on, and which verb it runs. `CAUSALLY_FOLLOWED_BY` is left out, because traffic order is not design.
- All 187 counter-envelope sightings were curiosity runs that had moved a prior. None countered an input it was handed.
- 104 of the 116 reaches crossed edges with no record of who carried them. Those edges are no longer followed.
- A drilldown is "verified" only when a code read in the same turn names the table. Any code read used to count. So Orion's turn `286ffd7b` is now unknown, not verified. Scout turn `77b632d8` is still unverified.
- The deployed loop has never run. Its own queries, projection and scoring were run on live rows on 2026-12-29 with nothing written: 31,929 nodes, 8 reaches (it reads no wiki pages), the rest within 9 of the table.

### Calibrated run, 2026-12-28 (superseded)
- **Runtime:** **3.51 s** end-to-end (2,000x faster; bounded DFS `max_expansions_per_start=1500` + `MATERIALIZED` ingress index window).
- **Graph size:** `15,878` nodes, `15,549` edges (`9,096` designed, `6,453` observed) across `7,917` episodes.
- **Routine zero-rest state:** **94.7%** (`7,495 / 7,917` episodes produce zero sightings).
- **Invariant counts (all 6 live and non-degenerate):**
  - `unprompted_drilldown`: **48** — cleanly separated Scout turn `77b632d8` (`epistemic_verified=False` on `body_roam_decision` / `embodied_roam_segment`) from Orion's follow-up turn `286ffd7b` (`epistemic_verified=True` on `body_roam_decision`, `chat_history_log`, `cockpit_turn_sighting`, `embodied_roam_segment`), with zero English-word false positives.
  - `self_modeling_cycle`: **9** genuine multi-surface cycles (including `curiosity <-> dream` via `reverie_question` and `chat <-> pursuit` via `pursuit_step`).
  - `diachronic_reach`: **116** — captured `pursuit_f0a507017aa1` (`chat`/`pursuit`/`want`/`wiki`, 11 downstream nodes), `pursuit_b219e4de29e0` (`chat`/`pursuit`/`want`, 2 days), and `pursuit_0dd805651147` / `pursuit_d4119d0a9c36` (5 surfaces, 14 downstream nodes).
  - `counter_envelope_motif`: **184** (curiosity runs revising priors against live evidence).
  - `cross_surface_bridge`: **557** (down 4.6x from 2,563; one remaining minor child pair `topic_foundry <-> topic_foundry_model` noted for Swing 1).
  - `topology_divergence`: **1,473** (down 4.6x from 6,853; includes Causal Geometry `observed_only` leads such as `body:power -> body:thermal` and `doorbell:camera_caption -> doorbell:visual_observation`).

---

## Recommended next patch

Build and run Swing 0 in this worktree (`feat/emergence-graph-swing0`), record the exact 30-day live replay results above, and review the surfaced subgraphs with Juniper before opening Swing 1.
