# PR report: Phase 2 concept-growth design

## Summary

- Adds a dated Phase 2 design for concept growth: births from read demand (and later missing wiki links + splits), survival from turn opens, archive after 30 days unused.
- Grounds the design in live read-only DB counts (page versions, zero wiki links, referent demand, dig.know traffic, dead concept pile sizes).
- Points the parent 2026-11-13 spec at the new doc for Phase 2 build shape (issue #3689).
- Design-only: no runtime code, no migrations applied, no deploy.
- Names Juniper decisions still open (issue #3589 and birth/survival policy).

## Outcome moved

Phase 2 moves from "mentioned in the parent spec, not started" to a concrete design with live baselines, schema/API proposals, acceptance checks, and a recommended first implementation patch (ledger + `dig page`, births dry-run only).

## Current architecture

Phase 1 core pages are live in `self_concept_history` (`page:juniper`, `page:origin`, `page:lately`, `page:anchor`). Fold/guard/veto tables exist. `memory_page_read`, `orion.dig page`/`pages`, birth selection, and archive do not. Wiki `[[slug]]` links in page text are currently zero. Read demand is already measurable via `recall_telemetry` × `episode_memory_referent` × `cockpit_turn_sighting`.

## Architecture touched

Docs only. No services, contracts, or config runtime changes.

## Files changed

- `docs/superpowers/specs/2026-12-06-core-memory-concept-growth-phase2-design.md`: new Phase 2 design (design-mode headings).
- `docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md`: pointer amendment to the Phase 2 doc.
- `docs/superpowers/pr-reports/2026-12-06-concept-growth-phase2-design.md`: this report.

## Schema / bus / API changes

- Added: none in code (proposed in the design: `memory_page_read`, `memory_page_status`, `dig page`/`pages`).
- Removed: none.
- Renamed: none.
- Behavior changed: none live.
- Compatibility notes: additive proposals only; `MEMORY_PAGE_BIRTH_APPLY` default false when implemented.

## Env/config changes

- Added keys: none in this PR (design proposes `MEMORY_PAGE_BIRTH_APPLY` later).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced: n/a.
- skipped keys requiring operator action: none.

## Tests run

```text
Design-only. Live read-only SQL counts via:
  docker exec orion-athena-sql-db psql -U postgres -d conjourney -Atc "..."
Graphify orientation:
  graphify query "core memory pages concept growth page links memory_page_read"
No pytest (no runtime code).
```

## Evals run

```text
None (design-only).
```

## Docker/build/smoke checks

```text
None (design-only; no deploy).
```

## Review findings fixed

- Finding: Orion PR #4538 round 1 — census counted hub grounding hops as Juniper turns; ≥3 bar at median; archive/restore and dig.know ledger gaps; survival kind and proof row unspecified.
  - Fix: design doc tightened to Juniper-spoke (`chat_history_log` ∩ cockpit), dry-run ladder, `dig.page`-only survival, archived restore, null concept_id on know-miss, fold-input ≥2 active sources, GRANT+SELECT proof in Patch 2.0.
  - Evidence: `docs/superpowers/specs/2026-12-06-core-memory-concept-growth-phase2-design.md` (Orion review answers section); session thread `9dc69cb146a2`.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low (docs only).
- Concern: live wiki-link birth channel is currently impossible (0 links); design therefore prioritizes referent read-demand and treats wiki-link birth as a later channel. Juniper may prefer the original "links first" wording from the handoff.
- Mitigation: Missing questions section states the recommendation and asks for a decision.
- Issues referenced (not closed by this PR): issue #3689, issue #3589. Supersede apply still waits on issue #4147 — untouched.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4538
