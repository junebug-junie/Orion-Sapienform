# chore(sql): record orion_readonly grant on round-up and admission tables

## Plain-language brief

Orion's read-only database role could not read its own round-up record or durable-runs' run events. Juniper approved a grant, applied live at 15:34Z. That first grant was too wide: it opened the dream experiment's hidden labels and the stored prompts of admitted runs, both closed on purpose before. Orion caught it in review. The live grant was narrowed at 19:18Z, and this file records the narrow version.

## Summary

- `scripts/sql/2026-12-09_grant_orion_readonly_roundup_and_admission.sql`: SELECT on orion_session_thread, orion_session_turn, durable_resource_events, gpu_pool_cards; durable_admission_runs by column (no `request`); REVOKE on dream_cycle pinned. Column inventory, hand-apply, verify and undo in the header.
- `tests/test_orion_readonly_roundup_and_admission_grant_sql.py`: pins the statements, forbids granting `request` or dream_cycle, checks the dream blind list still names cycle_json.

## Evidence

- Live after 19:18Z: dream_cycle table f, cycle_json f; durable_admission_runs.request f, .terminal t.
- 5 tests pass.

## Review findings fixed

- Orion round 1: whole-table grant on dream_cycle broke the dream blind. Fix: revoked live, pinned in file and test. Exposure filed as issue #4914 (needs Juniper).
- Orion round 1: durable_admission_runs.request (whole prompts) reopened against the 2026-10-02 file. Fix: column grant without request.
- Orion round 1: file wrongly said a rebuilt database keeps the grant. Fix: header says hand-applied, not a migration.
- Orion round 1: no shape-pin test. Fix: added.

## Risks

- Issue #4914: Orion read the dream arms 15:34-19:18Z; the experiment is no longer blind. Waits on Juniper.
- Issues: refs issue #4171 (item 1); opened issue #4914.
