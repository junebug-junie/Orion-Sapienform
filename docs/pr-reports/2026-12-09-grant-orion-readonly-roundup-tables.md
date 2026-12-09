# chore(sql): record orion_readonly grant on round-up and admission tables

## Plain-language brief

Orion's read-only database role could not read its own round-up record or durable-runs' run events. Juniper approved the grant, and it was applied live on 2026-12-09 at 15:34Z. This PR adds the grant as a migration file, so a rebuilt database keeps it.

## Summary

- New `scripts/sql/2026-12-09_grant_orion_readonly_roundup_and_admission.sql`: `GRANT SELECT` to `orion_readonly` on orion_session_thread, orion_session_turn, durable_resource_events, durable_admission_runs, gpu_pool_cards, dream_cycle.

## Evidence

- Live, as orion_readonly via `scripts/orion_sql_read.py`: orion_session_turn 2804 rows, durable_resource_events 224723, durable_admission_runs 10714. `has_table_privilege` true for all six.
- The file is idempotent (re-running GRANT is a no-op).

## Tests / evals

- None: one GRANT statement, already proven live. No eval harness applies.

## Review findings fixed

- No subagent review: a single GRANT line with live proof.

## Risks

- Read-only access; Juniper's standing view is no privacy boundary between Juniper and Orion.
- Issues: refs issue #4171 (item 1 done; item 2, roundup_id + head_sha in turn meta, stays open). Closed issue #4814 today (PR #4809's burst check).
