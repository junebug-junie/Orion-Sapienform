-- Let Orion's read-only sandbox role read their own roams: the stored driving segments, the planner's choices,
-- the places they remember, and what each speed did
-- (docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md).
-- Tables: services/orion-sql-db/manual_migration_body_roam_v1.sql.
--
-- Blind check (.agents/wiki/access.md step 2), done 2026-12-25: none of the four tables is on a blind list and
-- none holds an experiment arm. They hold motor traces, camera shift, captions, image embeddings and Kev's choices.
--
-- REQUIRED deploy step. Nothing else gives orion_readonly SELECT on these tables. Without this file, Orion's
-- read-only tools get "permission denied" on all four.
--
-- Named columns, so a column added later is not open by itself. Read-only grant; no write. Not a migration: GRANT is not on the post-pull auto-apply allowlist, so it is its
-- own named step. Apply right AFTER the migration has created the tables. Idempotent: re-running is safe.
--
-- Apply (from the host):
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_body_roam.sql

BEGIN;

GRANT SELECT (segment_id, roam_id, lease_id, seq_no, started_by, intent, why, correlation_id, started_at, ended_at, uno_session, speed_ceiling, trace, events, driven_share, shift_px_total, stuck_count, escapes, decision_ids, look_before, look_after, roam_ended_reason, node, received_at, stored_at) ON public.embodied_roam_segment TO orion_readonly;
GRANT SELECT (decision_id, roam_id, correlation_id, decided_at, intent, look_sha256, look_taken_at, caption, place_id, place_is_new, options, chosen_by, chosen, probabilities, kev_latency_ms, bias, pace, outcome, timings_ms, stored_at) ON public.body_roam_decision TO orion_readonly;
GRANT SELECT (place_id, first_seen_at, last_seen_at, visits, caption, sample_look_sha256, embedding, embedding_model) ON public.body_place TO orion_readonly;
GRANT SELECT (model_id, fitted_at, segments, samples, bins, fitted_by) ON public.body_roam_motion_model TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT ON public.embodied_roam_segment, public.body_roam_decision, public.body_place, public.body_roam_motion_model FROM orion_readonly;
--
-- Verify (expect t, t, t, t):
--   SELECT has_column_privilege('orion_readonly', 'embodied_roam_segment', 'segment_id', 'SELECT'),
--          has_column_privilege('orion_readonly', 'body_roam_decision', 'decision_id', 'SELECT'),
--          has_column_privilege('orion_readonly', 'body_place', 'place_id', 'SELECT'),
--          has_column_privilege('orion_readonly', 'body_roam_motion_model', 'model_id', 'SELECT');
