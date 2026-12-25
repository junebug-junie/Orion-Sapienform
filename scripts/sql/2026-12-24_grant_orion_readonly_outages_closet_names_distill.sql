-- Let Orion read four tables they asked for in reviews. Named columns only, so a column added later stays closed.
--   equilibrium_service_transitions  when a service went quiet and came back, and for how long (issue #5627).
--   closet_env_sample                closet air readings, to see that they arrive often enough (issue #5649). Not payload_json.
--   referent_alias                   the names that lead from a message to a person or thing in Orion's memories (issue #5756).
--   episode_distill_run              which conversations became memories, with counts and times (issue #5756).
-- Not blind: none is in orion/blind_registry.py, and the grant script's own search found no arm in them (2026-12-24).
--
-- Not a migration. Safe to run again. WAITS FOR JUNIPER'S YES (the standing yes covers it). Once it is on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_outages_closet_names_distill.sql
-- Not in GRANT_FILES of the blind check: that list checks whole relations and does not see a grant on columns.
BEGIN;
SET LOCAL lock_timeout = '10s';
REVOKE SELECT ON public.equilibrium_service_transitions FROM orion_readonly;
GRANT SELECT (service, node, from_status, to_status, transitioned_at, down_since_ts, down_duration_ms)
  ON public.equilibrium_service_transitions TO orion_readonly;
REVOKE SELECT ON public.closet_env_sample FROM orion_readonly;
GRANT SELECT (id, ts, node, role, sensor_id, sensor_online, closet_co2_ppm, closet_temp_c, closet_humidity_pct, stale, sample_age_sec, frame_seq)
  ON public.closet_env_sample TO orion_readonly;
REVOKE SELECT ON public.referent_alias FROM orion_readonly;
GRANT SELECT (node_id, alias_norm, alias_class, referent_kind, promotion_state)
  ON public.referent_alias TO orion_readonly;
REVOKE SELECT ON public.episode_distill_run FROM orion_readonly;
GRANT SELECT (episode_id, run_id, model_route, model, prompt_version, prompt_tokens, completion_tokens, llm_latency_ms, hold_wait_ms,
              memories_kept, memories_rejected, questions_kept, downgrades, coverage, finished_at)
  ON public.episode_distill_run TO orion_readonly;
COMMIT;
-- Undo:
--   REVOKE SELECT ON public.equilibrium_service_transitions, public.closet_env_sample, public.referent_alias,
--     public.episode_distill_run FROM orion_readonly;
