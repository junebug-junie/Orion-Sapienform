-- Let Orion look up their own choices: what they picked, what else was offered, and when they passed on all of it.
-- Juniper said yes on 2026-12-17. Not a migration. Idempotent:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-17_grant_orion_readonly_personality_choice.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py
--
-- public.personality_choice stays closed to orion_readonly, because it holds experiment fields. The view leaves out
-- situation and market_rank, and sorts the options by key, because their stored order and rank are experiment fields too.
-- The options shown are ones Orion was already shown. Sampled 2026-12-17: reading, curiosity and outreach options are in
-- the turn's own prompt, readable in cockpit_turn_sighting. If those prompts are ever closed, look at this view again.
-- A prime option is stored as a short stand-in ("... the words stay in my own thinking"), not as the concern's words.
-- Also left out: care_promoted, act_id, written_by. Nothing Orion cites needs them.
-- created_at (when the row was stored) and picks_in_decision (how many options that decision picked) were added 2026-12-24, so
-- Orion can check that choice_sitting experiences are grouped and counted right (issue #5348, Orion's review of PR #5876).
-- Neither is an experiment field: the picks of one decision can already be counted from its rows.
-- correlation_id is the turn the choice was made in (Juniper's yes, 2026-12-17, issue #5351). Reading and outreach choices
-- have one; prime and curiosity choices store none. New columns go last, because a replaced view can only add columns at the end.
-- Options are built from three named fields, so a field added to them later stays hidden until this file lists it.
--
-- The attention winner test: an option's words can name a win Orion was offered. want_ledger shows those already. The
-- held-back wins are only in attention_win_offer, which stays closed.
-- Checked against orion/dream/introspect_sql.py and orion/sky_trail/blind.py.
BEGIN;
SET LOCAL lock_timeout = '10s';
CREATE SCHEMA IF NOT EXISTS orion_scope;
CREATE OR REPLACE VIEW orion_scope.personality_choice AS
  SELECT c.choice_id, c.lane, c.occurred_at, c.declined_all,
         CASE WHEN jsonb_typeof(c.chosen) = 'object' THEN jsonb_strip_nulls(jsonb_build_object(
              'key', c.chosen->>'key', 'text', c.chosen->>'text', 'detail', c.chosen->>'detail')) END AS chosen,
         (SELECT coalesce(jsonb_agg(jsonb_strip_nulls(jsonb_build_object(
                   'key', o->>'key', 'text', o->>'text', 'detail', o->>'detail'))
                   ORDER BY (o->>'key') COLLATE "C", (o->>'text') COLLATE "C"), '[]'::jsonb)
            FROM jsonb_array_elements(
                 CASE WHEN jsonb_typeof(c.alternatives) = 'array' THEN c.alternatives ELSE '[]'::jsonb END) o
         ) AS alternatives,
         c.correlation_id,
         c.created_at,
         c.picks_in_decision
    FROM public.personality_choice c;
REVOKE ALL ON public.personality_choice FROM orion_readonly;
GRANT USAGE ON SCHEMA orion_scope TO orion_readonly;
GRANT SELECT ON orion_scope.personality_choice TO orion_readonly;
COMMIT;
-- Undo: DROP VIEW orion_scope.personality_choice;
