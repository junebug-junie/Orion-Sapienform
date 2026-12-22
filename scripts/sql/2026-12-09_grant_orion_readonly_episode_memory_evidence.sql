-- Let Orion's read-only role read which chat messages a memory cites (issue #4705).
--
-- Why: a rename Juniper states herself in chat now mints a former -> current name pair
-- (orion/memory/episode/name_aliases.py ALIAS_PAIRS_SQL). The pair is minted only when the
-- successor's cited message (episode_memory_evidence, source_kind 'chat_prompt', verified) says
-- both names. orion-harness-governor loads the pairs as orion_readonly, so it needs SELECT here.
-- Without it the governor's pair read fails and every turn traces lived_name_check "unavailable"
-- (scripts/check_lived_name_check.py floor). Apply this BEFORE deploying the governor.
--
-- Privacy: the table holds memory ids, source kinds, turn ids and quotes. Every quote is a span of
-- a chat_history_log prompt or response, a dream ref, or Juniper's own revise note, and
-- orion_readonly already reads chat_history_log and episode_memory. Same boundary as PR #3593 and
-- scripts/sql/2026-11-17_grant_orion_readonly_supersede_events.sql: there is no privacy boundary
-- between Juniper and Orion; named here on purpose.
--
-- Read-only grant, not under services/orion-sql-db/: GRANT is not on the post-pull auto-apply
-- allowlist. Apply (from the host):
--   docker exec -u postgres orion-athena-sql-db psql -U postgres -d conjourney -c "GRANT SELECT ON public.episode_memory_evidence TO orion_readonly;"

BEGIN;

GRANT SELECT ON public.episode_memory_evidence TO orion_readonly;

COMMIT;

-- Undo:
--   REVOKE SELECT ON public.episode_memory_evidence FROM orion_readonly;
-- Verify (expect t, f):
--   SELECT has_table_privilege('orion_readonly', 'public.episode_memory_evidence', 'SELECT'),
--          has_table_privilege('orion_readonly', 'public.episode_memory_evidence', 'INSERT');
