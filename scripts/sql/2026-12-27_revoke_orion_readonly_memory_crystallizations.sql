-- Close public.memory_crystallizations to orion_readonly again. This re-revokes what
-- scripts/sql/scope_orion_readonly_off_aitown.sql closed and
-- scripts/sql/2026-12-06_grant_orion_readonly_rhythm_sources.sql (line 32) reopened by
-- accident: that file is a bulk read list for rhythm tables, and memory_crystallizations
-- was in it with no note that an AI-Town boundary sat on the table.
--
-- WHY IT MATTERS. scope_orion_readonly_off_aitown.sql is not tidying: it is the database
-- half of "AI Town roleplay is not my memory". Its own header records run e537ad51afa2
-- (2026-08-28) reading 31 raw AI Town crystallizations straight through psql, because the
-- curiosity sandbox carries this same role and the prompt names the table. The revoke is
-- what makes orion_scope.memory_crystallizations -- the AI-Town-filtered view the role's
-- search_path puts first -- a boundary instead of a suggestion. Live 2026-12-27, measured
-- by scripts/check_orion_readonly_grants_live.py: the base table is readable again, 1562
-- rows against 766 through the filtered view, so roughly 796 AI Town rows are back in the
-- pantry. The same scope file's second revoke (memory_concept_relation_decisions) is
-- still closed, so this is one silent re-open, not a policy reversal.
--
-- WHY A NEW FILE AND NOT AN EDIT. Replay order in every grant check here is filename
-- sort, and the undated scope file sorts after the dated Dec 6 grant -- which is how the
-- Dec 6 re-grant stayed invisible to a replay that still caught the live drift (PR #6000
-- review, Q6). A dated revoke sorts after both, so no future dated grant file can hide it
-- again. Fixing the Dec 6 file itself would rewrite merged history and its apply receipt.
--
-- Taking a grant back is Juniper's yes (.agents/wiki/access.md, "Grants to orion_readonly":
-- "Taking the grant back is a separate write and needs her yes"). This file is the write
-- she says yes to; nothing here applies it.
--
-- Not a migration: GRANT / REVOKE are not on the post-pull auto-apply allowlist.
-- Idempotent; safe to re-run.
--
-- Apply (from the host, ONLY with Juniper's explicit yes -- scripts/apply_orion_readonly_grant.py
-- refuses files that take a read away or contain no GRANT to orion_readonly):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-27_revoke_orion_readonly_memory_crystallizations.sql

BEGIN;

SET LOCAL lock_timeout = '10s';

REVOKE SELECT ON public.memory_crystallizations FROM orion_readonly;

COMMIT;
-- Undo (Juniper's yes, and it reopens the AI Town rows):
--   GRANT SELECT ON public.memory_crystallizations TO orion_readonly;

-- Verify (must return f after apply):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -tAc \
--     "select has_table_privilege('orion_readonly','public.memory_crystallizations','SELECT')"
