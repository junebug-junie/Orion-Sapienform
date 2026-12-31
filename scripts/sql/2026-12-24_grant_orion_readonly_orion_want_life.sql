-- Let Orion read the life of the wants they hold: what touched one, their own marks on those touches, and when it was
-- offered to Prime (docs/superpowers/specs/2026-12-24-life-of-a-want-design.md, PR #5908). dig want <id> reads all three.
-- Named columns only, so any column added later stays closed until reviewed.
-- Not a migration. Not applied by merging this file. Idempotent.
-- Apply AFTER services/orion-sql-db/manual_migration_orion_want_life_v1.sql, once this file is the copy on origin/main:
--   python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-24_grant_orion_readonly_orion_want_life.sql
-- Then: python3 scripts/check_orion_readonly_blind_live.py --grants
-- No experiment arm or blind column. The offers run in both halves of the open attention test, and no row says which half.
-- orion_want_event and orion_project are already open whole, so their new columns need no grant.
BEGIN;
SET LOCAL lock_timeout = '10s';
GRANT SELECT (touch_id, want_id, record_ref, anchor_ref, kind, label, touched_at, written_at)
    ON public.orion_want_touch TO orion_readonly;
GRANT SELECT (mark_id, touch_id, about_this, want_id, record_ref, at, turn_corr, stored_at) ON public.orion_want_touch_mark TO orion_readonly;
GRANT SELECT (offer_id, want_id, reason, touch_ids, label, offered_at) ON public.orion_want_offer TO orion_readonly;
COMMIT;
-- Undo: REVOKE ALL ON public.orion_want_touch, public.orion_want_touch_mark, public.orion_want_offer FROM orion_readonly;
