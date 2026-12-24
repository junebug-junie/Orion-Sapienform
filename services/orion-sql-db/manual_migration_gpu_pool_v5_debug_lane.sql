-- ORION-MIGRATION-REQUIRED-BY: none the pool adds these columns itself at boot (app/store.py BOOT_ADDITIVE_COLUMNS)
-- orion-gpu-pool: gated debug lanes (orion/gpu_pool/debug_lane.py).
--
-- gpu_pool_cards.debug_session: the open debug session on the card's role (who, why, until when), or the closed one
-- whose normal model is not back yet. NULL = no debug lane there. It holds no key and no proof.
-- gpu_pool_leases.debug_session: the session a lease belongs to; NULL for all of Orion's work.
--
-- Additive only, safe on the live table (both nullable: no rewrite). The pool also adds them itself at boot
-- (app/store.py BOOT_ADDITIVE_COLUMNS, kept identical by tests/test_schema_drift_gate.py), so running this first is
-- recommended, not required. lock_timeout: re-run the file if it times out.
SET lock_timeout = '5s';

ALTER TABLE gpu_pool_leases ADD COLUMN IF NOT EXISTS debug_session text;
ALTER TABLE gpu_pool_cards ADD COLUMN IF NOT EXISTS debug_session jsonb;
