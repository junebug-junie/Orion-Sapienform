-- Quiet-void probe (orion/grammar/act_ledger.py::_juniper_chat_in_window, issue #4295).
--
-- The probe is EXISTS over cockpit_turn_sighting for Juniper browser ingress hops
-- (stage='ingress' AND seq=0 + surface filters) with ts in (opened_at, horizon_at].
-- Live 2026-12-07 (Orion PR #4532 r2): with only the (correlation_id, seq) PK the
-- in_window EXISTS sequential-scanned ~198k rows and took 227s. sql-writer's
-- SQL_WRITER_DB_STATEMENT_TIMEOUT_MS=30000 cancels it; _isolated returns unread
-- and the quiet void never fires. Partial index on ingress seq-0 by ts makes the
-- window an index range.
--
-- orion-sql-writer applies the same statement at boot (app/main.py). This file is
-- for operators applying schema out-of-band, and for applying CONCURRENTLY on a
-- live instance without a long write lock (see the commented form below).
--
-- Idempotent, and safe against a database where the table does not exist yet.
--
--   PGPASSWORD=... psql -h localhost -p 55432 -U postgres -d conjourney \
--     -f scripts/sql/2026-12-07_cockpit_turn_sighting_ingress_ts_idx.sql

CREATE INDEX IF NOT EXISTS cockpit_turn_sighting_ingress_ts_idx
    ON cockpit_turn_sighting (ts)
    WHERE stage = 'ingress' AND seq = 0;

-- Live-instance form -- cannot run inside a transaction block, so it is not
-- part of the boot DDL:
--
--   CREATE INDEX CONCURRENTLY IF NOT EXISTS cockpit_turn_sighting_ingress_ts_idx
--       ON cockpit_turn_sighting (ts)
--       WHERE stage = 'ingress' AND seq = 0;
