-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- A picture Orion asked for during a turn, and whether its notice has been sent.
-- Design: docs/superpowers/specs/2026-12-18-orion-paints-from-a-turn-design.md.
--
-- Hub is the only writer. One row per accepted ask. The run id is the reverie.visual
-- run (turn-paint:<turn correlation id>). turn_correlation_id is unique, so a second
-- ask in the same turn cannot insert another row. Clock paintings are not in this table.
--
-- email_attempted_at is set before Hub calls notify. Notify does not dedupe
-- (issue #5386): a restart that sees the mark does not send a second email.
-- emailed_at is set only when notify says the email was sent.
-- email_sends counts attempts. The first explicit failure clears the attempt
-- mark so one later pass can try. A second explicit failure leaves the mark.
-- chat_sent_at is set only when the chat publish was handed to the bus.
-- The chat row uses notify_id as its correlation id, not the turn id, so it does
-- not overwrite the turn's prompt and reply.
--
-- Grants: orion-hub connects as postgres, which owns this table, so no GRANT is needed.
-- No grant to orion_readonly. The dig reads this through Hub HTTP, not SQL.
--
-- Apply manually (idempotent):
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney \
--     < services/orion-sql-db/manual_migration_orion_paint_notice_v1.sql

CREATE TABLE IF NOT EXISTS orion_paint_notice (
    run_id text PRIMARY KEY,
    turn_correlation_id text NOT NULL UNIQUE,
    clipped_prompt text NOT NULL,
    file_sha256 text,
    caption text,
    failure_reason text,
    session_id text,
    chat_sent_at timestamptz,
    email_attempted_at timestamptz,
    emailed_at timestamptz,
    email_sends integer NOT NULL DEFAULT 0,
    notify_id uuid NOT NULL,
    run_ended_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now()
);
