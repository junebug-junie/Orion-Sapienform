-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs, orion-mind
-- Prime's work agenda, one row for each item (issue #5158).
-- Design: docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md (step 6). Contract:
-- docs/superpowers/plans/2026-12-16-prime-presence-stage-d-build.md. Shape: orion/schemas/agenda.py AgendaItemV1.
--
-- orion-mind decides every value and keeps the agenda in Redis (orion:prime:agenda). It has no database login that writes, so
-- orion-durable-runs copies each changed item here. rev counts up by one with each change of an item: a row is written over only
-- by a higher rev. n counts the items of an epoch, and a new epoch starts when the saved agenda was lost: a missing n is an item
-- that was never stored.
--   kind: finding (finding_id names the row in exploration_finding, which holds the content), request (a look Prime asked for),
--   delegation, follow_up. state: open, answered, expired, closed. outcome and reason: how it ended.
--   direction: the last answer it got, with who gave it. prime_answer: what Prime had answered when its work closed, or
--   none_before_close.
-- No CHECK on kind, state and outcome: their lists grow, and orion/schemas/agenda.py refuses any other value.
--
-- orion-mind never touches the table. It is named above so that it is not deployed alone before its items can be stored.
-- Apply BEFORE deploying orion-durable-runs, and then its grant
-- (scripts/sql/2026-12-16_grant_orion_durable_runs_prime_agenda.sql):
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_prime_agenda_v1.sql
-- Additive and idempotent.
CREATE TABLE IF NOT EXISTS prime_agenda_item (
    item_id text PRIMARY KEY,
    epoch text NOT NULL,
    n bigint NOT NULL CHECK (n >= 1),
    rev bigint NOT NULL CHECK (rev >= 1),
    thread_id text,
    kind text NOT NULL,
    finding_id text,
    request_id text,
    chain_id text,
    region_id text,
    state text NOT NULL,
    owner text NOT NULL,
    refs jsonb NOT NULL,
    start_ref text,
    direction jsonb,
    opened_at timestamptz NOT NULL,
    due_at timestamptz NOT NULL,
    closed_at timestamptz,
    outcome text,
    reason text,
    label text NOT NULL,
    prime_answer text,
    stored_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_prime_agenda_item_opened_at ON prime_agenda_item (opened_at);
CREATE INDEX IF NOT EXISTS idx_prime_agenda_item_thread ON prime_agenda_item (thread_id);
