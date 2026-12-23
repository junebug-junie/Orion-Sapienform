-- ORION-MIGRATION-REQUIRED-BY: orion-hub, orion-durable-runs
-- What Orion did about a concern they took on, waiting for the next daily letter (design
-- docs/superpowers/specs/2026-12-20-carry-what-woke-me-design.md, patch C2).
--
-- Written by orion-hub when a carry run on the route next_letter completes
-- (services/orion-hub/scripts/intention_order.py). One row per carry: the row closes Orion's act.
-- Read by orion-durable-runs when it writes the letter (app/orion_day_store.py). It sets used_by_letter_date on the
-- rows that letter was shown. NULL after three days: no letter used it.
--   ref         intention:<concern id>, the act's object_ref.
--   about_ref   what the concern was about: attention_win:<win id>. The key that joins a reply to the thought the win woke
--               (prime_thought_attention.woke_ref, which Orion reads already). It names a win Orion took on, so it is an
--               offered one: it says nothing about any other win.
--   reply_text  Orion's own reply, whole.
--   tool_calls  how many tools the run called, over all its tries (orion_turn_step). 0: it looked nothing up. NULL: not
--               known, because steps are missing, or an earlier try shows no call and its record cannot be checked.
--
-- Grants are separate files: scripts/sql/2026-12-22_grant_services_attention_win_carry.sql (the two services) and
-- scripts/sql/2026-12-22_grant_orion_readonly_orion_letter_input.sql.
-- Additive and idempotent. Apply before deploying either service:
--   docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
--     < services/orion-sql-db/manual_migration_orion_letter_input_v1.sql
CREATE TABLE IF NOT EXISTS orion_letter_input (
    correlation_id text PRIMARY KEY,
    source text NOT NULL,
    ref text NOT NULL,
    about_ref text,
    tool_calls integer CHECK (tool_calls >= 0),
    reply_text text NOT NULL CHECK (length(btrim(reply_text)) > 0),
    stored_at timestamptz NOT NULL DEFAULT now(),
    used_by_letter_date date
);
CREATE INDEX IF NOT EXISTS idx_orion_letter_input_unused
    ON orion_letter_input (stored_at) WHERE used_by_letter_date IS NULL;
