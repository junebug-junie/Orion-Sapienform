-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- One row for each press in Hub's Embodiment panel that the Hub tried to send to the car body.
-- Spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md ("Hub").
-- Written and read by orion-hub (services/orion-hub/scripts/embodiment_request_log.py).
--
--   route        operator (window, STOP, jog, label, talk) or roam (start, stop, set_intent).
--   who          who the panel acts as. It is not proof of who pressed: the page has no login.
--   caller_addr  the caller as uvicorn gives it. Through tailscale serve on this host that is the device's address.
--   detail       the request as it was sent, without the fields that have their own column.
--   state        sending: the Hub stopped before it knew the end. answered: the car replied. no_answer: nothing came
--                back in time. send_failed: the Hub could not say that it left.
--   sends        how many times it went out. A STOP is repeated until the car answers.
--   ok, reason   the car's own answer.
--   taken_at     STOP only: the car said yes. It can come after the wait, so it can be set beside no_answer.
--   stopped_at   STOP only: the car reported both motors at zero after it took the STOP. NULL: never heard, or a newer
--                STOP was pressed first.
-- Read grant for Orion: scripts/sql/2026-12-25_grant_orion_readonly_body_operator_request.sql
-- Additive and idempotent.
CREATE TABLE IF NOT EXISTS body_operator_request (
    request_id text PRIMARY KEY,
    route text NOT NULL,
    op text NOT NULL,
    who text NOT NULL,
    caller_addr text,
    asked_at timestamptz NOT NULL,
    detail jsonb NOT NULL,
    state text NOT NULL CHECK (state IN ('sending', 'answered', 'no_answer', 'send_failed')),
    sends integer NOT NULL DEFAULT 0,
    ok boolean,
    reason text,
    finished_at timestamptz,
    taken_at timestamptz,
    stopped_at timestamptz
);
CREATE INDEX IF NOT EXISTS idx_body_operator_request_asked_at ON body_operator_request (asked_at DESC);
