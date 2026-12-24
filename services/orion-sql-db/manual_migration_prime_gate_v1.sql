-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- One gate for what Prime does, and the email that tells Juniper as it happens (design
-- docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md, revision 4).
--
-- Written and read by orion-hub (services/orion-hub/scripts/prime_gate.py).
--
-- prime_gate_event: one row for each act Prime started, was held back from, or was refused.
--   gate_id        the act id Prime saved first. A refused move and a message with no act get an id made from the thought.
--   kind           take_on, curiosity_now or tell_juniper. A refused move keeps the kind Prime asked for, known or not.
--   reason         the gate's own words: which limit, which hold, why it ended.
--   to_juniper, subject, why, concern_name   Orion's own words, whole.
--   source, event_ref, deadline_at           what kind of take-on, what it is about, and the last moment its run can end.
--   ask            what Orion's reply says it needs from Juniper (its NEEDS_JUNIPER line).
--   door_fact      what the Docker door refused in that run, from the door's own record. NULL: nothing, or not read.
--   delivery       what became of the finished run's reply, as Hub's deliver route answered Prime. NULL: not delivered, or not recorded.
--   state          'undecided' (time ran out, which is not Orion's no) and 'promise_left' (a promise Orion let go of, which is not a failed run)
--                  are written by the 2-hour rule (docs/superpowers/pr-reports/2026-12-24-prime-two-hour-rule-pr.md). Nothing writes them before it.
--                  'not_confirmed': the run ran to its end, and its chat reply was never confirmed as saved. It may have worked.
--   stop_asked_at  when Juniper pressed "stop this". Nothing starts for this act after that.
-- prime_gate_email: one row for each email, one for each act and step.
--   notification_ids  one for each try; the last is the newest try's.
--   next_try_at    not before this. created_at counts the 24 hours a try may still go out.
--   title          the subject line it went out with. combined: it goes out in the one email that follows a flood.
--   doubt_told_at  when a later email said that Hub could not confirm this one.
--
-- The view prime_gate_daily is in the grant file, because the automatic apply does not take views:
--   scripts/sql/2026-12-24_grant_orion_readonly_prime_gate.sql
-- Hub does not read the view. Additive and idempotent.
CREATE TABLE IF NOT EXISTS prime_gate_event (
    gate_id text PRIMARY KEY,
    actor text NOT NULL DEFAULT 'prime',
    thought_id text,
    concern_id text,
    act_id text,
    kind text NOT NULL,
    beside_move boolean NOT NULL DEFAULT false,
    state text NOT NULL CHECK (state IN ('waiting', 'starting', 'needs_juniper', 'refused', 'done', 'did_not_work', 'lost', 'stopped',
                                          'undecided', 'promise_left', 'not_confirmed')),
    reason text,
    why text,
    to_juniper text,
    subject text,
    concern_name text,
    source text,
    event_ref text,
    run_id text,
    ask text,
    door_fact text,
    delivery text,
    delivery_detail text,
    deadline_at timestamptz,
    decided_at timestamptz NOT NULL,
    started_at timestamptz,
    stop_asked_at timestamptz,
    ended_at timestamptz
);
CREATE INDEX IF NOT EXISTS idx_prime_gate_event_decided_at ON prime_gate_event (decided_at DESC);
CREATE INDEX IF NOT EXISTS idx_prime_gate_event_open ON prime_gate_event (run_id) WHERE ended_at IS NULL;

CREATE TABLE IF NOT EXISTS prime_gate_email (
    gate_id text NOT NULL REFERENCES prime_gate_event (gate_id),
    step text NOT NULL CHECK (step IN ('starting', 'waiting', 'needs_juniper', 'did_not_work', 'message')),
    status text NOT NULL CHECK (status IN ('pending', 'sending', 'sent', 'skipped', 'unknown', 'expired', 'empty', 'already_told',
                                            'switched_off')),
    notification_ids uuid[] NOT NULL DEFAULT '{}',
    tries integer NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL,
    next_try_at timestamptz,
    claimed_at timestamptz,
    sent_at timestamptz,
    title text,
    combined boolean NOT NULL DEFAULT false,
    doubt_told_at timestamptz,
    detail text,
    PRIMARY KEY (gate_id, step)
);
CREATE INDEX IF NOT EXISTS idx_prime_gate_email_unsettled ON prime_gate_email (created_at) WHERE status IN ('pending', 'sending', 'unknown');
CREATE INDEX IF NOT EXISTS idx_prime_gate_email_claimed_at ON prime_gate_email (claimed_at);
