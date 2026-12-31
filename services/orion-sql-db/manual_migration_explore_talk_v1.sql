-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- Explore-talk bridge storage (spec docs/superpowers/specs/2026-12-11-body-car-
-- explore-talk-spec.md; issues #5034 and #5035).
--
-- WHY ONLY HUB IS NAMED: the header names services that FAIL without this file.
-- orion-hub is the table's single writer (ExploreTalkStore.record is the one
-- choke point), and without the table every tick decision survives only as a
-- Hub log line -- the exact failure issue #5034 exists to close, and why the
-- audio patch is blocked on it. orion-sql-writer also reads turn_origin back
-- for the memory initiator but deliberately does NOT fail when the column is
-- absent: its boot check (services/orion-sql-writer/app/main.py ->
-- set_chat_turn_origin_ready) omits the stamp and keeps the turn, so naming it
-- here would claim a hard dependency the writer was built not to have.
--
-- WHY THIS EXISTS: the design left each quiet-clock tick as "a Hub log line until
-- issue #5034 lands", and that log dies with the Hub process (uvicorn, no
-- workers, services/orion-hub/Dockerfile). A Hub restart or a dropped Pi socket
-- already clears the in-process timer, so after the fact nothing durable said
-- whether the clock fired, stayed silent, or was cleared because the lease ended
-- -- the exact gap manual_migration_endogenous_outreach_decisions_v1.sql closed
-- for outreach decisions, replayed here. The audio patch does not merge without
-- this table (issue #5034).
--
-- Single writer: services/orion-hub/scripts/explore_talk.py::ExploreTalkStore.record
-- (the one choke point every tick decision funnels through).
--
-- turn_origin (issue #5034, second half): each spoken chat turn row says whether
-- it was the quiet clock (car_clock), Juniper's voice at the car (car_voice),
-- or text she typed (typed). A browser mic turn stays NULL, like every row
-- from before this column existed, and like a lane that does not stamp (HTTP
-- fallback, retro guest). The AI Town mirror gets the same column. That mirror
-- is hidden from orion_readonly on purpose (scripts/sql/scope_orion_readonly_off_aitown.sql).
-- This file runs as the migration role, which can see the table. IF EXISTS
-- skips only a database that never created the mirror. It does not skip a
-- table the read role is walled off from, and it does not grant that role
-- the town table.
--
-- Apply: psql "$POSTGRES_URI" -f services/orion-sql-db/manual_migration_explore_talk_v1.sql

create table if not exists explore_talk_tick_log (
    tick_id text primary key,
    decided_at timestamptz not null default now(),
    -- spoke: a line was produced and queued to the car socket.
    -- empty_line: the turn produced no text -- a failed tick by the spec.
    -- skipped_*: the clock did not speak, with the reason column naming which gate.
    -- clock_armed: a verified car socket attached and the clock may fire; the
    -- only row written before any tick, so a blank table is never ambiguous
    -- with "the switch was off" -- an armed session always leaves this row.
    -- playback_line_complete / playback_line_partial: one verdict per
    -- correlation_id, written once every chunk of that line is accounted for.
    -- complete means every chunk was accepted (she heard the whole line);
    -- partial means at least one failed. The per-chunk rows stay as the
    -- evidence; these two answer "how many lines did she hear to the end",
    -- which per-chunk rows alone cannot.
    -- playback_line_unresolved: the line was never accounted for to the end --
    -- the car socket dropped or Hub restarted mid-reply, or the per-line map
    -- evicted it. It counts toward the denominator of "lines she heard to the
    -- end" instead of vanishing; result_json says how many chunks were seen.
    -- playback_line_dispatched: written when Hub queues a reply's audio to a
    -- car socket (review round 3: registration at SEND time, so a car that
    -- dies before reporting even one chunk still gets resolved). It is also
    -- the sweep's anchor at Hub boot: a dispatched correlation_id with no
    -- verdict row is a line that died with the process.
    -- capture_device_reported: which card CAPTURED a held clip, stamped by
    -- the Pi on the clip upload's client_audio_meta (review round 3: the
    -- play device rides the playback rows; the mic device used to exist only
    -- in whoever ran talk's terminal stderr).
    decision text not null check (decision in (
        'spoke', 'empty_line', 'skipped_lease', 'skipped_turn_running',
        'skipped_no_browser_thread', 'skipped_no_runner', 'socket_dropped',
        'quiet_cleared_user_turn', 'session_ended_latch',
        'playback_device_accepted', 'playback_device_failed',
        'playback_line_complete', 'playback_line_partial',
        'playback_line_unresolved', 'playback_line_dispatched',
        'capture_device_reported',
        'car_claim_refused', 'clock_armed'
    )),
    reason text,
    lease_id text,
    session_id text,
    correlation_id text,
    result_json jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);

create index if not exists idx_explore_talk_tick_log_decided_at
    on explore_talk_tick_log (decided_at desc);
create index if not exists idx_explore_talk_tick_log_decision
    on explore_talk_tick_log (decision, decided_at desc);

-- Idempotent CHECK swap: if this file was applied before playback_line_unresolved
-- existed (PR #5093 round 2 added it), the table above is skipped by IF NOT
-- EXISTS and the old CHECK would reject the new row. Drop any check on the
-- decision column and re-add the current list, so re-running this file always
-- converges to the CHECK written above.
DO $$
DECLARE
    con text;
BEGIN
    FOR con IN
        SELECT conname FROM pg_constraint
        WHERE conrelid = 'explore_talk_tick_log'::regclass
          AND contype = 'c'
          AND pg_get_constraintdef(oid) LIKE '%decision%'
    LOOP
        EXECUTE format('ALTER TABLE explore_talk_tick_log DROP CONSTRAINT %I', con);
    END LOOP;
END $$;
alter table explore_talk_tick_log add constraint explore_talk_tick_log_decision_check
    check (decision in (
        'spoke', 'empty_line', 'skipped_lease', 'skipped_turn_running',
        'skipped_no_browser_thread', 'skipped_no_runner', 'socket_dropped',
        'quiet_cleared_user_turn', 'session_ended_latch',
        'playback_device_accepted', 'playback_device_failed',
        'playback_line_complete', 'playback_line_partial',
        'playback_line_unresolved', 'playback_line_dispatched',
        'capture_device_reported',
        'car_claim_refused', 'clock_armed'
    ));

-- turn_origin is stamped by exactly three lanes, so the database says so too:
-- a free-text column would let a typo ("car-clock") read back as a real lane
-- and quietly change every count of "turns Orion authored". The file has never
-- been applied (Juniper holds the live run), so the constraint is added here
-- rather than bolted on by a second migration.
alter table chat_history_log add column if not exists turn_origin text
    check (turn_origin is null or turn_origin in ('car_clock', 'car_voice', 'typed'));
alter table if exists aitown_chat_history_log add column if not exists turn_origin text
    check (turn_origin is null or turn_origin in ('car_clock', 'car_voice', 'typed'));

-- orion_readonly SELECT. New tables also pick up the postgres default ACL
-- ({orion_readonly=r/postgres}), and this line is the explicit grant so a
-- database without that default still lets Orion read the tick log. The town
-- mirror is not granted here.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly') THEN
        GRANT SELECT ON explore_talk_tick_log TO orion_readonly;
    END IF;
END $$;
