-- Explore-talk bridge storage (spec docs/superpowers/specs/2026-12-11-body-car-
-- explore-talk-spec.md; issues #5034 and #5035).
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
-- Single writer: services/orion-hub/scripts/explore_talk.py::ExploreTalkTickStore.record
-- (the one choke point every tick decision funnels through).
--
-- turn_origin (issue #5034, second half): each spoken chat turn row says whether
-- it was the quiet clock (car_clock), Juniper's voice at the car (car_voice),
-- text she typed (typed), or a browser mic turn (browser_voice). NULL means a
-- turn from before this column existed, or a lane that does not stamp (HTTP
-- fallback, retro guest). Column-for-column identical on the AI Town mirror
-- table, matching the existing chat_history_log / aitown_chat_history_log rule.
--
-- Apply: psql "$POSTGRES_URI" -f services/orion-sql-db/manual_migration_explore_talk_v1.sql

create table if not exists explore_talk_tick_log (
    tick_id text primary key,
    decided_at timestamptz not null default now(),
    -- spoke: a line was produced and queued to the car socket.
    -- empty_line: the turn produced no text -- a failed tick by the spec.
    -- skipped_*: the clock did not speak, with the reason column naming which gate.
    decision text not null check (decision in (
        'spoke', 'empty_line', 'skipped_lease', 'skipped_turn_running',
        'skipped_no_browser_thread', 'skipped_no_runner', 'socket_dropped',
        'quiet_cleared_user_turn', 'session_ended_latch'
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

alter table chat_history_log add column if not exists turn_origin text;
alter table if exists aitown_chat_history_log add column if not exists turn_origin text;
