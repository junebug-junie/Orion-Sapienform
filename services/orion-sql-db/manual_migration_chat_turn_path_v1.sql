-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-hub
-- One chat message gets one reply (issue #5683).
--
-- chat_turn_path: one row per message Hub hands to a durable run. Hub writes it BEFORE the run is
-- submitted (orion/hub/chat_turn_path.py, the only writer), so a durable turn can be refused when its
-- message is unknown, was given to live chat, or belongs to another session. Hub writes Postgres directly
-- here, not over the bus: the claim must be atomic before a turn starts, and a process that can publish on
-- the bus must not be able to forge one. Ordinary live chat writes no row.
--
-- reply_run_id / reply_attempt on the saved chat row: which durable run wrote the reply, and on which
-- attempt. NULL means live chat wrote it (or the row is older than this column). orion-sql-writer refuses to
-- replace a saved reply that another writer produced.
create table if not exists chat_turn_path (
    chat_correlation_id text primary key,
    path text not null check (path in ('durable', 'live')),
    session_id text not null,
    claimed_at timestamptz not null default now(),
    first_turn_at timestamptz,
    taken_live_at timestamptz
);
alter table chat_history_log add column if not exists reply_run_id text;
alter table chat_history_log add column if not exists reply_attempt integer;
alter table if exists aitown_chat_history_log add column if not exists reply_run_id text;
alter table if exists aitown_chat_history_log add column if not exists reply_attempt integer;
