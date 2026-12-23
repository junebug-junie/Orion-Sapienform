-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-hub, orion-thought, orion-durable-runs, orion-harness-governor
-- Every attempt at a chat message can be found, and a message that got no reply says why (issues #5655, #5699).
--
-- harness_turn_trace.chat_correlation_id: the chat message a durable attempt answered. NULL for live chat, where
-- the turn id is the message id, and for every other kind of turn. Its index is in
-- manual_migration_chat_turn_path_v2_index.sql.
-- chat_history_log.reply_turn_id: the attempt whose text is saved in that row. NULL means live chat wrote it.
-- chat_turn_path.unanswered_*: Hub found that nothing answered the message (orion/hub/chat_turn_path.py), and told_at
-- is when Juniper was told.
-- chat_reply_refusal: a reply orion-sql-writer did not save because another reply was saved for that message.
-- It holds no text: harness_turn_trace keeps the words under turn_id.
create table if not exists chat_reply_refusal (
    turn_id text primary key,
    chat_correlation_id text not null,
    run_id text,
    attempt integer,
    saved_run_id text,
    saved_attempt integer,
    reason text not null check (reason in ('another_writer_saved', 'later_attempt_saved')),
    refused_at timestamptz not null default now()
);
-- Juniper's words, kept at the claim: when no run was ever registered they are stored nowhere else.
alter table chat_turn_path add column if not exists message text;
alter table chat_turn_path add column if not exists unanswered_reason text;
alter table chat_turn_path add column if not exists unanswered_at timestamptz;
alter table chat_turn_path add column if not exists told_at timestamptz;
alter table chat_history_log add column if not exists reply_turn_id text;
alter table if exists aitown_chat_history_log add column if not exists reply_turn_id text;
alter table harness_turn_trace add column if not exists chat_correlation_id text;
