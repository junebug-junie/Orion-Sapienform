-- ORION-MIGRATION-REQUIRED-BY: none only makes the lookup by message fast; nothing breaks without it
-- Lookups by message, by attempt, and by refused message (issues #5655, #5699). Its own file: CONCURRENTLY can not run in a
-- transaction. Apply after manual_migration_chat_turn_path_v2.sql, which adds the column.
create index concurrently if not exists idx_harness_turn_trace_chat_correlation_id
    on harness_turn_trace (chat_correlation_id) where chat_correlation_id is not null;
create index concurrently if not exists idx_chat_history_log_reply_turn_id
    on chat_history_log (reply_turn_id) where reply_turn_id is not null;
create index concurrently if not exists idx_chat_reply_refusal_message on chat_reply_refusal (chat_correlation_id);
