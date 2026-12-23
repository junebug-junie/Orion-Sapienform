-- ORION-MIGRATION-REQUIRED-BY: none only makes the lookup by message fast; nothing breaks without it
-- Every attempt at one chat message, by the message id (issue #5655). Its own file: CONCURRENTLY can not run in a
-- transaction. Apply after manual_migration_chat_turn_attempts_v1.sql, which adds the column.
create index concurrently if not exists idx_harness_turn_trace_chat_correlation_id
    on harness_turn_trace (chat_correlation_id) where chat_correlation_id is not null;
