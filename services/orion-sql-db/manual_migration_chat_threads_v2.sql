-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- Conversation threads: indexes for the Hub's read before each of Juniper's turns (orion/hub/chat_threads.py, PICK_SQL).
-- After manual_migration_chat_threads_v1.sql. Only additive, so the pull applies it. Without them the read is right and slower.

-- Threads that were joined to a given one. The other direction uses chat_thread_move_thread_idx.
CREATE INDEX IF NOT EXISTS chat_thread_move_other_idx ON chat_thread_move (other_thread) WHERE other_thread IS NOT NULL;
-- Threads touched lately.
CREATE INDEX IF NOT EXISTS chat_thread_move_created_idx ON chat_thread_move (created_at);
-- Which threads were let go or joined to another, to count the ones that were not read, and which fixes were taken back.
CREATE INDEX IF NOT EXISTS chat_thread_move_gone_idx ON chat_thread_move (thread_id, seq) WHERE kind IN ('cut', 'join', 'let_go', 'reopen');
-- Doubts and questions about a telling, of any age.
CREATE INDEX IF NOT EXISTS chat_thread_move_doubt_idx ON chat_thread_move (thread_id, seq) WHERE kind = 'doubts';
CREATE INDEX IF NOT EXISTS chat_thread_move_source_idx ON chat_thread_move (thread_id, seq) WHERE source_ref IS NOT NULL;
