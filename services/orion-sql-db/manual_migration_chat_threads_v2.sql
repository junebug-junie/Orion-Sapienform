-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- Conversation threads: two indexes for the Hub's read before each of Juniper's turns (orion/hub/chat_threads.py, PICK_SQL).
-- After manual_migration_chat_threads_v1.sql. Only additive, so the pull applies it. Without them the read is right and slower.

-- Threads that were joined to a given one. The other direction uses chat_thread_move_thread_idx.
CREATE INDEX IF NOT EXISTS chat_thread_move_other_idx ON chat_thread_move (other_thread) WHERE other_thread IS NOT NULL;
-- Threads touched lately.
CREATE INDEX IF NOT EXISTS chat_thread_move_created_idx ON chat_thread_move (created_at);
