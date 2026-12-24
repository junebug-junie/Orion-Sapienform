-- ORION-MIGRATION-REQUIRED-BY: orion-hub, orion-sql-writer, orion-thought
-- What Juniper was shown, and how a message ended when nothing more will answer it (issues #5656, #5664).
--
-- shown_*: the attempt whose final reply reached her page, its text, and when. Hub writes it (orion/hub/chat_turn_path.py)
-- right before it sends the reply, and the first attempt written stays: no later attempt replaces what she already read. The text is kept here
-- because the save goes over the bus and can be lost; then this row is the only copy.
-- closed_*: she pressed Stop, or Orion chose not to answer. No attempt runs after that, and it is not a lost message.
alter table chat_turn_path add column if not exists shown_turn_id text;
alter table chat_turn_path add column if not exists shown_attempt integer;
alter table chat_turn_path add column if not exists shown_text text;
alter table chat_turn_path add column if not exists shown_at timestamptz;
alter table chat_turn_path add column if not exists closed_at timestamptz;
alter table chat_turn_path add column if not exists closed_reason text;
