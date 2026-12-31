-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- Who asked for a wonder question outside a sitting, and when. The next opening sitting offers it first, once.
-- Writer: orion-hub (PostgresWonderStore.ask_for_question). The words stay their first author's (words_by).
ALTER TABLE wonder_thread ADD COLUMN IF NOT EXISTS asked_by text;  -- juniper or orion
ALTER TABLE wonder_thread ADD COLUMN IF NOT EXISTS asked_at timestamptz;
ALTER TABLE wonder_thread ADD COLUMN IF NOT EXISTS asked_in text;  -- the turn it was asked in; empty from her page
ALTER TABLE wonder_thread ADD COLUMN IF NOT EXISTS asked_before jsonb NOT NULL DEFAULT '[]'::jsonb;  -- earlier askings: by, at, in
