-- ORION-MIGRATION-REQUIRED-BY: orion-harness-governor
-- Swing B: Orion's own projects (safe-sandbox 2026-12-03 / design 2026-12-06).
-- Folder lives at /mnt/orion-fcc/projects/<project_id>; dig project open|list|close.
-- Additive only. Narrow INSERT/UPDATE for orion_readonly is temporary until D1
-- (per-service Postgres roles) gives dig/governor a write role.

CREATE TABLE IF NOT EXISTS orion_project (
    project_id      text PRIMARY KEY,
    title           text NOT NULL,
    why             text NOT NULL,
    status          text NOT NULL,
    workdir         text NOT NULL,
    opened_at       timestamptz NOT NULL,
    closed_at       timestamptz,
    last_step_corr  text,
    CONSTRAINT orion_project_status_ck CHECK (status IN ('active', 'paused', 'closed'))
);
CREATE INDEX IF NOT EXISTS idx_orion_project_status ON orion_project (status);
CREATE INDEX IF NOT EXISTS idx_orion_project_opened ON orion_project (opened_at);

DO $$ BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly') THEN
    GRANT SELECT, INSERT, UPDATE ON public.orion_project TO orion_readonly;
  END IF;
END $$;
