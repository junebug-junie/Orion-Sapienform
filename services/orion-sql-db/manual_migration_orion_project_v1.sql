-- ORION-MIGRATION-REQUIRED-BY: orion-harness-governor
-- Swing B: Orion's own projects (safe-sandbox 2026-12-03 / design 2026-12-06).
-- Folder lives at /mnt/orion-fcc/projects/<project_id>; dig project open|list|close.
-- Additive DDL only (auto-apply allowlist). Grants are a separate hand-applied file:
--   scripts/sql/2026-12-06_grant_orion_readonly_orion_project.sql
-- (GRANT / DO blocks are refused by apply_post_pull_migrations.py.)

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
