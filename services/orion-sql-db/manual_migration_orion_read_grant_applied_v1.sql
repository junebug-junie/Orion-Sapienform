-- ORION-MIGRATION-REQUIRED-BY: none -- written only by scripts/apply_orion_readonly_grant.py, which says so and goes on when the table is missing
-- Which read grants were applied for Orion, and when (issue #5870). One row for each run of a grant file, written in the
-- same transaction as the grant, so the row and the grant cannot disagree. No row for a grant applied before this table.
--
-- approved_by: standing_yes (Juniper's yes of 2026-12-23 for plain reads), juniper_prompt (she said yes to this file at
-- the prompt) or juniper_typed (she typed yes at a terminal). The question she was asked is not stored: it may describe
-- something Orion must not see. It stays in ~/.orion/applied_grants.log on athena.
--
-- Safe for the post-pull auto-apply: one new table. Orion's read of it is
-- scripts/sql/2026-12-24_grant_orion_readonly_read_grant_applied.sql.
-- Rollback (additive): DROP TABLE orion_read_grant_applied;

CREATE TABLE IF NOT EXISTS orion_read_grant_applied (
    grant_file   TEXT NOT NULL,                       -- path in the repo
    file_blob    TEXT NOT NULL,                       -- git blob id of the text that ran
    applied_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    approved_by  TEXT NOT NULL CHECK (approved_by IN ('standing_yes', 'juniper_prompt', 'juniper_typed')),
    PRIMARY KEY (grant_file, applied_at)
);
