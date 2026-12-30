-- ORION-MIGRATION-REQUIRED-BY: none rollback of manual_migration_orion_need_refusal_v1.sql
-- DESTRUCTIVE: removes the record of every need that rose and made no offer. Run it only with Juniper's yes.
-- orion-durable-runs goes on without the table: needs are offered as before, and GET /health says that the records wait.
BEGIN;
DROP TABLE IF EXISTS orion_need_refusal;
COMMIT;
