-- Undo manual_migration_body_house_map_v1.sql. DESTRUCTIVE: every look embedding, belief, guess, route and refusal goes.
-- Juniper's yes first. Stop orion-sql-writer and orion-body-roam on the new code before it, or their writes fail.
DROP TABLE IF EXISTS body_place_refused;
DROP TABLE IF EXISTS body_place_forgotten;
DROP TABLE IF EXISTS body_place_route;
ALTER TABLE body_roam_decision
    DROP COLUMN IF EXISTS map_state,
    DROP COLUMN IF EXISTS place_refused,
    DROP COLUMN IF EXISTS route_guess,
    DROP COLUMN IF EXISTS place_sure,
    DROP COLUMN IF EXISTS belief,
    DROP COLUMN IF EXISTS embedding_model,
    DROP COLUMN IF EXISTS look_embedding;
