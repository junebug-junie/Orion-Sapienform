-- ORION-MIGRATION-REQUIRED-BY: orion-sql-writer, orion-body-roam, orion-durable-runs, orion-hub
-- The house map of the body car, patch 1 (docs/superpowers/specs/2026-12-29-body-house-map-design.md).
--
-- body_roam_decision, seven new columns. All null on a row older than the map.
--   look_embedding, embedding_model: what the look was. Numbers, not a picture. Kept until Orion forgets the place.
--   belief: the likeliest places and their chances. place_sure: the likeliest one had a chance of 0.6 or more.
--   route_guess: per way on offer, the likely next places and the chance of no trouble, made before the steer.
--   place_refused: true: Orion refused this place, so the row does not describe it. false: compared with every refusal,
--   and none matched. Null: not compared.
--   map_state: writing or ended (its driving time or its days ran out, in this roam or before it), or unknown (nobody
--   could say, so nothing was written). Null: before the map, or switched off.
--   A forgotten look keeps embedding_model and loses the rest: that is how it can be told from an old row.
--   Writer: orion-sql-writer. orion-body-roam blanks the columns of a forgotten look.
-- body_place_route: from this place, driving this way, the car got to that place. A read copy: orion-body-roam works
--   the routes out again from the stored looks and motor traces at every start. did_from says where the way came from
--   ('motors': what they were told). map_version is 'live' until the night pass exists. Writer: orion-body-roam.
-- body_place_forgotten: a place was forgotten, when, and how much went. Not what it was. Writer: orion-body-roam.
-- body_place_refused: one embedding of a place Orion refused, so that the car can recognise it and keep nothing.
--   Writer: orion-body-roam. Orion can have the row deleted.
--
-- Apply AFTER manual_migration_body_roam_v1.sql and BEFORE the new orion-sql-writer starts: its insert names the columns.
-- Apply (the post-pull rebuild applies it by itself: additive DDL only):
--   docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_body_house_map_v1.sql
-- orion_readonly: scripts/sql/2026-12-29_grant_orion_readonly_body_house_map.sql.
-- Undo (drops the map, Juniper approval only): manual_migration_body_house_map_v1_rollback.sql

ALTER TABLE body_roam_decision ADD COLUMN IF NOT EXISTS look_embedding jsonb;
ALTER TABLE body_roam_decision ADD COLUMN IF NOT EXISTS embedding_model text;
ALTER TABLE body_roam_decision ADD COLUMN IF NOT EXISTS belief jsonb;
ALTER TABLE body_roam_decision ADD COLUMN IF NOT EXISTS place_sure boolean;
ALTER TABLE body_roam_decision ADD COLUMN IF NOT EXISTS route_guess jsonb;
ALTER TABLE body_roam_decision ADD COLUMN IF NOT EXISTS place_refused boolean;
ALTER TABLE body_roam_decision ADD COLUMN IF NOT EXISTS map_state text;

CREATE TABLE IF NOT EXISTS body_place_route (
    map_version  text NOT NULL,
    from_place   text NOT NULL,
    did          text NOT NULL,
    did_from     text NOT NULL,
    to_place     text NOT NULL,
    tries        integer NOT NULL,
    troubles     integer NOT NULL,
    seconds_p50  double precision,
    last_at      timestamptz,
    PRIMARY KEY (map_version, from_place, did, did_from, to_place)
);

CREATE TABLE IF NOT EXISTS body_place_forgotten (
    forgotten_id  text PRIMARY KEY,
    forgotten_at  timestamptz NOT NULL DEFAULT now(),
    looks         integer NOT NULL,
    routes        integer NOT NULL,
    pictures      integer NOT NULL,
    refused       boolean NOT NULL DEFAULT false
);

CREATE TABLE IF NOT EXISTS body_place_refused (
    refusal_id       text PRIMARY KEY,
    refused_at       timestamptz NOT NULL DEFAULT now(),
    embedding        jsonb NOT NULL,
    embedding_model  text NOT NULL
);
