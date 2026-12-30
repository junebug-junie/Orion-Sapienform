-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- The two rivals of each position Orion takes, for wonders test 2 (docs/superpowers/specs/2026-12-25-orion-wonders-design.md,
-- section 8). Not Orion's words: another run of the same model wrote them (orion/curiosity/wonder_rival.py).
-- Writer: orion-hub, which may only insert. Blind to orion_readonly until test 2 is read, as wonder_stand is.
--   version   a wonder_stand version whose move is 'first' or 'change'. A 'keep' keeps the rivals of the version it keeps.
--   material  for 'notes': the refs its life material came from, and those that gave no words. No words here.
CREATE TABLE IF NOT EXISTS wonder_rival (
    stand_id text NOT NULL,
    version int NOT NULL,
    rival text NOT NULL CHECK (rival IN ('bare', 'notes')),
    holds text NOT NULL,
    because text,
    so text,
    served_model text,
    prompt_sha256 text NOT NULL,
    material jsonb NOT NULL DEFAULT '{}',
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (stand_id, version, rival),
    FOREIGN KEY (stand_id, version) REFERENCES wonder_stand
);
