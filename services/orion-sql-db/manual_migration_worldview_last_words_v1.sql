-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- What each of Orion's beliefs, findings and concepts said when Hub last read their graph
-- (docs/superpowers/plans/2026-12-31-way-round-build.md, part 6d).
--
-- Hub compares the graph with this copy at the start and the end of its curiosity runs, and once an hour. The first read of a node only
-- fills its row. A read that failed, or that filled the row limit, changes nothing here.
--
-- Writer and only reader: orion-hub (services/orion-hub/scripts/mind_changes.py), while WAY_ROUND_CHANGES_ENABLED is on.
-- Grants: scripts/sql/2026-12-31_grant_services_mind_change.sql
-- Additive and safe to run again. Rollback: DROP TABLE worldview_last_words;

CREATE TABLE IF NOT EXISTS worldview_last_words (
    node_key         text PRIMARY KEY,                 -- prior:<id>, finding:<id> or concept:<id>
    label            text NOT NULL CHECK (label IN ('Prior', 'Finding', 'Concept')),
    node_id          text NOT NULL,
    words            text,                             -- NULL: the node has no sentence
    words_property   text,                             -- the property the sentence was read from
    words_sha        text,
    confidence       double precision,
    status           text,
    times_tested     integer,                          -- beliefs only
    run_id           text,                             -- the run that made it, as the node says
    last_run_id      text,                             -- the run that touched it last, as the node says
    seen_at          timestamptz NOT NULL,             -- when the last read that saw it began
    gone_at          timestamptz                       -- the first full read that did not find it
);
