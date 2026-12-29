-- ORION-MIGRATION-REQUIRED-BY: orion-durable-runs
-- Emergence graph backbone Swing 1 (docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md).
--
-- emergence_projector_run: one row per periodic projector run projecting Postgres + orion_bus_synapse
--   (+ optional scratch wiki) into FalkorDB graph ``orion_emergence``. Insert-only.
-- emergence_sighting: structural invariant sightings with both the deterministic scaffolding account
--   and the observed surplus. Content-addressed PK (``sighting_id``) so repeated 30-day passes upsert
--   ``last_seen_at`` / ``run_id`` without duplicate spam.
--
-- LOCKED DOOR (NOT granted to orion_readonly — stays closed):
--   Orion must NOT read live emergence sightings passively (prevents real-time Goodharting and keeps
--   the locked-door boundary intact until Swing 2 approves scoped per-request unlocks via Orion's Asking).
-- Additive only.

CREATE TABLE IF NOT EXISTS public.emergence_projector_run (
    run_id                   text PRIMARY KEY,
    window_days              integer NOT NULL,
    graph_name               text NOT NULL,
    node_count               integer NOT NULL,
    edge_count               integer NOT NULL,
    designed_edge_count      integer NOT NULL,
    observed_edge_count      integer NOT NULL,
    total_episodes           integer NOT NULL,
    routine_zero_episodes    integer NOT NULL,
    routine_zero_ratio       double precision NOT NULL,
    sightings_by_invariant   jsonb NOT NULL DEFAULT '{}'::jsonb,
    falkor_nodes_written     integer NOT NULL DEFAULT 0,
    falkor_edges_written     integer NOT NULL DEFAULT 0,
    falkor_pruned_stale      boolean NOT NULL DEFAULT false,
    elapsed_sec              double precision NOT NULL DEFAULT 0.0,
    status                   text NOT NULL,
    error                    text,
    read_back_to             jsonb NOT NULL DEFAULT '{}'::jsonb,
    stored_at                timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_emergence_projector_run_stored ON public.emergence_projector_run (stored_at DESC);

CREATE TABLE IF NOT EXISTS public.emergence_sighting (
    sighting_id              text PRIMARY KEY,
    run_id                   text NOT NULL REFERENCES public.emergence_projector_run (run_id),
    invariant                text NOT NULL,
    domain_kind              text NOT NULL DEFAULT 'cognitive',
    seed_ref                 text NOT NULL,
    surfaces                 text[] NOT NULL DEFAULT '{}'::text[],
    path_refs                text[] NOT NULL DEFAULT '{}'::text[],
    observed_at              timestamptz,
    scaffolding_account      text NOT NULL,
    surplus_summary          text NOT NULL,
    epistemic_verified       boolean,
    metrics                  jsonb NOT NULL DEFAULT '{}'::jsonb,
    first_seen_at            timestamptz NOT NULL DEFAULT now(),
    last_seen_at             timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_emergence_sighting_invariant_seen ON public.emergence_sighting (invariant, last_seen_at DESC);
CREATE INDEX IF NOT EXISTS idx_emergence_sighting_domain_seen ON public.emergence_sighting (domain_kind, last_seen_at DESC);
CREATE INDEX IF NOT EXISTS idx_emergence_sighting_seed ON public.emergence_sighting (seed_ref);

COMMENT ON TABLE public.emergence_projector_run IS
    'Emergence graph Swing 1 projector run receipts. NOT granted to orion_readonly — stays closed (locked door).';
COMMENT ON TABLE public.emergence_sighting IS
    'Emergence graph Swing 1 structural invariant sightings. NOT granted to orion_readonly — stays closed (locked door).';
