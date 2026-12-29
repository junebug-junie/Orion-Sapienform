-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- Emergence graph locked door Swing 2 (docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md).
--
-- public.emergence_unlock: one row per Juniper-approved scoped unlock requested via Orion's Asking
--   in Hub (orion_ask.source_kind = 'emergence_unlock'). Stores the sanitized, blind-stripped
--   snapshot built at approval time, bounded by max_hops and expires_at, and optionally linked
--   to an orion_pursuit. Closed to orion_readonly: Orion reads approved, unexpired unlocks only
--   through Hub's live-turn endpoint (/api/orion/emergence/unlocks) so expiry and revocation take
--   effect immediately.
-- public.emergence_invitation: Juniper's "tap the glass" invitations marking a specific seed_ref
--   as invitable without injecting passive counters or forcing a turn. Orion can knock or decline.
--   Closed to orion_readonly; read through Hub's live-turn endpoint.
--
-- Additive and idempotent only (auto-applied on post-pull deploy).

CREATE TABLE IF NOT EXISTS public.emergence_unlock (
    unlock_id            text PRIMARY KEY,
    ask_id               text NOT NULL UNIQUE,
    seed_ref             text NOT NULL,
    max_hops             integer NOT NULL DEFAULT 2 CHECK (max_hops BETWEEN 1 AND 3),
    because              text NOT NULL,
    pursuit_id           text,
    status               text NOT NULL DEFAULT 'open'
                             CHECK (status IN ('open', 'closed', 'expired', 'revoked')),
    sighting_count       integer NOT NULL DEFAULT 0,
    sanitized_snapshot   jsonb NOT NULL DEFAULT '{}'::jsonb,
    approved_by          text NOT NULL DEFAULT 'juniper',
    approved_at          timestamptz NOT NULL DEFAULT now(),
    expires_at           timestamptz NOT NULL,
    closed_at            timestamptz,
    closed_reason        text
);
CREATE INDEX IF NOT EXISTS idx_emergence_unlock_status_exp
    ON public.emergence_unlock (status, expires_at DESC);
CREATE INDEX IF NOT EXISTS idx_emergence_unlock_seed
    ON public.emergence_unlock (seed_ref);
CREATE INDEX IF NOT EXISTS idx_emergence_unlock_pursuit
    ON public.emergence_unlock (pursuit_id) WHERE pursuit_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS public.emergence_invitation (
    invitation_id        text PRIMARY KEY,
    seed_ref             text NOT NULL,
    sighting_id          text,
    note                 text NOT NULL,
    status               text NOT NULL DEFAULT 'open'
                             CHECK (status IN ('open', 'knocked', 'declined', 'expired')),
    ask_id               text,
    created_at           timestamptz NOT NULL DEFAULT now(),
    expires_at           timestamptz NOT NULL,
    closed_at            timestamptz
);
CREATE INDEX IF NOT EXISTS idx_emergence_invitation_status_exp
    ON public.emergence_invitation (status, expires_at DESC);
CREATE INDEX IF NOT EXISTS idx_emergence_invitation_seed
    ON public.emergence_invitation (seed_ref);

-- An unlock follows path_refs hop by hop (services/orion-hub/scripts/emergence_routes.py). Without this index each
-- hop reads the whole sighting table. Table from manual_migration_emergence_v1.sql (Swing 1, already live).
CREATE INDEX IF NOT EXISTS idx_emergence_sighting_path_refs
    ON public.emergence_sighting USING gin (path_refs);

COMMENT ON TABLE public.emergence_unlock IS
    'Emergence graph Swing 2 approved scoped unlocks (sanitized snapshots). NOT granted to orion_readonly — read through Hub live-turn API so expiry/revocation holds.';
COMMENT ON TABLE public.emergence_invitation IS
    'Emergence graph Swing 2 Juniper tap-the-glass invitations. NOT granted to orion_readonly — read through Hub live-turn API.';
