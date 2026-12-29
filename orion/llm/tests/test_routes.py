from __future__ import annotations

from orion.llm.routes import (
    ACCEPTED_LLM_ROUTES,
    BACKGROUND_LLM_ROUTES,
    LLM_ROUTE_DISPLAY_ORDER,
    METACOG_LLM_ROUTES,
    SYSTEM_LLM_ROUTES,
    normalize_llm_route,
)


def test_harness_is_accepted_and_displayed() -> None:
    # `harness` (2026-08-20): the FCC/Claude Code CLI harness's own route, split off `chat`
    # for the same reason `agent` was split off `chat` on 2026-08-14 -- see the
    # ACCEPTED_LLM_ROUTES docstring in orion/llm/routes.py. Regression guard: this module
    # raises at import if a route is accepted but absent from the display order, so this test
    # mostly documents the contract rather than catching drift the import-time check wouldn't
    # already catch -- but an explicit assertion here means a future rename/removal of
    # `harness` fails a fast, readable test instead of only a RuntimeError at collection time.
    assert "harness" in ACCEPTED_LLM_ROUTES
    assert "harness" in LLM_ROUTE_DISPLAY_ORDER


def test_harness_is_not_a_valid_general_caller_override() -> None:
    # Review caught this live 2026-08-20: `harness` being in ACCEPTED_LLM_ROUTES made it a valid
    # override at normalize_llm_route()'s three real call sites (orion-actions,
    # orion-cortex-exec, Hub's cortex_request_builder.py) even though SYSTEM_LLM_ROUTES already
    # said it should never be a general caller's choice -- that exclusion only reached Hub's UI
    # picker, not the actual server-side acceptance boundary. `harness` must resolve the same
    # way an unrecognized route does here: None, so callers fall through to their own
    # verb-based default rather than actually dispatching onto the FCC-reserved lane.
    assert normalize_llm_route("harness") is None
    assert normalize_llm_route("HARNESS") is None
    # This does not affect the real production path: anthropic_passthrough.resolve_anthropic_route
    # (what ~/.fcc/.env's MODEL=llamacpp/harness actually resolves through) never calls
    # normalize_llm_route -- it looks the route table up directly.


def test_harness_is_not_a_background_route() -> None:
    # FCC turns are interactive (Juniper is waiting on them), not a yielding lane -- unlike
    # `quick_background`, a caller choosing `harness` should get normal foreground admission,
    # not slot-slack waiting. If `harness` is ever given a `priority: "background"` route-table
    # entry, it must also be added here deliberately, not fall in by accident.
    assert "harness" not in BACKGROUND_LLM_ROUTES


def test_harness_is_a_system_route_hidden_from_the_human_picker() -> None:
    # Regression for the actual bug: an earlier version of this module claimed in a comment that
    # `harness` was "not human-interactive" with nothing that enforced it. Hub's picker filters
    # on `priority`, not on this module directly, so the claim was inert -- `harness` would have
    # been offered as an ordinary choosable Compute lane. `system` is deliberately a different
    # value from `background`: it must dispatch immediately (no slot-slack wait), just never be
    # a human's turn.
    assert "harness" in SYSTEM_LLM_ROUTES
    assert "harness" not in BACKGROUND_LLM_ROUTES


def test_metacog_background_is_accepted_background_and_displayed() -> None:
    # Second pilot of the `quick_background` pattern (2026-08-29): shares metacog's upstream
    # (circe-worker-2/GPU5) but yields for /slots slack. Nothing routes onto it by default --
    # see ORION_REVERIE_METACOG_BACKGROUND_ENABLED in services/orion-thought/.env_example.
    assert "metacog_background" in ACCEPTED_LLM_ROUTES
    assert "metacog_background" in LLM_ROUTE_DISPLAY_ORDER
    assert "metacog_background" in BACKGROUND_LLM_ROUTES
    assert "metacog_background" not in SYSTEM_LLM_ROUTES


def test_metacog_background_is_a_valid_caller_override() -> None:
    # Unlike `harness`, this is a real caller-selectable override -- reverie.py's
    # `_metacog_route()` sets it explicitly once its own flag is on.
    assert normalize_llm_route("metacog_background") == "metacog_background"
    assert normalize_llm_route("METACOG_BACKGROUND") == "metacog_background"


def test_metacog_llm_routes_share_the_deterministic_profile_pin() -> None:
    # Single source of truth for cortex-exec's and llm-gateway's independent
    # `route == "metacog"` profile-pinning checks -- review caught live 2026-08-29 that both
    # were an exact string match, so `metacog_background` silently stopped being pinned.
    assert METACOG_LLM_ROUTES <= ACCEPTED_LLM_ROUTES
    assert {"metacog", "metacog_background"} <= METACOG_LLM_ROUTES


def test_system_and_background_routes_are_mutually_exclusive() -> None:
    # orion/llm/routes.py raises at import if this is ever violated; this test exists so the
    # invariant shows up in a normal test run too, not only as an import-time RuntimeError.
    assert not (SYSTEM_LLM_ROUTES & BACKGROUND_LLM_ROUTES)
    assert SYSTEM_LLM_ROUTES <= ACCEPTED_LLM_ROUTES


def test_display_order_still_matches_accepted_routes() -> None:
    # orion/llm/routes.py already asserts this at import time; this test exists so the
    # invariant shows up in a normal test run's output too, not only as an import-time
    # RuntimeError from an unrelated test file that happened to import the module first.
    assert set(LLM_ROUTE_DISPLAY_ORDER) == set(ACCEPTED_LLM_ROUTES)
    assert len(LLM_ROUTE_DISPLAY_ORDER) == len(set(LLM_ROUTE_DISPLAY_ORDER))


def test_chat_burst_is_a_system_route_the_pool_places() -> None:
    # `chat-burst` (2026-09-21) is still an accepted, displayed, system-only route name (durable
    # runs and FCC still send it until stage 4). Lending and the operator gate are the GPU pool's
    # now (config/gpu_pool.yaml: chat-burst -> class agent; gpu0 is borrowable only while lent),
    # so the gateway-side BURST / OPERATOR_GATED / CHAT_BURST_LENDS constants are gone.
    import orion.llm.routes as routes
    from orion.llm.routes import fcc_model_for_route

    assert "chat-burst" in ACCEPTED_LLM_ROUTES
    assert "chat-burst" in LLM_ROUTE_DISPLAY_ORDER
    assert "chat-burst" in SYSTEM_LLM_ROUTES
    assert "chat-burst" not in BACKGROUND_LLM_ROUTES
    for gone in ("BURST_LLM_ROUTES", "OPERATOR_GATED_LLM_ROUTES", "CHAT_BURST_LENDS_ROUTE"):
        assert not hasattr(routes, gone), gone
    assert normalize_llm_route("chat-burst") is None
    assert fcc_model_for_route("chat-burst") is None


def test_turn_routes_are_accepted_system_only_and_known_to_the_pool() -> None:
    # 2026-10-06 thermal redesign D4: the interactive twin of metacog. Both route
    # registries must carry them (the pool YAML places them; this module catalogs them), and they
    # stay off the human picker / override paths (SYSTEM_LLM_ROUTES).
    from orion.gpu_pool.config import load_pool_config
    from orion.llm.routes import METACOG_LLM_ROUTES, fcc_model_for_route

    pool_routes = load_pool_config().routes
    for name in ("metacog_turn", "quick_turn"):
        assert name in ACCEPTED_LLM_ROUTES and name in LLM_ROUTE_DISPLAY_ORDER
        assert name in SYSTEM_LLM_ROUTES and name not in BACKGROUND_LLM_ROUTES
        assert normalize_llm_route(name) is None
        assert fcc_model_for_route(name) is None
        assert pool_routes[name].priority == "interactive"
    # same worker as metacog: the gateway must pin the metacog profile for it too
    assert "metacog_turn" in METACOG_LLM_ROUTES
    # quick_turn's caller is cortex-exec's pre-turn repair-pressure probe (2026-10-23); it is the
    # fast class, not metacog, so it must NOT be pinned to the metacog profile.
    assert pool_routes["quick_turn"].work_class == "fast"
    assert "quick_turn" not in METACOG_LLM_ROUTES
    # no caller sends agent on a live turn yet: no route without its caller (keyword cathedral)
    assert "agent_turn" not in pool_routes


def test_every_accepted_route_is_a_pool_route() -> None:
    # The two registries drift silently otherwise: an accepted name the pool does not list is
    # refused by the gateway (route_not_in_pool) at call time.
    from orion.gpu_pool.config import load_pool_config

    assert ACCEPTED_LLM_ROUTES <= set(load_pool_config().routes)


def test_quick_embodied_is_system_only_but_cortex_may_override_with_it():
    from orion.llm.routes import (
        CORTEX_OVERRIDE_SYSTEM_ROUTES,
        SYSTEM_LLM_ROUTES,
        normalize_llm_route,
    )

    assert "quick_embodied" in SYSTEM_LLM_ROUTES
    # Hub and orion-actions call without allow_system: still refused there.
    assert normalize_llm_route("quick_embodied") is None
    assert normalize_llm_route("quick_embodied", allow_system=CORTEX_OVERRIDE_SYSTEM_ROUTES) == "quick_embodied"
    # The exceptions are named: quick_embodied, judge (harness finalize's 5b judge off a hold,
    # 2026-11-12), understanding_judge (the check of Orion's standing picture, 2026-12-23),
    # and metacog_perception (vision-council scene interpretation through cortex, 2026-12-25).
    # quick_turn is the thin turn's stance and reply (2026-12-27).
    # Other system routes stay refused even for cortex.
    assert CORTEX_OVERRIDE_SYSTEM_ROUTES == {
        "quick_embodied", "judge", "understanding_judge", "metacog_perception", "quick_turn",
    }
    assert normalize_llm_route("quick_turn") is None
    assert normalize_llm_route("metacog_perception") is None
    assert normalize_llm_route("metacog_perception", allow_system=CORTEX_OVERRIDE_SYSTEM_ROUTES) == "metacog_perception"
    for route in SYSTEM_LLM_ROUTES - CORTEX_OVERRIDE_SYSTEM_ROUTES:
        assert normalize_llm_route(route, allow_system=CORTEX_OVERRIDE_SYSTEM_ROUTES) is None


def test_memory_distill_is_open_to_the_thread_keeper_and_to_no_other_verb():
    """It asks for gpu1 at system priority. Living memory names it too and has always been refused; opening it to every verb would move
    that work to another model without anybody deciding it."""
    from orion.llm.routes import CORTEX_OVERRIDE_SYSTEM_ROUTES, override_routes_for

    assert override_routes_for("chat_thread_keep") == CORTEX_OVERRIDE_SYSTEM_ROUTES | {"memory_distill"}
    for verb in ("memory_use_reading_v1", "chat_general", "", None):
        assert override_routes_for(verb) == CORTEX_OVERRIDE_SYSTEM_ROUTES
