"""One definition of what an LLM route name is, shared by every service that sends one.

WHY THIS EXISTS
---------------
Two services normalized route overrides independently, and they drifted:

- `orion-cortex-exec` (`_resolve_llm_route_override`) accepted
  {chat, quick, metacog, quick_background, agent}.
- `orion-actions` (`_normalized_llm_route`) accepted only {chat, quick, metacog} and silently
  rewrote **everything else to "chat"**.

`services/orion-actions/.env` has said `ACTIONS_JOURNAL_LLM_ROUTE=quick_background` since the
key was introduced. `quick_background` is not in the older allow-list, so the operator's stated
intent was rewritten -- with no log line and no error -- into `chat`, which is circe's single-slot
131,072-token lane. Orion's journaling ran there for a 1,749-token median prompt because a stale
`if route in {...}` two services away disagreed about what routes exist.

`agent` had the same fate.

WHAT THIS MODULE DOES AND DOES NOT COVER
----------------------------------------
Imported by the three services that set or accept an `llm_route` override:

    services/orion-actions/app/main.py                     (_normalized_llm_route)
    services/orion-cortex-exec/app/executor.py             (_resolve_llm_route_override)
    services/orion-hub/scripts/cortex_request_builder.py   (POST /api/chat -- found by review
                                                            2026-08-18 carrying a THIRD copy,
                                                            also missing quick_background)

The follow-up slice named here on 2026-08-18 -- the *catalog* half, four more copies of
`("chat", "quick", "agent", "metacog")` that made `quick_background` invisible to every operator
surface -- was closed on 2026-08-19. Those now derive from this module:

    services/orion-llm-gateway/app/route_catalog.py        CATALOG_ROUTE_IDS
    services/orion-hub/scripts/llm_gateway_client.py       VALID_ROUTE_IDS + backfill + ordering
    scripts/smoke_llm_gateway_routes.py                    both the pool route-view catalog check
                                                           and the RPC dispatch loop

The Hub UI's picker (`services/orion-hub/static/js/app.js`) deliberately does NOT show every
route. It now derives from the Hub's `/api/llm-routes` (GPU pool state) and filters on the route's own `priority` field rather
than on a hardcoded name list, so a background lane is visible to operators in the catalog while
staying unpickable by a human who would only get a yielding lane's latency. That is a policy
difference expressed as a property, not another list to drift.

A neighbouring vocabulary is NOT this axis and must not be folded in here:

    "brain"  -- MEMORY_GRAPH_SUGGEST_ESCALATION_ROUTE's vocabulary
        (services/orion-hub/scripts/memory_graph_suggest.py:47) is mode, not route.
        `normalize_llm_route("brain")` returns None BY DESIGN; never route that path
        through this function without translating first.

THE FALLBACK IS `None`, NOT A ROUTE
-----------------------------------
The old fallback picked `chat` -- the largest, slowest, most contended lane in the fleet -- for
any value it did not recognise. A typo therefore cost the most expensive upstream available.

An unrecognised route now returns `None`, meaning *"no override"*: the caller falls through to
its own verb-based default mapping, which is what `orion-cortex-exec` already documented as the
correct behaviour for a rejected override. Absent is not a guess.
"""
from __future__ import annotations

from typing import FrozenSet, Mapping, Optional

#: Route names the executor will actually dispatch on. Anything else is not an override.
#: Keep in sync with `LLM_GATEWAY_ROUTE_TABLE_JSON` in `services/orion-llm-gateway/.env_example`.
#:
#: `harness` (added 2026-08-20): the Anthropic Messages passthrough route the FCC/Claude Code
#: CLI harness resolves `MODEL=llamacpp/harness` to (see anthropic_passthrough.py). Split off
#: `chat` for the same reason `agent` was split off `chat` on 2026-08-14: `chat` carries live
#: Hub chat traffic, has zero admission/concurrency throttling (priority_admission.py only
#: gates routes tagged "background"), and its worker is `n_parallel: 1` -- a single FCC harness
#: turn (up to HARNESS_FCC_TIMEOUT_SEC, owned by the harness-governor's env --
#: no literal here, it has drifted before) can occupy the only slot for the
#: whole turn. `37f4fab9c`
#: (2026-08-16) already fixed this exact class of problem for one lighter call (the "5b
#: reflection" background LLM call) by moving it off `chat`; this closes the same gap for the
#: much heavier FCC harness. As of this patch `harness` is configured as an interim alias of
#: `chat`'s own worker (same pattern `agent` used before Muse Glimmer existed) -- see
#: services/orion-llm-gateway/README.md's "Route table example" sections. That means today this
#: is a labeling/observability seam, not yet physical isolation: a live FCC turn and live chat
#: traffic still share circe-worker-1's one slot until `harness` is pointed at a distinct
#: worker or gets its own admission policy. Both `chat` and `harness` remain Juniper's own
#: reserved capacity per the 2026-07-30 note below (AI Town is the thing kept off circe, not
#: FCC) -- this split exists so the gateway can tell the two apart, not to gate one against the
#: other. `harness` is also in SYSTEM_LLM_ROUTES below: it is never meant to be a human's
#: interactive Compute choice, and that is enforced, not just documented -- see that set for why.
ACCEPTED_LLM_ROUTES: FrozenSet[str] = frozenset(
    {
        "chat",
        "quick",
        "metacog",
        "metacog_background",
        "quick_background",
        "agent",
        "harness",
        "agent-burst",
        "chat-burst",
        # Memory episode distiller (2026-10-02, spec 2026-09-30-memory-episode-redesign):
        # agent class at system priority, its own name so pool telemetry can see it.
        "memory_distill",
        "wonder",
        # Human-turn twin of metacog (2026-10-06, spec 2026-10-06-thermal-controller-redesign D4):
        # same pool class, interactive priority, so a heat shed never holds a live Hub turn.
        # System-only: see SYSTEM_LLM_ROUTES.
        "metacog_turn",
        # Fast-class twin for a live turn (2026-10-23): the pre-turn repair-pressure probe
        # (cortex-exec REPAIR_PRESSURE_PROBE_ROUTE). Interactive, never shed by heat.
        # System-only: see SYSTEM_LLM_ROUTES.
        "quick_turn",
        # Orion's own speech in AI Town (2026-10-23): fast class, interactive. System-only, but
        # cortex-exec accepts it as a caller override: see CORTEX_OVERRIDE_SYSTEM_ROUTES.
        "quick_embodied",
        # Orion's sight (2026-10-23, body-economy design A0): vision-council at pool priority
        # `perception`, never shed by heat. System-only: see SYSTEM_LLM_ROUTES.
        "metacog_perception",
        # hecate's 27B (2026-10-08): its own GPU node, agent-class work a caller asks for by name.
        "agent-deep",
        "deep.thinker.v1",
        # Orion Prime (2026-10-30): the chat worker, for Prime's thoughts. Pool priority `system`
        # since 2026-11-03 (Juniper's turn still goes first); `prime_starved` is the same call at
        # pool priority `starved`, after a try that got no seat. System-only: see SYSTEM_LLM_ROUTES.
        "prime",
        "prime_starved",
        # Orion's consent to a Claude tool call (2026-11-13): the chat worker at pool priority
        # interactive (Juniper waits on Claude's reply). System-only: see SYSTEM_LLM_ROUTES.
        "prime_consent",
        # Orion's look at a person's game screen (2026-11-18, game company patch 2): the chat worker at pool
        # priority system, under a hold Hub's Retro gateway takes. System-only: see SYSTEM_LLM_ROUTES.
        "retro_watch",
        # The finalize 5b judge of a durable run whose hold is not on a judge role (2026-11-12,
        # orion/harness/finalize.py resolve_finalize_judge_placement): gpu1, or chat's card while
        # lent, never the gpu2 seat. System-only, and cortex-exec accepts it as a caller override:
        # see SYSTEM_LLM_ROUTES and CORTEX_OVERRIDE_SYSTEM_ROUTES.
        "judge",
        "understanding_judge",
        # An investigation or a review Prime asked for (2026-12-25, issue #5159): the metacog worker at background priority,
        # in a class of its own that never reaches chat's card. Yields: see BACKGROUND_LLM_ROUTES.
        "commission",
    }
)

#: Historical spellings of `quick`, kept working because live config still carries them.
LLM_ROUTE_ALIASES = {
    "chat_quick": "quick",
    "quick_chat": "quick",
    "chat_kids_story": "quick",
}


# Display/catalog order. Every accepted route appears exactly once, and the assertion below
# makes that a load-bearing guarantee rather than a convention: adding a name to
# ACCEPTED_LLM_ROUTES without placing it here fails at import, in every service that imports
# this module, rather than silently omitting the new route from `GET /routes`, the Hub, and the
# smoke. That is the failure mode this whole module exists to stop, one layer up.
#
# Order is deliberate and is what operators read: interactive lanes first, then the yielding
# lane beside the lane it yields on, then the specialist, then the system-only harness lane
# (see SYSTEM_LLM_ROUTES below for what makes it non-interactive, and why that is enforced).
LLM_ROUTE_DISPLAY_ORDER: tuple[str, ...] = (
    "chat",
    "quick",
    "quick_background",
    "metacog",
    "metacog_background",
    "agent",
    "agent-deep",
    "deep.thinker.v1",
    "harness",
    "agent-burst",
    "chat-burst",
    "memory_distill",
    "wonder",
    "metacog_turn",
    "quick_turn",
    "quick_embodied",
    "metacog_perception",
    "prime",
    "prime_starved",
    "prime_consent",
    "retro_watch",
    "judge",
    "understanding_judge",
    "commission",
)

if set(LLM_ROUTE_DISPLAY_ORDER) != set(ACCEPTED_LLM_ROUTES) or len(
    LLM_ROUTE_DISPLAY_ORDER
) != len(ACCEPTED_LLM_ROUTES):
    raise RuntimeError(
        "LLM_ROUTE_DISPLAY_ORDER must list every accepted route exactly once; "
        f"missing={sorted(ACCEPTED_LLM_ROUTES - set(LLM_ROUTE_DISPLAY_ORDER))} "
        f"extra={sorted(set(LLM_ROUTE_DISPLAY_ORDER) - ACCEPTED_LLM_ROUTES)}"
    )


# Routes that YIELD: they wait for upstream slot slack before dispatching, so a human choosing
# one interactively buys nothing but latency. This is a property of what the route IS, not of
# how it happens to be configured right now, and that distinction is load-bearing.
#
# The gateway reports a route's `priority` from its route-table entry, so a consumer filtering
# on "priority == background" silently fails open in two real situations: a rolling deploy where
# an older gateway does not send the field at all, and a route absent from
# LLM_GATEWAY_ROUTE_TABLE_JSON (reported `not_configured`, priority null). In both, a background
# lane would be offered to a human as an ordinary one. Consumers therefore treat a route as
# background if EITHER the payload says so or it appears here -- fail-safe, never fail-open.
#
# `metacog_background` (2026-08-29): same pattern, second pilot. Live measurement on Circe found
# metacog (circe-worker-2, GPU5) is NOT capacity-starved the way the fast lane is -- 4 slots,
# ~1 completion/22s average, mostly idle when polled live -- so this is a tail-latency guard (a
# real 8.9s outlier was observed against a ~1.7-2.3s norm), not a rescue for a saturated lane.
# Default OFF: reverie.py's route override stays "metacog" until
# ORION_REVERIE_METACOG_BACKGROUND_ENABLED is flipped on, so the unmitigated failure/timeout rate
# under real load can be observed first.
# `prime` left this set 2026-11-03 (pool priority system, now in SYSTEM_LLM_ROUTES).
BACKGROUND_LLM_ROUTES: FrozenSet[str] = frozenset({"quick_background", "metacog_background", "commission", "wonder"})

if not BACKGROUND_LLM_ROUTES <= ACCEPTED_LLM_ROUTES:
    raise RuntimeError(
        "BACKGROUND_LLM_ROUTES names routes that are not accepted: "
        f"{sorted(BACKGROUND_LLM_ROUTES - ACCEPTED_LLM_ROUTES)}"
    )


# Routes that must resolve to the SAME deterministic profile/model, even though they are
# distinct route ids (different admission policy) sharing one upstream worker.
# `orion-cortex-exec/app/executor.py` and `orion-llm-gateway/app/llm_backend.py` each pin
# `settings.atlas_metacog_profile_name` when a caller omits an explicit profile, so metacog
# "just works" without every caller naming a model -- review caught live 2026-08-29 that both
# checks were an exact `route == "metacog"` string match, so a caller sent to `metacog_background`
# would silently stop being pinned and fall through to the gateway's generic default profile
# instead of circe-worker-2's real model. Single source here so the two checks can't
# independently drift the way ACCEPTED_LLM_ROUTES's own docstring already describes happening
# to route acceptance. `quick`/`quick_background` have no analogous pin today, so this starts
# metacog-only, not a generic "background implies same profile as its sibling" rule -- a future
# `_background` lane needing the same guarantee should add itself here explicitly.
# `metacog_turn` (2026-10-06) is the same worker at interactive pool priority: it must pin too.
# `metacog_perception` (2026-10-23) is the same worker at perception priority: it must pin too.
# `commission` (2026-12-25) asks the same worker first: it must pin too.
METACOG_LLM_ROUTES: FrozenSet[str] = frozenset(
    {"metacog", "metacog_background", "metacog_turn", "metacog_perception", "commission"}
)

if not METACOG_LLM_ROUTES <= ACCEPTED_LLM_ROUTES:
    raise RuntimeError(
        "METACOG_LLM_ROUTES names routes that are not accepted: "
        f"{sorted(METACOG_LLM_ROUTES - ACCEPTED_LLM_ROUTES)}"
    )


# Routes that exist for an automated/system caller, never for a human's interactive Compute
# picker -- distinct from BACKGROUND_LLM_ROUTES on purpose. `harness` (FCC/Claude Code CLI
# turns) must dispatch immediately, not wait for slot slack the way a background lane does, so
# it cannot carry `priority: "background"` without also picking up that admission-wait
# behaviour in llm_backend.py/openai_passthrough.py (both gate on `== "background"` exactly).
# It still needs to be invisible to a human choosing from Hub's Compute selector, the same way a
# background lane is -- caught live 2026-08-20: an earlier version of this module only left a
# comment claiming `harness` was "not human-interactive" with nothing that actually enforced it,
# so Hub's picker (which filters on `priority`, not on this module) would have offered it as an
# ordinary chooseable lane. `priority: "system"` is the route-table value that signals this; the
# fail-safe/fail-open reasoning for keeping a *definitional* copy here, not just relying on the
# route table, mirrors BACKGROUND_LLM_ROUTES above.
#
# `metacog_turn` (2026-10-06, thermal redesign D4) are system-only for the same reason as
# `harness`: they exist for an AUTOMATED caller that is carrying a live human turn (orion-mind on
# a Hub turn sends `metacog_turn` straight to the gateway on the bus -- no normalize_llm_route on
# that path; the gateway resolves routes from config/gpu_pool.yaml). A human picking one in the
# Compute selector would get the same model as `metacog`/`quick`/`agent` while jumping the pool's
# heat shed, so it is hidden from the picker (route_view reports priority "system") and refused as
# an override by normalize_llm_route (orion-actions, cortex-exec `ctx["llm_route"]`, Hub's
# POST /api/chat body) and so by fcc_model_for_route. A future caller that must reach one through
# those override paths needs an explicit decision here, not a quiet removal from this set.
SYSTEM_LLM_ROUTES: FrozenSet[str] = frozenset(
    # `metacog_perception` (2026-10-23): vision-council's route. Jumps the heat shed like
    # metacog_turn, so the same rule: never a human's Compute choice or override.
    # `quick_turn` (2026-10-23): cortex-exec's pre-turn repair-pressure probe. Same rule.
    # `prime` / `prime_starved` (2026-11-03): Orion Prime's thoughts at pool priority system / starved.
    # orion-mind sends them straight to the gateway; a human picking one would jump Orion's own queue.
    {
        "harness",
        "agent-burst",
        "chat-burst",
        "memory_distill",
        "metacog_turn",
        "quick_turn",
        "quick_embodied",
        "metacog_perception",
        "prime",
        "prime_starved",
        # `prime_consent` (2026-11-13): orion-mind's consent call for a Claude tool. Interactive in the
        # pool; a human picking it would jump every system call on the chat worker.
        "prime_consent",
        # `retro_watch` (2026-11-18): Hub's look at a game screen. A human picking it would jump Orion's queue.
        "retro_watch",
        # `judge` (2026-11-12): harness finalize's 5b judge off a hold. A human picking it would
        # get the agent model at system priority; never a Compute choice.
        "judge",
        # `understanding_judge` (2026-12-23): the check of Orion's standing picture, durable-runs' own loop only.
        "understanding_judge",
    }
)

#: Routes an `agent`-lane caller may name and keep. The gateway's lane routing
#: (services/orion-llm-gateway/app/lane_routes.py) rewrites every agent-lane call without a
#: hold to `agent`; a route here survives that. `judge` (2026-11-12): without this the 5b
#: judge off a gpu2-seat hold was rewritten to `agent`, a class that still lists agent-gpu2.
AGENT_LANE_ROUTES: FrozenSet[str] = frozenset({"agent", "judge", "understanding_judge", "deep.thinker.v1", "wonder", "memory_distill"})

#: System-only routes cortex-exec still accepts as a caller-supplied `ctx["llm_route"]`.
#: This is the explicit decision SYSTEM_LLM_ROUTES asks for: Hub (its picker and its raw
#: POST /api/chat body) and orion-actions keep refusing these, so no human Compute choice
#: reaches them; only a bus caller that names one does. `quick_embodied` (2026-10-23):
#: orion-embodiment's town speech arrives at cortex-exec only as this override. `judge`
#: (2026-11-12): harness finalize's 5b judge reaches cortex-exec only as ctx["llm_route"]
#: (orion/harness/finalize.py build_finalize_reflect_context).
# `metacog_perception` (2026-12-25): vision-council scene interpretation reaches
# cortex-exec as this override. Dropped, the hop would fall through to `quick`.
# `quick_turn` (2026-12-27): the thin turn (orion/hub/thin_turn.py) names it for its stance and its reply. Dropped here,
# that stance would run on `chat`, the slow lane the thin turn exists to leave.
CORTEX_OVERRIDE_SYSTEM_ROUTES: FrozenSet[str] = frozenset(
    {"quick_embodied", "judge", "understanding_judge", "metacog_perception", "quick_turn"}
)

#: A system-only route that cortex-exec accepts from one verb and from no other. `memory_distill` (2026-12-29): the thread keeper
#: names it, because it only ever reaches gpu1, where the model that passed the keeper's trial runs. It asks for that card at system
#: priority, so it is not opened to every caller: durable-runs' living memory names it for memory_use_reading_v1 too, has always been
#: refused here and run on the default route, and moving that work to another model is its own decision.
VERB_OVERRIDE_ROUTES: Mapping[str, FrozenSet[str]] = {"chat_thread_keep": frozenset({"memory_distill"})}


def override_routes_for(verb: object) -> FrozenSet[str]:
    """The system-only routes a caller of this verb may name at cortex-exec."""
    return CORTEX_OVERRIDE_SYSTEM_ROUTES | VERB_OVERRIDE_ROUTES.get(str(verb or ""), frozenset())

if not frozenset().union(*VERB_OVERRIDE_ROUTES.values()) <= SYSTEM_LLM_ROUTES:
    raise RuntimeError("VERB_OVERRIDE_ROUTES must be system-only routes")

if not CORTEX_OVERRIDE_SYSTEM_ROUTES <= SYSTEM_LLM_ROUTES:
    raise RuntimeError(
        "CORTEX_OVERRIDE_SYSTEM_ROUTES must be system-only routes: "
        f"{sorted(CORTEX_OVERRIDE_SYSTEM_ROUTES - SYSTEM_LLM_ROUTES)}"
    )

if not AGENT_LANE_ROUTES <= ACCEPTED_LLM_ROUTES:
    raise RuntimeError(
        "AGENT_LANE_ROUTES names routes that are not accepted: "
        f"{sorted(AGENT_LANE_ROUTES - ACCEPTED_LLM_ROUTES)}"
    )

if not SYSTEM_LLM_ROUTES <= ACCEPTED_LLM_ROUTES:
    raise RuntimeError(
        "SYSTEM_LLM_ROUTES names routes that are not accepted: "
        f"{sorted(SYSTEM_LLM_ROUTES - ACCEPTED_LLM_ROUTES)}"
    )


if SYSTEM_LLM_ROUTES & BACKGROUND_LLM_ROUTES:
    raise RuntimeError(
        "A route cannot be both background (yields for slot slack) and system "
        "(dispatches immediately, just hidden from the human picker): "
        f"{sorted(SYSTEM_LLM_ROUTES & BACKGROUND_LLM_ROUTES)}"
    )


def normalize_llm_route(raw: object, *, allow_system: FrozenSet[str] = frozenset()) -> Optional[str]:
    """Canonical route name for `raw`, or None if it is absent, unrecognised, or system-only.

    None is deliberately the same answer for "nothing was asked for" and "what was asked for is
    not a route": both mean *do not override*. Callers that need to tell those apart -- to log a
    rejected override rather than silently ignoring it -- should compare against
    `ACCEPTED_LLM_ROUTES` themselves, the way `orion-cortex-exec` keeps `attempted` distinct from
    `accepted`.

    A `SYSTEM_LLM_ROUTES` member (`harness`) is also rejected here, not just accepted-and-hidden
    from a UI. Review caught this live 2026-08-20: widening `ACCEPTED_LLM_ROUTES` to include
    `harness` made it a valid override at all three of this function's real call sites --
    `orion-actions` (`ACTIONS_*_LLM_ROUTE=harness`), `orion-cortex-exec`
    (`_resolve_llm_route_override`, any caller-supplied `ctx["llm_route"]`), and Hub's
    `cortex_request_builder.py` (a raw `POST /api/chat` body, not just its own dropdown) -- none
    of which route through Hub's picker, so `SYSTEM_LLM_ROUTES`' UI-side exclusion never reached
    them. `harness` is resolved through a completely separate path in production
    (`anthropic_passthrough.resolve_anthropic_route`, which never calls this function -- it looks
    the route table up directly), so rejecting it here costs that real usage nothing.
    """
    route = str(raw or "").strip().lower()
    if not route:
        return None
    route = LLM_ROUTE_ALIASES.get(route, route)
    if route not in ACCEPTED_LLM_ROUTES or (route in SYSTEM_LLM_ROUTES and route not in allow_system):
        return None
    return route


#: Backend prefix the FCC server (~/.fcc/.env `MODEL*` values) uses to name an
#: orion-llm-gateway route: `MODEL=llamacpp/harness` means "the gateway route
#: called `harness`". `anthropic_passthrough.resolve_anthropic_route` reads the
#: route half straight out of this shape, so it is a real wire format, not a
#: display convention.
FCC_LLAMACPP_MODEL_PREFIX = "llamacpp/"


def fcc_model_for_route(raw: object) -> Optional[str]:
    """The FCC model string that runs a turn on gateway route `raw`, or None.

    WHY THIS IS HERE, AND NOT A DICT IN THE HUB
    -------------------------------------------
    Hub's COMPUTE dropdown and the unified turn were selecting a model on two
    different axes that never met: the dropdown wrote `llm_route` ("agent"),
    while `orion/hub/turn_orchestrator.py` picked its model from
    `fcc_model_label` -- a *key* in `~/.fcc/.env` ("MODEL_SONNET") whose value
    happens to be one of these strings. Nothing translated between them, so
    COMPUTE was inert for every unified turn: confirmed live 2026-09-03,
    132 of 132 harness turns over 7 days served by the `harness` lane's model
    regardless of what the operator had selected.

    This is that translation, and it lives beside `normalize_llm_route` on
    purpose -- the route vocabulary already has exactly one owner, and the
    reason this module exists at all is that a second copy of it drifted.

    Delegating to `normalize_llm_route` also inherits its policy for free
    rather than restating it: aliases resolve, an unknown name is None ("no
    override", never a guess), and a `SYSTEM_LLM_ROUTES` member is refused --
    so `harness`, the lane the FCC default already points at, can never be
    re-selected through this path by a caller-supplied route.
    """
    route = normalize_llm_route(raw)
    if route is None:
        return None
    # `normalize_llm_route` refuses SYSTEM_LLM_ROUTES but deliberately ALLOWS
    # background lanes -- it is also the override path for config-set consumers
    # like `ACTIONS_JOURNAL_LLM_ROUTE=quick_background`, where choosing a
    # yielding lane is the whole point. A live interactive chat turn is the
    # opposite case: this module's own docstring says a human who picks one
    # "buys nothing but latency". Review found `quick_background` reachable here
    # via a raw POST /api/chat body or a stale localStorage entry predating the
    # Hub picker's priority filter, so the refusal belongs at this seam rather
    # than resting on the UI.
    if route in BACKGROUND_LLM_ROUTES:
        return None
    return f"{FCC_LLAMACPP_MODEL_PREFIX}{route}"


#: The literal model label the "agent" route resolves to (e.g. "llamacpp/agent"),
#: computed once here rather than re-derived by each caller -- this module's whole
#: stated purpose is being the single owner of the route vocabulary, so a second
#: independent "is this the agent lane" classifier is exactly the kind of drift
#: its own docstring describes happening three times before. `assert`, not a
#: defensive `if`: "agent" is a real entry in ACCEPTED_LLM_ROUTES and is neither
#: system-only nor background, so this can only ever be None if that invariant is
#: broken -- which should fail loudly at import, the same way LLM_ROUTE_DISPLAY_ORDER's
#: own consistency check above does, not silently make every caller see "not agent".
AGENT_ROUTE_FCC_MODEL_LABEL = fcc_model_for_route("agent")
assert AGENT_ROUTE_FCC_MODEL_LABEL, "'agent' must resolve to a real FCC model label"


WONDER_ROUTE = "wonder"
WONDER_ROUTE_FCC_MODEL_LABEL = f"{FCC_LLAMACPP_MODEL_PREFIX}{WONDER_ROUTE}"


def is_agent_route_model_label(resolved_fcc_model_label: object) -> bool:
    """Is `resolved_fcc_model_label` the agent compute lane's model?

    Callers pass the FULLY RESOLVED label (e.g. `HarnessRunRequestV1.fcc_model_label`
    after `orion.hub.turn_orchestrator._resolve_fcc_model_label`'s precedence chain
    has already run) -- never `mode_tag` or a raw `llm_route`. Those disagree about
    curiosity's own turns: curiosity sends this exact resolved label as an EXPLICIT
    `fcc_model_label` (so it steers the model without touching `mode`), while a
    human's Mode=Agent+Compute=Agent chat turn reaches the identical label by
    deriving it from `llm_route` instead. This is the one thing both paths agree
    on, which is what lets `HarnessGovernorClient.run()` route both of them to the
    SAME governor dispatch queue -- correct, since they already share one physical
    GPU -- while ordinary chat (whose resolved label is `MODEL_SONNET`/`MODEL_OPUS`,
    never this literal) keeps its own queue, untouched by either. Confirmed live
    2026-09-07: a single shared dispatch queue let one long agent-lane run block a
    real chat turn for its whole duration.
    """
    return resolved_fcc_model_label in (AGENT_ROUTE_FCC_MODEL_LABEL, WONDER_ROUTE_FCC_MODEL_LABEL)


DEEP_THINKER_ROUTE = "deep.thinker.v1"
DEEP_THINKER_FCC_MODEL_LABEL = fcc_model_for_route(DEEP_THINKER_ROUTE)
assert DEEP_THINKER_FCC_MODEL_LABEL, "the deep thinker route must resolve to a real FCC model label"


def turn_route_for_model_label(resolved_fcc_model_label: object) -> Optional[str]:
    """The gateway route for a turn's own model steps (stance, the final check, the repair), or
    None for the Hub chat default (`chat`).

    They run where the turn's motor runs. Without this a deep thinker turn, whose motor is on
    hecate, waited for the one slot on circe's chat card before and after its work (issue #5154,
    live 2026-12-15: deferred after 271 s and 254 s, hecate idle). Takes the fully resolved label,
    like `is_agent_route_model_label`.
    """
    if resolved_fcc_model_label == WONDER_ROUTE_FCC_MODEL_LABEL:
        return WONDER_ROUTE
    if is_agent_route_model_label(resolved_fcc_model_label):
        return "agent"
    if resolved_fcc_model_label == DEEP_THINKER_FCC_MODEL_LABEL:
        return DEEP_THINKER_ROUTE
    return None


# The thin turn (orion/hub/thin_turn.py) names this route for its stance and its reply. It is no setting: by this name
# orion-thought and orion-cortex-exec know such a request, skip the slow context, and keep back what they would store as
# Orion's until Hub has answered with it (orion/cognition/thin_turn_hold.py).
THIN_STANCE_ROUTE = "quick_turn"


def is_thin_turn_route(route: object) -> bool:
    """The caller asked for the thin turn's route: a stance with a few seconds to answer in."""
    return isinstance(route, str) and route.strip().lower() == THIN_STANCE_ROUTE
