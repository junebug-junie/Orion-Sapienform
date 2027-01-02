"""Gate: NPC LLM calls carry the open town session's id as X-Orion-Correlation-Id (2026-10-30).

orion-embodiment's session controller sets the Convex env var ORION_TOWN_CORRELATION_ID when a
session opens and removes it when the session ends (services/orion-embodiment/app/town_sessions.py
CORRELATION_ENV). The patched llm.ts sends it on every gateway call, so llm_call_usage rows of AI
Town dialogue carry the session id instead of no correlation at all (~1,100 unattributed calls/day
before this).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SERVICE = Path(__file__).resolve().parents[1]
_REPO = _SERVICE.parents[1]
_PATCH = _SERVICE / "patches" / "orion-town-correlation-id.patch"
_APPLY = _SERVICE / "scripts" / "apply_upstream_patches.sh"


def _apply_order() -> list[str]:
    return [line.strip().strip('",') for line in _APPLY.read_text(encoding="utf-8").splitlines()
            if line.strip().startswith('"orion-')]


def test_patch_is_registered_after_the_hub_embed_patch_that_also_touches_llm_ts():
    order = _apply_order()
    assert "orion-town-correlation-id.patch" in order
    assert order.index("orion-hub-embed.patch") < order.index("orion-town-correlation-id.patch")


def test_patch_reads_the_same_env_var_the_controller_writes():
    patch = _PATCH.read_text(encoding="utf-8")
    controller = (_REPO / "services/orion-embodiment/app/town_sessions.py").read_text(encoding="utf-8")
    assert 'CORRELATION_ENV = "ORION_TOWN_CORRELATION_ID"' in controller
    assert "+  const id = (process.env.ORION_TOWN_CORRELATION_ID ?? '').trim();" in patch
    assert "'X-Orion-Correlation-Id': id" in patch
    # Every gateway call builds its headers from AuthHeaders(): the header rides on all of them.
    assert "+  ...OrionCorrelationHeaders()," in patch


# --- which program sent the call (issue #4260) -------------------------------------------
# Before this, every town call landed on the bare door label: the live ledger held 1,779
# `http:openai` rows on 2026-12-27 and 1,272 on 12-29, none of them identifiable as the town.
# Measured 2027-01-02 over 7 d of gpu_pool_leases, that bare label carries ~2,972 town dialogue
# leases (fast/background, ~425/day) AND ~1,729 operator/agent leases -- naming the town is what
# lets a reader tell them apart. physiology_report.py and family_c.py read `http:openai/ai-town`,
# so the report change rides in this same PR (#6147).

_CALLER = "ai-town"


def test_town_names_itself_where_the_headers_are_built():
    patch = _PATCH.read_text(encoding="utf-8")
    # The name sits in AuthHeaders(), the builder the llm.ts call sites use (chat, streaming chat,
    # embeddings, moderation). Which upstream calls route through it is upstream's shape: the CI
    # patch-chain job applies this whole chain to the pinned upstream ref and fails when a patch no
    # longer fits, so what these asserts pin is the builder and the header line, not upstream's set
    # of call sites.
    assert f"+  'X-Orion-Caller': '{_CALLER}'," in patch
    assert '+const AuthHeaders = (): Record<string, string> => ({' in patch
    # One OpenAI-style base URL today (wire_llm_gateway.sh sets a single LLM_API_URL), so the
    # patch's own comment must not promise a holder spelling the town cannot produce.
    assert 'so llm_call_usage.holder becomes\n+// "http:openai/ai-town" for these calls' in patch


def _caller_names():
    """The gateway's real door guard, loaded from its file: the town may only take a name the door
    itself will will."""
    path = _REPO / "services/orion-llm-gateway/app/caller_names.py"
    spec = importlib.util.spec_from_file_location("town_gate_caller_names", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_name_is_one_the_gateway_wills_a_caller_to_take():
    """Runs the guard instead of reading its text (issue #4641). `ai-town` IS a real service's name,
    so the town only takes it through the DOOR_CALLERS exception, in exactly that spelling: every
    other spelling is refused with HTTP 400. Drop the exception and every town call fails at the
    door, which is worse than the gap this closes. The 400 end to end is pinned by
    services/orion-llm-gateway/tests/test_openai_passthrough.py."""
    cn = _caller_names()
    assert not cn.caller_name_collides(_CALLER)
    for refused in ("AI-Town", "ai_town", "orion-ai-town", "ai-town.extra"):
        assert cn.caller_name_collides(refused), refused


def test_the_prediction_reader_knows_both_spellings_before_the_town_speaks():
    """Deploy order (issue #4616): the widened `TOWN_NPC_LEASE` match has to be deployed BEFORE the
    town sends the header, or town leases stop matching it and join the non-town grant-wait baseline
    with no error. No test can see which container is live; this one refuses the repo pairing where
    the client names itself next to a reader that dropped the named spelling. The inverted-deploy
    tell in the data: npc_leases drops toward 0 while bare background calls persist and
    lane.fast.grant_wait_s jumps."""
    family_c = (_REPO / "services/orion-prediction/app/family_c.py").read_text(encoding="utf-8")
    line = next((l for l in family_c.splitlines() if l.startswith("TOWN_NPC_LEASE")), "")
    assert '"http:openai"' in line and '"http:openai/ai-town"' in line


def test_the_scene_writer_overlay_names_itself_too():
    """overlay/convex/sim/scenes.ts calls the OpenAI door with its own headers, so it would stay
    unnamed by the llm.ts patch alone."""
    overlay = (_SERVICE / "overlay/convex/sim/scenes.ts").read_text(encoding="utf-8")
    assert f"'X-Orion-Caller': '{_CALLER}'," in overlay

