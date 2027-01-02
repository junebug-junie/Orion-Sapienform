"""Gate: NPC LLM calls carry the open town session's id as X-Orion-Correlation-Id (2026-10-30).

orion-embodiment's session controller sets the Convex env var ORION_TOWN_CORRELATION_ID when a
session opens and removes it when the session ends (services/orion-embodiment/app/town_sessions.py
CORRELATION_ENV). The patched llm.ts sends it on every gateway call, so llm_call_usage rows of AI
Town dialogue carry the session id instead of no correlation at all (~1,100 unattributed calls/day
before this).
"""

from __future__ import annotations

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
# physiology_report.py and family_c.py already read `http:openai/ai-town`, so naming the town at
# the door needs no report change.

_CALLER = "ai-town"


def test_town_names_itself_on_every_llm_ts_call():
    patch = _PATCH.read_text(encoding="utf-8")
    # The name is inside AuthHeaders(), so it rides on chat, streaming chat, embeddings and
    # moderation -- the same three call sites that carry the correlation id.
    assert f"+  'X-Orion-Caller': '{_CALLER}'," in patch
    assert '+const AuthHeaders = (): Record<string, string> => ({' in patch


def test_the_name_is_one_the_gateway_wills_a_caller_to_take():
    """The gateway refuses any spelling of a real service's name (issue #4641). `ai-town` IS such a
    name, so the town only gets to take it through the DOOR_CALLERS exception, in exactly that
    spelling: `orion-ai-town`, `AI-Town` and `ai_town` are refused with HTTP 400. Drop the exception
    and every town call fails at the door, which is worse than the gap this closes."""
    caller_names = (_REPO / "services/orion-llm-gateway/app/caller_names.py").read_text(encoding="utf-8")
    allowed = caller_names.split("DOOR_CALLERS = frozenset({", 1)[1].split("})", 1)[0]
    assert f'"{_CALLER}"' in allowed
    stems = caller_names.split("SERVICE_STEMS = frozenset({", 1)[1].split("})", 1)[0]
    # The exception is load-bearing, not decoration: the name is refused without it.
    assert f'"{_CALLER}",' in stems


def test_the_scene_writer_overlay_names_itself_too():
    """overlay/convex/sim/scenes.ts calls the OpenAI door with its own headers, so it would stay
    unnamed by the llm.ts patch alone."""
    overlay = (_SERVICE / "overlay/convex/sim/scenes.ts").read_text(encoding="utf-8")
    assert f"'X-Orion-Caller': '{_CALLER}'," in overlay

