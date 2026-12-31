"""POST /api/chat for somebody who is not Juniper: the fenced turn or a refusal, never the older way (orion/common_ground)."""
from __future__ import annotations

import asyncio

import pytest

ROOM = {"external_room": {"platform": "discord", "room_id": "r"}}
SOCIAL = {**ROOM, "chat_profile": "social_room"}


@pytest.fixture
def post(monkeypatch):
    import scripts.api_routes as api_routes
    import scripts.main as hub_main
    import scripts.pr_review_claim_chat as claims
    from orion.hub import turn_orchestrator
    from test_handle_chat_request_http_fallback_tts import _wire_common

    _wire_common(monkeypatch, api_routes, hub_main, tts_client=None)
    seen = {"turns": [], "claims": [], "older": [], "restored": []}

    async def turn(**kw):
        seen["turns"].append(kw)
        return [{"type": "final", "correlation_id": kw["correlation_id"], "llm_response": "hello"}]

    async def claim(text, **_kw):
        seen["claims"].append(text)

    async def restored(*, user_messages, **_kw):
        seen["restored"].append(user_messages)
        return [{"role": "user", "content": "said by Juniper"}, *user_messages]

    class Cortex:
        async def chat(self, *a, **kw):
            seen["older"].append(a)
            raise RuntimeError("the older way")

    monkeypatch.setattr(turn_orchestrator, "execute_unified_turn", turn)
    monkeypatch.setattr(claims, "handle_pr_review_claim_chat", claim)
    monkeypatch.setattr(api_routes, "_augment_thin_history_from_persisted", restored)

    def send(fence_on=True, unified=True, **payload):
        monkeypatch.setattr(api_routes.settings, "HUB_LISTENER_FENCE_ENABLED", fence_on, raising=False)
        monkeypatch.setattr(api_routes.settings, "ORION_UNIFIED_TURN_ENABLED", unified, raising=False)
        for v in seen.values():
            v.clear()
        try:
            seen["out"] = asyncio.run(api_routes.handle_chat_request(
                Cortex(), {"messages": [{"role": "user", "content": "review PR 12"}], **payload}, "sid", no_write=True))
        except (RuntimeError, AttributeError) as exc:    # the older way, on a bus that is not there
            seen["out"] = {"raised": str(exc)}
        return dict(seen, **{k: list(v) for k, v in seen.items() if isinstance(v, list)}, out=seen.pop("out"))
    return send


@pytest.mark.parametrize("room", [ROOM, SOCIAL], ids=["platform_only", "whole"])
@pytest.mark.parametrize("mode", ["brain", "agent", "orion", None])
def test_a_relayed_room_gets_the_fenced_turn_and_nothing_of_hers(post, room, mode):
    got = post(mode=mode, **room)
    (turn,) = got["turns"]
    assert turn["utterance_origin"] is None and turn["payload"]["mode"] in ("orion", "agent") and got["older"] == []
    assert got["restored"] == [] and "said by Juniper" not in str(turn["continuity_messages"])
    assert got["claims"] == [], "only Juniper starts a review"


def test_without_the_full_turn_it_is_refused(post):
    got = post(unified=False, mode="brain", **ROOM)
    assert got["out"]["error"] == "listener_fence_needs_the_unified_turn" and got["older"] == got["turns"] == []


def test_a_guest_claims_nothing_with_the_switch_off_either(post):
    got = post(fence_on=False, mode="orion", **ROOM)
    assert got["claims"] == [] and len(got["turns"]) == 1 and got["turns"][0]["utterance_origin"] is None


def test_her_own_message_is_as_it_was(post):
    got = post(mode="orion")
    (turn,) = got["turns"]
    assert turn["utterance_origin"] == "juniper" and got["claims"] == ["review PR 12"] and "said by Juniper" in str(turn["continuity_messages"])
    assert post(mode="brain")["turns"] == [], "her older modes still take the older way"
