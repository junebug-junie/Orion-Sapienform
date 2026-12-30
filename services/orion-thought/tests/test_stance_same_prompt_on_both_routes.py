"""The route by itself changes nothing in what orion-thought asks for a stance.

These tests hand both routes the same inputs. So they prove that naming the fast route takes nothing out of the request and
adds nothing to it. They do NOT prove that a live thin turn has the inputs of a full turn, and it has not: run_stance_react
gives it no Mind colouring and no intent head start (app/bus_listener.py), and cortex-exec recalls for it without lived memory
(services/orion-cortex-exec/app/pcr_chat_memory.py). So a no on the fast lane can come from a thinner question.

Check 0c of docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md. The other half, cortex-exec, is
services/orion-cortex-exec/tests/test_stance_same_prompt_on_both_routes.py.
"""
from __future__ import annotations

from app.bus_listener import build_stance_react_plan_request
from orion.schemas.thought import HubAssociationBundleV1, StanceReactRequestV1


def _context(route: str | None) -> dict:
    request = StanceReactRequestV1(
        correlation_id="c-1", session_id="s-1", user_message="I will send the photo in a minute.",
        association=HubAssociationBundleV1(
            correlation_id="c-1", broadcast=None, broadcast_stale=True, read_source="felt_state_reader"),
        repair_bundle=None, stance_inputs={"user_message": "I will send the photo in a minute.", "surface_context": {"surface": "desk"}},
        llm_route=route,
    )
    return build_stance_react_plan_request(
        request, mind_coloring={"attention_frontier": ["x"]}, temporal_self_cue="read three pages [arc:a1]",
        self_readings="- fan 6.1", personality_cue="- light", self_track_record="- off by half", open_promises="OPEN PROMISES",
    ).context


def test_only_the_route_differs_between_the_lanes():
    normal, fast = _context(None), _context("thin_turn")
    assert fast.pop("llm_route") == "thin_turn"
    assert fast.pop("gateway_read_timeout_sec") == 60.0    # how long, not what: no longer than Hub waits
    assert "llm_route" not in normal and "gateway_read_timeout_sec" not in normal
    assert fast == normal
