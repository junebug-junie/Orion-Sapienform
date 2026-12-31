"""Unit tests for `python -P -m orion.dig emergence` (orion/dig/emergence.py)."""
from __future__ import annotations

from typing import Any, Optional

import pytest

from orion.dig import emergence


def test_emergence_help_requires_no_turn_or_network() -> None:
    slug, lines, _ = emergence.run(["help"])
    assert slug == "emergence-help"
    assert any("emergence ask --seed" in ln for ln in lines)


def test_emergence_ask_sends_payload_and_prints_pursuit_hints() -> None:
    seen: list[tuple[str, str, Optional[dict[str, Any]]]] = []

    def _call(method: str, url: str, body: Optional[dict[str, Any]], timeout: float) -> Any:
        seen.append((method, url, body))
        return {
            "ok": True,
            "status": "asked",
            "ask_id": "emgask_1234567890ab",
            "unlock_id": "eun_abcdef123456",
            "seed_ref": "turn:77b632d8",
            "max_hops": 2,
            "pursuit_hint": "python -P -m orion.dig pursue ...",
            "wait_hint": "python -P -m orion.dig pursue next --wait record:emergence_unlock:eun_abcdef123456 ...",
        }

    slug, lines, _ = emergence.run(
        ["ask", "--seed", "turn:77b632d8", "--because", "check whether my roam drilldown recurred", "--hops", "2"],
        call=_call,
        environ={"ORION_TURN_CORRELATION_ID": "corr-live-1", "ORION_DIG_HUB_URL": "http://hub.local:8080"},
    )
    assert slug == "emergence-ask-eun_abcdef123456"
    assert seen[0][0] == "POST"
    assert seen[0][1] == "http://hub.local:8080/api/orion/emergence/ask"
    assert seen[0][2]["turn_id"] == "corr-live-1"
    assert seen[0][2]["seed_ref"] == "turn:77b632d8"
    assert any("record:emergence_unlock:eun_abcdef123456" in ln for ln in lines)


def test_emergence_list_and_read_and_decline() -> None:
    def _call(method: str, url: str, body: Optional[dict[str, Any]], timeout: float) -> Any:
        if method == "GET" and "/unlocks?" in url:
            return {
                "ok": True,
                "unlocks": [
                    {"unlock_id": "eun_abcdef123456", "seed_ref": "turn:77b632d8", "sighting_count": 1, "expires_at": "2026-12-31T00:00:00Z"},
                ],
                "pending_knocks": [],
                "invitations": [
                    {"invitation_id": "eiv_112233445566", "seed_ref": "pursuit:pursuit_f0a507017aa1", "note": "worth a look if you want"},
                ],
            }
        if method == "GET" and "/unlocks/eun_abcdef123456" in url:
            return {
                "ok": True,
                "unlock": {
                    "unlock_id": "eun_abcdef123456",
                    "seed_ref": "turn:77b632d8",
                    "max_hops": 2,
                    "expires_at": "2026-12-31T00:00:00Z",
                    "sanitized_snapshot": {
                        "note": "Scoped unlock",
                        "matched_sightings": [
                            {
                                "invariant": "unprompted_drilldown",
                                "hop": 2,
                                "domain_kind": "cognitive",
                                "epistemic_verified": False,
                                "seed_ref": "turn:77b632d8",
                                "scaffolding_account": "designed envelope: TRIGGERED_BY(trigger:chat:77b6)",
                                "surplus_summary": "unprompted primary-source inspection",
                            }
                        ],
                    },
                },
            }
        if method == "POST" and "/invitations/eiv_112233445566/decline" in url:
            return {"ok": True, "invitation_id": "eiv_112233445566", "seed_ref": "pursuit:pursuit_f0a507017aa1", "status": "declined"}
        raise AssertionError(f"unexpected call {method} {url}")

    env = {"ORION_TURN_CORRELATION_ID": "corr-live-1", "ORION_DIG_HUB_URL": "http://hub.local:8080"}
    _, list_lines, _ = emergence.run([], call=_call, environ=env)
    assert any("eun_abcdef123456" in ln for ln in list_lines)
    assert any("eiv_112233445566" in ln for ln in list_lines)

    _, read_lines, _ = emergence.run(["read", "eun_abcdef123456"], call=_call, environ=env)
    assert any("unverified" in ln and "unprompted_drilldown" in ln for ln in read_lines)
    assert any("hop 2, maybe another episode" in ln for ln in read_lines)
    assert any("scaffolding:" in ln for ln in read_lines)

    _, dec_lines, _ = emergence.run(["decline", "eiv_112233445566"], call=_call, environ=env)
    assert any("Declined invitation eiv_112233445566" in ln for ln in dec_lines)


def test_emergence_requires_live_turn_and_valid_ids() -> None:
    with pytest.raises(emergence.EmergenceDoorError, match="no live turn id"):
        emergence.run([], environ={})
    with pytest.raises(emergence.EmergenceDoorError, match="usage: emergence read"):
        emergence.run(["read", "not-an-id"], environ={"ORION_TURN_CORRELATION_ID": "c1"})
    with pytest.raises(emergence.EmergenceDoorError, match="usage: emergence decline"):
        emergence.run(["decline", "not-an-id"], environ={"ORION_TURN_CORRELATION_ID": "c1"})
