"""The one stance line about what Orion set for their own runs (issue #3291, part C). Ships off. Made-up words only."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from jinja2 import Environment

import app.shown_choice_cue as cue
from app.bus_listener import build_stance_react_context
from app.settings import settings
from orion.schemas.thought import HubAssociationBundleV1, StanceReactRequestV1

REPO = Path(__file__).resolve().parents[3]
STANCE = (REPO / "orion/cognition/prompts/stance_react.j2").read_text(encoding="utf-8")
JUNIPER = {"user_message": "hi", "utterance_origin": "juniper"}
ROW = {"choice_id": "act:1", "setting": "feed", "level": "off", "why": "made-up reason", "set_at": datetime(2026, 12, 30, 12, tzinfo=timezone.utc)}
OPEN, CLOSE = "{% if shown_choice is defined and shown_choice %}", "{% endif %}"


REQUEST = StanceReactRequestV1(
    correlation_id="c", session_id="s", user_message="hi", repair_bundle=None, stance_inputs=JUNIPER,
    association=HubAssociationBundleV1(correlation_id="c", broadcast=None, broadcast_stale=True, read_source="hub_sql_fallback"))


def _render(template: str, **extra) -> str:
    return Environment().from_string(template).render(
        **{"association": {}, "coalition_projection": None, **build_stance_react_context(REQUEST, **extra)})


def _template_before() -> str:
    """The template with this one block taken out: what it was before the line existed."""
    assert STANCE.count(OPEN) == 1
    start = STANCE.index(OPEN)
    return STANCE[:start] + STANCE[STANCE.index(CLOSE, start) + len(CLOSE):]


def test_ships_off():
    assert settings.shown_choice_cue_enabled is False
    assert "SHOWN_CHOICE_CUE_ENABLED=false" in (REPO / "services/orion-thought/.env_example").read_text()


@pytest.mark.asyncio
async def test_off_the_prompt_is_the_old_one_byte_for_byte(monkeypatch):
    monkeypatch.setattr(cue, "_rows", lambda: pytest.fail("read while off"))
    line = await cue.build_shown_choice_cue("c", JUNIPER)
    assert line == ""
    assert build_stance_react_context(REQUEST, shown_choice=line or None) == build_stance_react_context(REQUEST)
    for extra in ({}, {"personality_cue": "made-up cue"}):
        assert _render(STANCE, shown_choice=line or None, **extra) == _render(_template_before(), **extra)


@pytest.mark.asyncio
async def test_on_with_a_change_it_is_one_record_that_asks_for_nothing(monkeypatch):
    monkeypatch.setattr(cue, "_rows", lambda: [ROW])
    line = await cue.build_shown_choice_cue("c", JUNIPER, enabled=True)
    assert "off since 2026-12-30" in line and "made-up reason" in line and "\n" not in line
    before, after = _render(_template_before()), _render(STANCE, shown_choice=line)
    added = [t for t in after.splitlines() if t not in before.splitlines()]
    assert len(added) == 2 and line in added[1]
    for word in ("mention", "bring", "tell juniper", "trial", "experiment", "hidden"):
        assert word not in " ".join(added).lower(), word


@pytest.mark.asyncio
async def test_nothing_changed_not_her_turn_or_unread_says_nothing(monkeypatch):
    ended = {**ROW, "set_at": datetime(2026, 11, 1, tzinfo=timezone.utc), "until_at": datetime(2026, 12, 1, tzinfo=timezone.utc)}
    for rows in ([], [ended], [{**ROW, "level": "normal"}], [ROW, {**ROW, "choice_id": "act:2", "level": "normal", "set_at": datetime(2026, 12, 31, tzinfo=timezone.utc)}]):
        monkeypatch.setattr(cue, "_rows", lambda rows=rows: rows)
        assert await cue.build_shown_choice_cue("c", JUNIPER, enabled=True) == ""
    monkeypatch.setattr(cue, "_rows", lambda: [ROW])
    assert await cue.build_shown_choice_cue("c", {"user_message": "x", "utterance_origin": "orion"}, enabled=True) == ""

    def boom():
        raise RuntimeError("permission denied")

    monkeypatch.setattr(cue, "_rows", boom)
    assert await cue.build_shown_choice_cue("c", JUNIPER, enabled=True) == ""


def test_the_image_has_the_settings_file():
    assert "config/curiosity/shown_settings.yaml" in (REPO / "services/orion-thought/Dockerfile").read_text()
