"""Live beliefs and wants in a reading, and the wants tied to one chat session (The way round, 6b). Made-up examples only."""
from __future__ import annotations

import asyncio
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from orion.schemas.world_pulse_read import WorldPulseReadSeedV1

HUB = Path(__file__).resolve().parents[1]
PAGE = {"surface_context": {"surface": "hub_desktop"}}
BLOCK = "Wants you hold that came up in this conversation (context: x):\n- [want:want_aaaaaaaaaaaa] to hear rain"


def test_the_switch_ships_off():
    from app.settings import Settings

    assert Settings.model_fields["WAY_ROUND_SEATS_ENABLED"].default is False
    assert "\nWAY_ROUND_SEATS_ENABLED=false\n" in (HUB / ".env_example").read_text()
    assert "- WAY_ROUND_SEATS_ENABLED=${WAY_ROUND_SEATS_ENABLED:-false}" in (HUB / "docker-compose.yml").read_text()


@pytest.mark.parametrize("on,origin,payload,gets", [
    (True, "juniper", PAGE, True), (False, "juniper", PAGE, False), (True, "orion", PAGE, False),
    (True, "juniper", {}, False),                                                      # the car's microphone, or a coding session
    (True, "juniper", {**PAGE, "chat_history_source": "retro_guest"}, False)])         # a guest on the game page
def test_only_a_message_of_junipers_from_a_page_gets_the_wants(monkeypatch, on, origin, payload, gets):
    from orion.hub import turn_orchestrator as orch
    from scripts import way_round_lists

    asked = []

    async def block(session_id, **_):
        asked.append(session_id)
        return BLOCK

    monkeypatch.setattr(way_round_lists, "chat_wants_block", block)
    got = asyncio.run(orch._situation_with_wants("Situation: midday.", "s1", settings=SimpleNamespace(WAY_ROUND_SEATS_ENABLED=on), payload=payload, utterance_origin=origin))
    assert got == (f"Situation: midday.\n{BLOCK}" if gets else "Situation: midday.") and asked == (["s1"] if gets else [])


def test_no_want_or_a_failed_read_leaves_the_prompt_alone(monkeypatch):
    from orion.hub import turn_orchestrator as orch
    from scripts import way_round_lists

    on = SimpleNamespace(WAY_ROUND_SEATS_ENABLED=True)
    for fetch in (lambda _sid: "", lambda _sid: 1 / 0):
        monkeypatch.setattr(way_round_lists, "fetch_chat_block", fetch)
        assert asyncio.run(orch._situation_with_wants("S", "s1", settings=on, payload=PAGE, utterance_origin="juniper")) == "S"


SEED = WorldPulseReadSeedV1(seed_id="reading:1", kind="digest_item", run_id="r", url="https://example.org/a", title="t", section="s")


def clockless(prompt):
    """The prompt names the moment it was made."""
    return re.sub(r"T\d\d:\d\d:\d\d\.\d+Z", "T", prompt)


def stage1_prompt(monkeypatch, mind_list):
    from scripts import world_pulse_read_pipeline as wp

    pipe, sent = object.__new__(wp.WorldPulseReadPipeline), []
    if mind_list is not None:
        pipe._mind_list = mind_list

    async def snapshot(_seed):
        return None

    async def generate(prompt, trace_id, **_):
        sent.append(prompt)
        return wp.GenerateOutcome("", "stop_here")

    pipe._document_snapshot, pipe._generate = snapshot, generate
    monkeypatch.setattr(wp, "uuid4", lambda: "trace")
    with pytest.raises(ValueError, match="stop_here"):
        asyncio.run(pipe._stage1_read(SEED))
    return clockless(sent[0])


def test_a_reading_gets_the_list_at_its_end_and_without_one_the_old_prompt(monkeypatch):
    from scripts.way_round_lists import reading_list
    from scripts.world_pulse_read_pipeline import _build_stage1_prompt

    old = stage1_prompt(monkeypatch, None)
    assert old == clockless(_build_stage1_prompt(SEED, "trace"))
    empty = reading_list(lambda: None, lambda: None)
    assert stage1_prompt(monkeypatch, empty) == old, "nothing held: no block"

    class Reader:
        def query(self, cypher):
            assert "Prior" in cypher
            return [{"prior_id": "self:a:b", "claim": "Rain helps.", "confidence": 0.5, "times_tested": 1}]

    new = stage1_prompt(monkeypatch, reading_list(lambda: None, lambda: Reader()))
    assert new.startswith(old) and "[prior:self:a:b] a belief you hold, tested 1 time: Rain helps." in new[len(old):]

    class Broken:
        def query(self, _):
            raise RuntimeError("away")
    assert stage1_prompt(monkeypatch, reading_list(lambda: None, lambda: Broken())) == old


def test_both_stages_and_the_boot_are_wired():
    main = (HUB / "scripts/main.py").read_text()
    assert main.count("mind_list=mind_list,") == 2 and "if settings.WAY_ROUND_SEATS_ENABLED:" in main
    assert "await mind_list()" in (HUB / "scripts/world_pulse_read_stage2.py").read_text()
