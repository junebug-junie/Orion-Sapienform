"""Which saved turns count as missed memory turns (issue #5194). No database needed."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]


def _load(rel_path: str, name: str):
    for key in list(sys.modules):
        if key == "app" or key.startswith("app."):
            del sys.modules[key]
    sys.path.insert(0, str(SERVICE_ROOT))
    spec = importlib.util.spec_from_file_location(name, SERVICE_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


missed = _load("app/missed_turns.py", "mc_missed_turns")


def _sql_writer_initiator():
    src = (REPO_ROOT / "services/orion-sql-writer/app/worker.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(src).body
              if isinstance(n, ast.FunctionDef) and n.name == "_memory_turn_initiator")
    ns: dict = {"json": json, "Any": object}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "worker.py", "exec"), ns)  # noqa: S102
    return ns["_memory_turn_initiator"]


@pytest.mark.parametrize("prompt", ["", "hi"])
@pytest.mark.parametrize("meta", [None, {}, {"unsolicited": True}, {"unsolicited": "yes"}, {"room_claude": True},
                                  {"room_claude": True, "unsolicited": True}, '{"room_claude": true}',
                                  '{"unsolicited": true}', "not json",
                                  {"turn_depth": "thin_then_deep", "parent_correlation_id": "p"},
                                  '{"turn_depth": "thin_then_deep", "parent_correlation_id": "p"}',
                                  {"turn_depth": "thin_then_deep"}, {"turn_depth": "thin_reply"}])
@pytest.mark.parametrize("origin", [None, "", "car_clock", "hub"])
def test_rule_matches_the_live_publisher(prompt, meta, origin):
    """sql-writer decides which turns are sent; looking for any other set would invent memories."""
    assert missed.memory_turn_initiator(prompt, meta, origin) == _sql_writer_initiator()(prompt, meta, origin)


def _row(**over):
    return {"correlation_id": "c1", "prompt": "hi", "response": "hey", "spark_meta": "{}", "client_meta": None,
            "turn_origin": None, "session_id": "s", "created_at": datetime(2026, 12, 14, 3, 57), "prior_prompt_at": None, **over}


def test_orions_own_message_is_a_turn_and_a_claude_room_row_is_not():
    turn, _ = missed.turn_from_row(_row(prompt=None, client_meta='{"unsolicited": true}'))
    assert (turn.initiated_by, turn.prompt) == ("orion", "")
    assert missed.turn_from_row(_row(client_meta='{"room_claude": {"prompt": "x"}}')) is None


@pytest.mark.parametrize("as_text", [False, True])
def test_a_deeper_reply_is_orions_turn_and_names_the_first_one(as_text):
    meta = {"turn_depth": "thin_then_deep", "parent_correlation_id": "p"}
    turn, _ = missed.turn_from_row(_row(prompt="", client_meta=json.dumps(meta) if as_text else meta))
    assert (turn.initiated_by, turn.prompt, turn.parent_correlation_id) == ("orion", "", "p")
    first, _ = missed.turn_from_row(_row(client_meta={"turn_depth": "thin_then_deep"}))
    assert (first.initiated_by, first.parent_correlation_id) == ("juniper", None)


def test_phase_is_recomputed_from_junipers_previous_message_unless_it_was_saved():
    turn, _ = missed.turn_from_row(_row(prior_prompt_at=datetime(2026, 12, 13, 20, 0)))
    assert turn.spark_meta["conversation_phase"]["phase_change"] == "long_gap"
    stamped = json.dumps({"conversation_phase": {"phase_change": "same_breath"}})
    turn, _ = missed.turn_from_row(_row(spark_meta=stamped, prior_prompt_at=datetime(2026, 12, 13, 20, 0)))
    assert turn.spark_meta["conversation_phase"]["phase_change"] == "same_breath"


def test_a_blank_reply_is_not_a_turn():
    assert missed.turn_from_row(_row(response="\n")) is None


def test_discarded_platforms_stay_out():
    assert missed.settings.discard_platforms
    platform = sorted(missed.settings.discard_platforms)[0]
    meta = json.dumps({"external_room": {"platform": platform}})
    assert missed.turn_from_row(_row(client_meta=meta)) is None


@pytest.mark.asyncio
async def test_switched_off_tracker_looks_for_nothing(monkeypatch):
    monkeypatch.setattr(missed.settings, "MEMORY_EPISODE_SHADOW_ENABLED", False)
    pool = AsyncMock()
    assert await missed.place_missed_turns(pool=pool, bus=AsyncMock(), episode_store=AsyncMock()) == 0
    pool.fetch.assert_not_awaited()
