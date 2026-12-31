"""scripts/check_lived_name_check.py: the floor and the queries pass the read-only door (PR #4671)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import check_lived_name_check as c  # noqa: E402
import orion_sql_read  # noqa: E402


def test_every_query_passes_the_read_only_door():
    for name, query in c.queries(7).items():
        assert orion_sql_read.check(query), name


def test_floor_fails_an_idle_guard_and_passes_a_live_one():
    assert c.floor(0, 4, []) == ["4 rename-pass rows exist but the pairs query finds none: the guard is idle"]
    assert c.floor(4, 4, [{"status": "empty", "turns": 2}])
    assert c.floor(4, 4, [{"status": "unavailable", "turns": 3}, {"status": "ran", "turns": 1}])
    assert c.floor(4, 4, [{"status": "ran", "turns": 9}, {"status": "unavailable", "turns": 1}]) == []
    # One in ten is the most; more fails (Orion r3 q3).
    assert c.floor(4, 4, [{"status": "ran", "turns": 8}, {"status": "unavailable", "turns": 2}])
    # The newest turn alone going dark fails, even when the share is small.
    assert c.floor(4, 4, [{"status": "ran", "turns": 99}, {"status": "unavailable", "turns": 1}],
                   latest="unavailable") == ["the newest traced turn could not read the pairs"]
    assert c.floor(0, 0, []) == []           # nothing renamed: nothing to guard
    assert c.floor(4, 4, []) == []           # not deployed yet


def test_a_typed_prompt_in_a_source_the_mint_path_ignores_fails_the_floor():
    # Orion r1 q2 on PR #4784: live, every typed prompt is hub_orion (NULL rows are Orion's unsolicited
    # outreach or room_claude, both with an empty prompt). A new client writing typed prompts under another
    # source would leave her renames unmintable; the floor says so.
    assert c.source_floor({"hub_orion": 329}) == []
    assert c.source_floor({"hub_orion": 3, "": 2, "hub_app": 1}) == [
        "2 typed prompts in source NULL the rename mint path never reads (JUNIPER_CHAT_SOURCES)",
        "1 typed prompts in source hub_app the rename mint path never reads (JUNIPER_CHAT_SOURCES)"]


def test_by_source_prints_pairs_by_minter_with_the_turn_id_and_no_text():
    rows = [{"successor_id": "s-op", "minted_by": "operator",
             "old_statement": "Pip slept.", "new_statement": "Biscuit (formerly Pip) slept."},
            {"successor_id": "s-chat", "minted_by": "juniper_chat",
             "old_statement": "Ada slept.", "new_statement": "Bea (formerly Ada) slept.",
             "juniper_turns": [{"turn_id": "t-9", "text": "Ada goes by Bea now"}]},
            {"successor_id": "s-orion", "minted_by": "juniper_chat",
             "old_statement": "Cy slept.", "new_statement": "Dee (formerly Cy) slept.", "juniper_turns": []}]
    out = c.by_source(rows)
    assert out["operator"] == [{"current": "Biscuit", "former": "Pip", "turn_id": None, "successor_id": "s-op",
                                "refused": None}]
    assert out["juniper_chat"] == [
        {"current": "Bea", "former": "Ada", "turn_id": "t-9", "successor_id": "s-chat", "refused": None},
        {"current": "Dee", "former": "Cy", "turn_id": None, "successor_id": "s-orion",
         "refused": "no_juniper_turn_names_both"}]
    assert "goes by" not in str(out)
