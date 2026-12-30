"""No new hand-written "Juniper spoke" over chat_history_log.

A read that keeps only rows with a prompt is nearly always asking "did Juniper write this?". That needs the shared rule
(orion/schemas/said.py, or orion/regulation/juniper_turns.py), because a prompt may be somebody else's. This looks for such a
statement in a file that uses neither. It reads whole files, so it cannot see a second, wrong statement beside a right one."""
from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
READS_CHAT = re.compile(r"\bFROM\s+chat_history_log\b", re.I)
HAS_A_PROMPT = re.compile(r"\bprompt\b[^\n]{0,30}(<>|!=)\s*''|\bprompt\s+IS\s+NOT\s+NULL|length\([^\n]{0,30}\bprompt\b[^\n]{0,20}\)\s*(>|BETWEEN)", re.I)
SHARED = re.compile(r"\b(speaker_is_juniper|words_are_junipers|juniper_turn_predicate|JUNIPER_TURN_PREDICATE|JUNIPER_IDLE_MINUTES_SQL)")

# Reads that do not use the rule, with why. "OPEN" is a known gap, not a pass: the prompt is still written as hers.
ANY_SPEAKER = {
    "orion/prime/agenda_view.py": "shows the turn as 'chat: ...', with no name",
    "services/orion-durable-runs/app/experience_graph.py": "the turn Orion is in now, whoever speaks",
    "services/orion-graphiti-adapter/scripts/graphiti_trial2_inputs.py": "one-off trial input, over old rows",
    "services/orion-hub/scripts/room_claude_context.py": "OPEN: the transcript for Claude names every prompt Juniper",
    "services/orion-memory-consolidation/app/retry_degraded_classifies.py": "the turns before one turn, to score how new it is",
    "services/orion-recall/app/lived_rewrite.py": "OPEN: the search prompt says every message is from Juniper",
    "services/orion-thought/app/reverie_dice.py": "a moment to daydream about, with no name on it",
}


def _strings(source: str):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value
        elif isinstance(node, ast.JoinedStr):
            yield "".join(p.value if isinstance(p, ast.Constant) else "{}" for p in node.values)


def is_hand_written_copy(source: str) -> bool:
    return ("chat_history_log" in source and not SHARED.search(source)
            and any(READS_CHAT.search(s) and HAS_A_PROMPT.search(s) for s in _strings(source)))


def test_no_file_asks_whether_juniper_spoke_without_the_shared_rule():
    found = {str(p.relative_to(ROOT)) for top in ("orion", "services") for p in (ROOT / top).rglob("*.py")
             if not {"tests", "evals", "node_modules"} & set(p.relative_to(ROOT).parts)
             and is_hand_written_copy(p.read_text(encoding="utf-8", errors="replace"))}
    assert found - set(ANY_SPEAKER) == set(), "use orion/schemas/said.py, or add the file to ANY_SPEAKER with a reason"
    assert set(ANY_SPEAKER) - found == set(), "no longer reads prompts this way: take it off the list"


def test_the_check_sees_a_copy_and_lets_the_shared_rule_pass():
    copy = '''SQL = "SELECT max(created_at) FROM chat_history_log WHERE source = 'hub_orion' AND btrim(coalesce(prompt, '')) <> \'\'"'''
    assert is_hand_written_copy(copy)
    assert is_hand_written_copy(copy.replace('= "', '= f"'))
    assert not is_hand_written_copy("from orion.schemas.said import speaker_is_juniper_sql\n" + copy)
    assert not is_hand_written_copy('SQL = "SELECT response FROM chat_history_log WHERE correlation_id = $1"')
