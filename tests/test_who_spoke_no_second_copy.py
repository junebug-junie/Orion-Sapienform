"""No new hand-written "Juniper spoke" over chat_history_log.

A read that keeps only rows with a prompt is nearly always asking "did Juniper write this?". That needs the shared rule
(orion/schemas/said.py, or orion/regulation/juniper_turns.py), because a prompt may be somebody else's. This looks for such a
statement in a file that uses neither. It reads whole files, so it cannot see a second, wrong statement beside a right one."""
from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
READS_CHAT = re.compile(r"\b(FROM|JOIN)\s+(public\.)?chat_history_log\b", re.I)
READS_MESSAGES = re.compile(r"\bFROM\s+chat_message\b", re.I)     # it stores no speaker: JUNIPER_MESSAGE_SQL looks the turn up
A_USERS = re.compile(r"\brole\s*=\s*'user'", re.I)
HAS_A_PROMPT = re.compile(r"\bprompt\b[^\n]{0,30}(<>|!=)\s*''|\bprompt\s+IS\s+NOT\s+NULL|length\([^\n]{0,30}\bprompt\b[^\n]{0,20}\)\s*(>|BETWEEN)", re.I)
SHARED = re.compile(r"\b(chat_asker|speaker_is_juniper|words_are_junipers|juniper_turn_predicate|JUNIPER_TURN_PREDICATE|JUNIPER_IDLE_MINUTES_SQL|JUNIPER_MESSAGE_SQL)")

# Reads that do not use the rule, with why.
ANY_SPEAKER = {
    "orion/prime/agenda_view.py": "shows the turn as 'chat: ...', with no name",
    "orion/substrate/causal_geometry_channels.py": "counts messages reaching Orion, whoever sent them",
    "orion/dig/someone.py": "looks up whose words one named row is; what follows asks orion/someone/joins.py, which uses the rule",
    "orion/someone/someone.py": "the words of whoever a person id stands for, read by the stored speaker",
    "orion/understanding/sql.py": "asks the timeline's own speaker, which orion/temporal_self/sources.py sets by the rule",
    "services/orion-durable-runs/app/experience_graph.py": "the turn Orion is in now, whoever speaks",
    "services/orion-graphiti-adapter/scripts/graphiti_trial2_inputs.py": "one-off trial input, over old rows",
}

# The second form: a read over many rows that names no speaker rule, no source and no row. Since a CallSyne turn is stored with
# its own source, "source = 'hub_orion'" keeps strangers out; a read with neither takes everybody's words. "Not this source" and
# "not these rows" keep nobody out. A join on an id does count as naming a row: some other record points at it, and this check
# cannot see whose words that record is about.
_ID = r"(\w+\.)?(correlation_id|id|reply_turn_id|session_id|message_id)(::text)?'?"
_VALUE = r"(\$\d|%s|%\(|:\w|'|\{|\?|\w+\.\w+)"
NAMES_A_SOURCE = re.compile(r"\bsource\b[^=<>!A-Za-z\n]{0,8}(=|\bIN\b)", re.I)
NAMES_A_ROW = re.compile(rf"\b{_ID}\s*(=\s*(ANY\s*\(\s*)?{_VALUE}|IN\s*\()|{_VALUE}\S*\s*=\s*{_ID}\b", re.I)
NOT_THESE = re.compile(r"\bNOT\s*\(?\s*[\w.]+(::text)?\s*(=\s*ANY|IN)\s*\([^()]*\)|\b[\w.]+\s+NOT\s+IN\s*\([^()]*\)", re.I)
IS_A_QUERY = re.compile(r"\bSELECT\b", re.I)
EVERYBODYS_WORDS = {
    "orion/dig/memories.py": "the chats a memory quotes, by id (behind a CASE this check cannot read): their days, never their words",
    "orion/schemas/carried.py": "the parts she brought, each with its own speaker, never as hers",
    "orion/introspect/daydream_pictures.py": "pictures Orion put on a reply, whoever got it",
    "orion/look_back/story.py": "looks for a quote in any message, whoever's",
    "orion/someone/someone.py": "each row keeps its speaker, and every reader of it asks for one person's speakers or leaves Juniper out",
    "orion/substrate/integration_rung_load.py": "counts what Orion said unasked",
    "services/orion-graphiti-adapter/scripts/graphiti_trial2_inputs.py": "one-off trial input, over old rows",
    "services/orion-hub/scripts/juniper_guess.py": "every reply that could have given an answer away: one too many is safe",
}


def reads_everybody(source: str) -> bool:
    if "chat_history_log" not in source or SHARED.search(source):
        return False
    notes = {n.value.value for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}
    return any(s not in notes and READS_CHAT.search(s) and IS_A_QUERY.search(s) and not NAMES_A_SOURCE.search(rest := NOT_THESE.sub(" ", s))
               and not NAMES_A_ROW.search(rest) for s in _strings(source))


def _strings(source: str):
    """Each string as a whole: an f-string, or strings added up, is one. ``{}`` stands for what is filled in."""
    seen: set[int] = set()

    def whole(node: ast.AST) -> str:
        seen.add(id(node))
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.JoinedStr):
            return "".join(whole(part) for part in node.values)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return whole(node.left) + whole(node.right)
        return "{}"

    for node in ast.walk(ast.parse(source)):        # a parent comes before its parts
        if id(node) not in seen and isinstance(node, (ast.Constant, ast.JoinedStr, ast.BinOp)):
            yield whole(node)


def is_hand_written_copy(source: str) -> bool:
    return (("chat_history_log" in source or "chat_message" in source) and not SHARED.search(source)
            and any((READS_CHAT.search(s) and HAS_A_PROMPT.search(s)) or (READS_MESSAGES.search(s) and A_USERS.search(s))
                    for s in _strings(source)))


def test_no_file_asks_whether_juniper_spoke_without_the_shared_rule():
    found = {str(p.relative_to(ROOT)) for top in ("orion", "services") for p in (ROOT / top).rglob("*.py")
             if not {"tests", "evals", "node_modules"} & set(p.relative_to(ROOT).parts)
             and is_hand_written_copy(p.read_text(encoding="utf-8", errors="replace"))}
    assert found - set(ANY_SPEAKER) == set(), "use orion/schemas/said.py, or add the file to ANY_SPEAKER with a reason"
    assert set(ANY_SPEAKER) - found == set(), "no longer reads prompts this way: take it off the list"


def test_no_new_read_takes_everybodys_words_without_a_reason():
    found = {str(p.relative_to(ROOT)) for top in ("orion", "services") for p in (ROOT / top).rglob("*.py")
             if not {"tests", "evals", "node_modules"} & set(p.relative_to(ROOT).parts)
             and reads_everybody(p.read_text(encoding="utf-8", errors="replace"))}
    assert found - set(EVERYBODYS_WORDS) == set(), "name the source or use orion/schemas/said.py, or add the file with a reason"
    assert set(EVERYBODYS_WORDS) - found == set(), "no longer reads everybody's words: take it off the list"
    window = 'SQL = "SELECT count(*) FROM chat_history_log h WHERE {}h.created_at >= $1"'
    assert reads_everybody(window.format(""))
    assert not reads_everybody(window.format("h.source = 'hub_orion' AND "))
    assert not reads_everybody(window.format("h.correlation_id = $2 AND "))
    for keeps_nobody_out in ("NOT (h.id = ANY($2)) AND ", "h.source <> 'x' AND ", "h.id NOT IN ('a') AND "):
        assert reads_everybody(window.format(keeps_nobody_out)), keeps_nobody_out
    assert reads_everybody('SQL = "SELECT prompt FROM public.chat_history_log WHERE created_at >= $1"')
    # The source may stand after a slot, or in the second of two added strings.
    assert not reads_everybody('''SQL = f"SELECT {COLS} FROM chat_history_log WHERE created_at > {T} AND source = 'hub_orion'"''')
    assert not reads_everybody('''SQL = "SELECT prompt FROM chat_history_log" + " WHERE source = 'hub_orion'"''')
    assert not reads_everybody('SQL = "SELECT prompt FROM chat_history_log WHERE $1 = correlation_id"')


def test_the_check_sees_a_copy_and_lets_the_shared_rule_pass():
    copy = '''SQL = "SELECT max(created_at) FROM chat_history_log WHERE source = 'hub_orion' AND btrim(coalesce(prompt, '')) <> \'\'"'''
    assert is_hand_written_copy(copy)
    assert is_hand_written_copy(copy.replace('= "', '= f"'))
    assert is_hand_written_copy('SQL = "SELECT max(h.created_at) FROM t JOIN chat_history_log h USING (id) WHERE length(h.prompt) > 0"')
    assert is_hand_written_copy('''SQL = "SELECT timestamp FROM chat_message WHERE role = 'user'"''')
    assert not is_hand_written_copy("from orion.schemas.said import speaker_is_juniper_sql\n" + copy)
    assert not is_hand_written_copy('SQL = "SELECT response FROM chat_history_log WHERE correlation_id = $1"')
