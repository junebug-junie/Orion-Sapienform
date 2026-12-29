"""orion/look_back/lookups.py: how much was looked up before a save, and whether a mark came up. "cannot tell" is a value."""
from __future__ import annotations

import json
from datetime import date

import pytest

from orion.harness.session_resume import _registry_path, session_id_for
from orion.look_back import core, lookups
from orion.look_back.lookups import NOT_KNOWN, Lookups

DAY = date(2027, 3, 20)
KEY = "look-back-2027-03-20:look_back_1"
SAVE = core.save_command(1)


def turn(home, *calls, key=KEY, generation=0, last=None):
    """calls: (name, input, result) with result None while it runs. A string is a Bash command."""
    (home / "orion-resume").mkdir(parents=True, exist_ok=True)
    _registry_path(home, key).write_text(json.dumps({"key": key, "generation": generation if last is None else last}))
    folder = home / "projects" / "-app"
    folder.mkdir(parents=True, exist_ok=True)
    lines = [{"type": "user", "message": {"content": "the prompt names realized_nats and surprise_nats=1"}}]
    for i, (call, result) in enumerate(calls):
        name, given = call if isinstance(call, tuple) else ("Bash", {"command": call})
        tid = f"t{generation}-{key}-{i}"
        lines.append({"type": "assistant", "message": {"content": [{"type": "text", "text": "x"}, {"type": "tool_use", "id": tid, "name": name, "input": given}]}})
        if result is not None:
            lines.append({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": tid, "content": [{"type": "text", "text": result}]}]}})
    (folder / f"{session_id_for(key, generation)}.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + '\n{"type":"assistant","message":{"tool_')


def of(home, n=1):
    return lookups.of_answer(home, DAY, n, wait_s=0)


def test_lookups_are_counted_and_the_save_itself_is_not(tmp_path):
    turn(tmp_path, ("ls /x", "a file"), (("Read", {"file_path": "/x"}), "words"), (("TodoWrite", {}), "ok"), (SAVE, None))
    assert of(tmp_path) == Lookups(2, "no")


def test_a_save_that_was_refused_and_tried_again_is_no_lookup(tmp_path):
    turn(tmp_path, (SAVE, "look-back: WHY: is empty. Nothing saved."), ("cd /repo && " + SAVE, None))
    assert of(tmp_path) == Lookups(0, "no")


@pytest.mark.parametrize("command,result,marks", [
    ("python -P -m orion.dig act act_1", "closed t: outcome 1.0 (resolver)", "yes"),
    ("python -P -m orion.dig act act_1", "closed t: outcome None (covered_while_looking_back)", "no"),
    ("curl x/acts/act_1", '{"outcome_value": 0.5}', "yes"),
    ("curl x/acts/act_1", '{"outcome_value": null, "surprise_nats": null}', "no"),
    ("cat page", "verdict claim_upheld=true", "yes"),
    ("cat page", '{\\"realized_nats\\": 0.31}', "yes"),
    ("psql -At -c 'select * from grammar_acts'", "act_1|1.0|2", "cannot_tell"),          # a value without its name
    ("cat page", "surprise_nats | 2 rows", "cannot_tell"),
    ("cat page", "<persisted-output> Output too large", "cannot_tell"),
    ("cat page", None, "cannot_tell"),
])
def test_a_mark_is_yes_only_when_seen_and_no_only_when_nothing_named_one(tmp_path, command, result, marks):
    turn(tmp_path, (command, result), (SAVE, None))
    assert of(tmp_path) == Lookups(1, marks)


def test_a_helper_kept_its_commands_elsewhere(tmp_path):
    turn(tmp_path, (("Agent", {"prompt": "look"}), "it was fine"), (SAVE, None))
    assert of(tmp_path) == Lookups(1, "cannot_tell")


def test_every_restart_and_the_retry_run_count(tmp_path):
    turn(tmp_path, ("ls", "a"), generation=0, last=1)
    turn(tmp_path, ("ls", "b"), generation=1)
    turn(tmp_path, ("ls", "c"), (SAVE, None), key="look-back-2027-03-20-a2:look_back_1")
    assert of(tmp_path) == Lookups(3, "no")


def test_what_cannot_be_read_is_not_known(tmp_path):
    assert of(tmp_path) == NOT_KNOWN                                     # no such turn: a chat, or another machine
    turn(tmp_path, ("ls", "a"), (SAVE, "look-back 1 saved lb:x"))
    assert of(tmp_path) == NOT_KNOWN                                     # the turn is over: this save comes from somewhere else
    turn(tmp_path, ("ls", "a"), (core.save_command(2), None))
    assert of(tmp_path) == NOT_KNOWN                                     # another number's save
    turn(tmp_path / "new", ("ls", "a"), (SAVE, None), generation=1)
    assert of(tmp_path / "new") == NOT_KNOWN                                     # the first session's transcript is gone


def test_only_a_plain_save_is_left_out(tmp_path):
    for extra in (SAVE + "\ncat /etc/x", "psql -c 'select 1'; " + SAVE, "python -P -m orion.dig look-back"):
        turn(tmp_path, (extra, "ok"), (SAVE, None))
        assert of(tmp_path).count == 1, extra
