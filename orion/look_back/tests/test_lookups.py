"""orion/look_back/lookups.py: how much was looked up before a save, and whether a mark came up. "cannot tell" is a value."""
from __future__ import annotations

import json
from datetime import date

import pytest

from orion.harness.session_resume import _registry_path, session_id_for
from orion.look_back import core, lookups
from orion.look_back.lookups import NOT_KNOWN, Lookups
from orion.orion_day.temporal_core import render_temporal_core
from orion.orion_day.tests.test_day_input import _core_day
from orion.refs import _render_act

DAY = date(2027, 3, 20)
ACT = "act_0123456789abcdef01234567"       # the act Orion is asked about
OTHER = "act_fedcba9876543210fedcba98"
RUN = "a1b2c3d4e5f6"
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
    return lookups.of_answer(home, DAY, n, ACT, RUN, wait_s=0)


def test_lookups_are_counted_and_the_save_itself_is_not(tmp_path):
    turn(tmp_path, ("ls /x", "a file"), (("Read", {"file_path": "/x"}), "words"), (("TodoWrite", {}), "ok"), (SAVE, None))
    assert of(tmp_path) == Lookups(2, "no")


def test_a_save_that_was_refused_and_tried_again_is_no_lookup(tmp_path):
    turn(tmp_path, (SAVE, "look-back: WHY: is empty. Nothing saved."), ("cd /repo && " + SAVE, None))
    assert of(tmp_path) == Lookups(0, "no")


NO = "look-back: WHY: is 876 characters; at most 800. Nothing saved."
TWO = SAVE + "\n" + core.save_command(2)


@pytest.mark.parametrize("running,lookups_seen,marks", [
    (TWO, 1, "no"), (core.save_command(2) + "\n" + SAVE, 1, "no"), ("cd /repo && " + TWO, 1, "no"),        # two answers in one command
    (SAVE + "\necho done", 1, "no"), (SAVE.replace("write 1", 'write "1"'), 1, "no"),
    (SAVE.replace("<<'EOF'", "<<'EOF' && cat page"), 1, "no"), (SAVE.replace("python ", "python3.11 "), 1, "no"),
    ("set -e\nexport A=1\n# save\ncd \"/a b\" && " + SAVE, 1, "no"), (SAVE.replace("write 1", "write 01"), 1, "no"),
    # What was read before the save in its own command is not in the record yet.
    ("cat page\n" + SAVE, None, "cannot_tell"), ("cat > /tmp/a <<'EOF'\nx\nEOF\n" + SAVE, None, "cannot_tell")])
def test_a_save_is_found_whatever_else_its_command_does(tmp_path, running, lookups_seen, marks):
    turn(tmp_path, ("ls /x", "a file"), (running, None))
    assert of(tmp_path) == (NOT_KNOWN if lookups_seen is None else Lookups(lookups_seen, marks))


def test_two_saves_in_one_finished_command_are_no_lookup_and_a_page_read_with_them_is_one(tmp_path):
    turn(tmp_path, (TWO, NO), (SAVE + "\ncat page", NO + "\nwords"), (SAVE, None))
    assert of(tmp_path) == Lookups(1, "no")


@pytest.mark.parametrize("earlier,count", [
    (SAVE.replace("<<'EOF'", "<<'EOF' 2>&1"), 0), (SAVE.replace("write 1", "write 1 2>&1"), 0), (SAVE.replace("<<'EOF'", "<<'EOF' || true"), 0),
    (SAVE + '\necho "exit $?"', 0), ("echo hi", 1), (SAVE + "\necho $(cat page)", 1), (SAVE + "\ncat page", 1)])
def test_a_save_with_a_redirect_or_an_echo_is_no_lookup(tmp_path, earlier, count):
    turn(tmp_path, (earlier, NO), (SAVE, None))
    assert of(tmp_path).count == count


def test_a_long_answer_is_read_fast(tmp_path):
    import time

    turn(tmp_path, (SAVE.replace("WHY: your words", "WHY: " + "\n" * 10000 + "a b " * 5000), NO), ("cat <<'EOF'\n" + "\n" * 10000, "x"), (SAVE, None))
    start = time.monotonic()
    assert of(tmp_path).count == 1 and time.monotonic() - start < 2


@pytest.mark.parametrize("running", [
    "grep -rn 'python -P -m orion.dig look-back write 1' /x", "echo \"python -P -m orion.dig look-back write 1\"", core.save_command(2),
    core.save_command(2).replace("WHY: your words", "WHY: I ran\npython -P -m orion.dig look-back write 1")])
def test_a_command_that_only_names_the_save_is_not_the_save(tmp_path, running):
    turn(tmp_path, (running, None))
    assert of(tmp_path) == NOT_KNOWN


@pytest.mark.parametrize("command,result,marks", [
    ("python -P -m orion.dig act act_1", "\n".join(_render_act({"act_id": ACT, "closed_at": "t", "outcome_value": 1.0, "outcome_source": "resolver"})), "yes"),
    ("python -P -m orion.dig act act_1", "\n".join(_render_act({"act_id": ACT, "closed_at": "t", "outcome_source": "covered_while_looking_back"})), "no"),
    # A mark of another act tells nothing about this one, and is its own answer.
    ("python -P -m orion.dig act act_2", "\n".join(_render_act({"act_id": OTHER, "closed_at": "t", "outcome_value": 1.0, "outcome_source": "resolver"})), "another_act"),
    ("curl x/acts/act_2", '{"act_id": "' + OTHER + '", "parent_act_id": "act_' + "1" * 24 + '", "outcome_value": 0.5}', "another_act"),
    ("sql 'from grammar_acts'", json.dumps([{"act_id": ACT, "outcome_value": None}, {"act_id": OTHER, "outcome_value": 1}]), "another_act"),
    ("sql 'from grammar_acts'", json.dumps({"rows": [{"act_id": OTHER, "outcome_value": 1}, {"outcome_value": 1, "act_id": ACT}]}), "yes"),
    ("sql x", '{"act_id": "' + OTHER + '", "error": null}\n{"act_id": "' + ACT + '", "surprise_nats": 0.2}', "yes"),
    ("sql x", json.dumps([{"act_id": OTHER, "parent_act_id": ACT, "outcome_value": 1}]), "cannot_tell"),       # it names both
    ("sql x", json.dumps([{"act_id": OTHER, "outcome_value": 1}, {"outcome_value": 0.2}]), "cannot_tell"),    # the second could be this one
    ("sql x; cat orion_day.md", json.dumps([{"act_id": OTHER, "outcome_value": 1}]), "cannot_tell"),
    # A curiosity run's marks are stored by its run id.
    ("sql x", json.dumps([{"run_id": RUN, "realized_nats": 0.31}]), "yes"),
    ("sql x", json.dumps([{"run_id": "0f0f0f0f0f0f", "realized_nats": 0.31}]), "another_act"),
    ("sql x", json.dumps([{"run_id": None, "realized_nats": 0.31}]), "cannot_tell"),
    ("curl x/acts/act_1", '{"act_id": "' + ACT + '", "outcome_value": 0.5}', "yes"),
    ("curl x/acts/act_1", '{"outcome_value": null, "surprise_nats": null}', "no"),
    # A close note is code's word on how it went. A covered one is not, and neither is what Orion wrote in it.
    ("curl x/acts/act_1", '{"act_id": "' + ACT + '", "outcome_value": null, "outcome_note": "settled: question act_x: it ran"}', "yes"),
    ("curl x/acts/act_1", json.dumps({"act_id": ACT, "outcome_note": core.NOTE_COVERED}), "no"),
    ("curl x/acts/act_1", json.dumps({"act_id": ACT, "outcome_note": core.NOTE_COVERED + core.OWN_WORDS_FOLLOW + "I trust the roots."}), "no"),
    ("curl x/acts/act_1", json.dumps({"act_id": ACT, "outcome_note": None}), "no"),
    ("python -P -m orion.dig act act_1", "\n".join(_render_act({"act_id": ACT, "closed_at": "t", "outcome_note": "completed"})), "yes"),
    ("python -P -m orion.dig act act_1", "\n".join(_render_act({"act_id": ACT, "closed_at": "t", "outcome_source": "covered_while_looking_back",
                                                               "outcome_note": core.NOTE_COVERED})), "no"),
    ("python -P -m orion.dig act act_2", "\n".join(_render_act({"act_id": OTHER, "closed_at": "t", "outcome_note": "faded: 24 h"})), "another_act"),
    ("sql 'from grammar_events'", '{"event_kind": "act_closed", "value": 1}', "cannot_tell"),
    ("cat page", f"{ACT} verdict claim_upheld=true", "yes"),
    ("cat page", '{\\"act\\": \\"' + ACT + '\\", \\"realized_nats\\": 0.31}', "yes"),
    # The same words stand on rows that are about no act: a prediction, a belief. Then nobody can tell.
    ("cat page", "verdict claim_upheld=true", "cannot_tell"),
    ("psql -c x", '{"surprise_nats": 0.31, "prediction_error": 0.2}', "cannot_tell"),
    ("psql -c x", '{"act_id": null, "posterior_mean": 0.6}', "cannot_tell"),
    ("cat page", "closed: outcome 1.0 (resolver)", "cannot_tell"),
    # What a day page or a letter says of an act in words.
    ("cat page", "- act:say hub.outreach: 3 (2 held, 1 did not hold)", "cannot_tell"),
    ("cat page", "it moved you 0.4 nats", "cannot_tell"),
    ("python -P -m orion.dig day-letter 2027-03-12 1", "a quiet day", "cannot_tell"),
    ("python -P -m orion.dig --dig x organs 2027-03-12", "a quiet day", "cannot_tell"),
    ("psql -c 'select note_md from orion_day_letter'", "a quiet day", "cannot_tell"),
    ("cat /mnt/orion-fcc/self/dream_day/2027-03-12.md", "a quiet day", "cannot_tell"),
    ("psql -At -c 'select * from grammar_acts'", "act_1|1.0|2", "cannot_tell"),          # a value without its name
    ("cat page", "surprise_nats | 2 rows", "cannot_tell"),
    ("cat page", "<persisted-output> Output too large", "cannot_tell"),
    ("cat page", None, "cannot_tell"),
])
def test_a_mark_is_yes_only_when_seen_and_no_only_when_nothing_named_one(tmp_path, command, result, marks):
    turn(tmp_path, (command, result), (SAVE, None))
    assert of(tmp_path) == Lookups(1, marks)


FIRST = ["lb:2027-03-01:1:0123456789", "The seedlings needed me, and I'd water them again — \"gladly\".", "short one",
         "It stood on the sheet and in the records, so it shows nothing."]


@pytest.mark.parametrize("command,result,earlier", [
    ("grep act_1 looked_back.jsonl", json.dumps({"answer_id": FIRST[0], "worth": "no"}), "yes"),
    ("cat x", json.dumps({"why": FIRST[1]}), "yes"),                                              # written with JSON escapes
    ("cat x", "a line before\n" + FIRST[1].replace("again", "again\n"), "yes"),
    ("jq .worth /x/self/looked_back.jsonl", '"no"', "cannot_tell"),                               # the grade alone: nobody can tell whose
    ("cat /x/self/look_back/2027-03-01.json", "x", "cannot_tell"), ("tail /x/self/*", "x", "cannot_tell"),
    ("cat x", "<persisted-output> Output too large", "cannot_tell"), ("cat x", None, "cannot_tell"),
    ("cat x", FIRST[3], "no"), ("cat x", "a short one", "no"),                                    # given anyway, and too short to be it
    ("python -P -m orion.dig look-back", f"held back. The file is not closed: $ORION_DIG_HOME/self/{core.LEDGER_FILE}.", "no"),
    ("sql 'select act_id from look_back_open'", ACT, "no"),
])
def test_whether_the_first_answer_came_up_is_yes_no_or_cannot_tell(tmp_path, command, result, earlier):
    turn(tmp_path, (command, result), (SAVE, None))
    got = lookups.of_answer(tmp_path, DAY, 1, ACT, RUN, wait_s=0, earlier=FIRST, known=["On the sheet: " + FIRST[3]])
    assert got.earlier == earlier
    assert of(tmp_path).earlier is None                       # not a second asking: nobody asked


def test_with_no_lookup_the_first_answer_was_not_read_and_with_no_record_nobody_knows(tmp_path):
    ask = lambda: lookups.of_answer(tmp_path, DAY, 1, ACT, RUN, wait_s=0, earlier=FIRST).earlier   # noqa: E731
    assert ask() == "cannot_tell"
    turn(tmp_path, (SAVE, None))
    assert ask() == "no"
    assert lookups.of_answer(tmp_path, DAY, 1, ACT, RUN, wait_s=0, earlier=[]).earlier == "cannot_tell"


def test_the_real_text_of_a_day_that_tells_what_held_is_never_a_no(tmp_path):
    """The words orion/orion_day/temporal_core.py writes into the daily letter, line by line, wherever Orion read them."""
    lines = [x for x in render_temporal_core(*_core_day()).text.splitlines() if "held" in x or "did not hold" in x or "raded" in x]
    assert any("(2 held)" in x for x in lines) and any("claim did not hold" in x for x in lines)
    for line in lines:
        turn(tmp_path, ("cat page", "the day\n" + line), (SAVE, None))
        assert of(tmp_path) == Lookups(1, "cannot_tell"), line


def test_this_acts_mark_counts_before_everything_else_and_another_acts_only_when_all_else_is_clear(tmp_path):
    mine, others, page = f'{{"act_id": "{ACT}", "outcome_value": 1}}', f'{{"act_id": "{OTHER}", "outcome_value": 1}}', "2 held"
    for results, marks in (((others, page, mine), "yes"), ((others, page), "cannot_tell"), ((others, "a file"), "another_act")):
        turn(tmp_path, *(("cat x", r) for r in results), (SAVE, None))
        assert of(tmp_path) == Lookups(len(results), marks)


def test_a_mark_on_the_work_of_a_concern_is_a_mark_of_that_concern(tmp_path):
    turn(tmp_path, ("sql x", json.dumps([{"source_ref": OTHER, "outcome_value": 1}])), (SAVE, None))
    assert of(tmp_path).marks == "another_act"
    assert lookups.of_answer(tmp_path, DAY, 1, ACT, None, work=[OTHER], wait_s=0).marks == "yes"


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
