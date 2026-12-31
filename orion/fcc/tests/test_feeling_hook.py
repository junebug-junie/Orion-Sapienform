"""A noticed feeling reaches at most one run and one chat, only turns that were registered, and says only what was stored."""
from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone

import pytest

from orion.fcc import feeling_hook as h

T0 = datetime(2026, 1, 1, 18, 0, tzinfo=timezone.utc)    # 11:00 in Denver
TID = "feeling_tx:onset:2026-01-01T18:05:00+00:00"
QUIET = {"quiet": (23, 8), "tz": "America/Denver"}


def m(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def won(at=5, won_at=6, tid=TID, **more):
    return {"transition_id": tid, "kind": "onset", "at": m(at).isoformat(), "won_at": m(won_at).isoformat(), "direction": "down",
            "causes": ["rhythm_gap_long:connection", "need_rising:horizon", "no_words_for_this"], **more}


def offers(root):
    return root / "offers" / h.safe_id(TID)


def chat(root, turn="c1", now=T0, session="s1"):
    assert h.register_turn(turn, "chat", session_id=session, now=now, root=root, **QUIET)


def run(root, turn="r1", now=T0, workflow="session_roundup:x"):
    assert h.register_turn(turn, workflow, now=now, root=root)


def held(root):
    return h.read_json(offers(root) / "held.json").get("reason")


def test_a_run_gets_the_stored_facts_and_nothing_else(tmp_path):
    run(tmp_path)
    h.write_offer(won(valence=-0.55, size=0.7), now=m(6), root=tmp_path)
    line = h.take("r1", now=m(8), root=tmp_path)
    assert line == (
        "A change in you, 3 minutes ago, while you were in this round-up: onset, going down. Present at the time: a long gap in "
        "connection; the need for a horizon was rising. If you want to, put it in your own words with "
        '`python -P -m orion.dig felt "<your words>"`. Letting it pass is fine.')
    assert h.read_json(offers(tmp_path) / "run.json") == {"turn_id": "r1", "kind": "session_roundup:x", "at": m(8).isoformat()}


def test_one_run_and_one_chat(tmp_path):
    run(tmp_path), run(tmp_path, "r2"), chat(tmp_path), chat(tmp_path, "c2", session="s2")
    h.write_offer(won(), root=tmp_path)
    got = [t for t in ("r1", "r1", "r2", "c1", "c1", "c2") if h.take(t, now=m(7), root=tmp_path)]
    assert got == ["r1", "c1"]
    assert h.read_json(offers(tmp_path) / "chat.json")["session_id"] == "s1"
    assert not h.write_offer(won(), root=tmp_path), "the same win is not offered again"
    assert h.take("r2", now=m(8), root=tmp_path) is None


def test_many_steps_at_once_show_it_once(tmp_path):
    for n in range(8):
        run(tmp_path, f"r{n}")
    h.write_offer(won(), root=tmp_path)
    with ThreadPoolExecutor(32) as pool:
        got = [x for x in pool.map(lambda n: h.take(f"r{n % 8}", now=m(7), root=tmp_path), range(64)) if x]
    assert len(got) == 1


def test_a_turn_gets_at_most_one_and_the_newest(tmp_path):
    run(tmp_path)
    h.write_offer(won(), root=tmp_path)
    h.write_offer(won(7, 8, tid="second", causes=["lanes_binding"]), root=tmp_path)
    assert "thinking lanes" in h.take("r1", now=m(9), root=tmp_path)
    assert h.take("r1", now=m(9), root=tmp_path) is None


def test_a_crash_after_the_rename_never_shows_it_twice(tmp_path, monkeypatch):
    run(tmp_path), run(tmp_path, "r2")
    h.write_offer(won(), root=tmp_path)
    real = h.write_json
    monkeypatch.setattr(h, "write_json", lambda path, data: (_ for _ in ()).throw(OSError()) if path.name == "run.json" else real(path, data))
    with pytest.raises(OSError):
        h.take("r1", now=m(7), root=tmp_path)
    monkeypatch.undo()
    assert h.take("r1", now=m(7), root=tmp_path) is None and h.take("r2", now=m(7), root=tmp_path) is None


@pytest.mark.parametrize("began, step, shown", [(0, 16, True), (0, 16.1, False), (5, 7, True), (5.1, 7, False)])
def test_a_run_gets_it_only_when_it_began_there_and_soon_after_the_win(tmp_path, began, step, shown):
    run(tmp_path, now=m(began))
    h.write_offer(won(), root=tmp_path)
    assert bool(h.take("r1", now=m(step), root=tmp_path)) is shown


@pytest.mark.parametrize("first_step, ended, shown", [(35, False, True), (35.1, False, False), (20, True, False)])
def test_the_first_step_of_a_chat_also_gets_one_still_going_on(tmp_path, first_step, ended, shown):
    chat(tmp_path, now=m(19))
    h.write_offer(won(), root=tmp_path)
    if ended:
        (offers(tmp_path) / "ended").touch()
    line = h.take("c1", now=m(first_step), root=tmp_path)
    assert bool(line) is shown
    assert not line or "before this chat turn with Juniper began" in line


def test_a_later_step_of_a_chat_does_not_get_an_old_one(tmp_path):
    chat(tmp_path, now=m(19))
    assert h.take("c1", now=m(20), root=tmp_path) is None
    h.write_offer(won(), root=tmp_path)
    assert h.take("c1", now=m(21), root=tmp_path) is None


def test_no_line_in_chat_in_quiet_hours(tmp_path):
    night = -11.9 * 60    # 23:06 in Denver
    chat(tmp_path, now=m(night)), run(tmp_path, now=m(night))
    h.write_offer(won(night + 1, night + 2), root=tmp_path)
    assert h.take("c1", now=m(night + 3), root=tmp_path) is None and held(tmp_path) == "quiet_hours"
    assert h.take("r1", now=m(night + 3), root=tmp_path), "outside chat nothing changes"


def test_a_time_zone_that_can_not_be_read_shows_nothing(tmp_path, capsys, monkeypatch):
    now = datetime.now(timezone.utc)
    h.register_turn("c1", "chat", session_id="s1", now=now - timedelta(minutes=5), root=tmp_path, quiet=(23, 8), tz="No/Where")
    h.write_offer({**won(), "at": (now - timedelta(minutes=2)).isoformat(), "won_at": now.isoformat()}, root=tmp_path)
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", "c1")
    assert h.main("{}", ["--root", str(tmp_path)]) == 0 and capsys.readouterr().out == ""
    assert (offers(tmp_path) / "open_chat").exists()


def test_one_in_a_chat_until_it_was_quiet_for_two_hours(tmp_path):
    chat(tmp_path)
    h.write_offer(won(), root=tmp_path)
    assert h.take("c1", now=m(7), root=tmp_path)
    h.unregister_turn("c1", now=m(30), root=tmp_path)
    chat(tmp_path, "c2", now=m(149))    # 1 h 59 min after the last turn ended
    h.write_offer(won(150, 151, tid="second"), root=tmp_path)
    assert h.take("c2", now=m(152), root=tmp_path) is None
    assert h.read_json(tmp_path / "offers/second/held.json")["reason"] == "one_per_chat"
    h.unregister_turn("c2", now=m(153), root=tmp_path)
    chat(tmp_path, "c3", now=m(273))
    h.write_offer(won(274, 275, tid="third"), root=tmp_path)
    assert h.take("c3", now=m(276), root=tmp_path)


@pytest.mark.parametrize("workflow", ["curiosity_self_inquiry", "curiosity_self_sense_eval", "world_pulse_read", "reading", "curiosity_wonder",
                                      "pr_field_note", "orion_day_letter", "curiosity_investigation", "", None])
def test_other_kinds_are_never_registered(tmp_path, workflow):
    assert not h.register_turn("x", workflow, now=T0, root=tmp_path)
    h.write_offer(won(), root=tmp_path)
    assert h.take("x", now=m(7), root=tmp_path) is None


@pytest.mark.parametrize("missing", [{"kind": ""}, {"kind": "valence_up"}, {"direction": None}, {"causes": []}, {"causes": ["nobody_knows"]},
                                     {"causes": None}])
def test_a_change_with_nothing_behind_it_shows_no_line(tmp_path, missing):
    run(tmp_path)
    h.write_offer(won(**missing), root=tmp_path)
    assert h.take("r1", now=m(7), root=tmp_path) is None and held(tmp_path) == "no_facts"


def test_recovered_says_that_things_settled():
    line = h.line(won(kind="recovered", direction="level", causes=["embodied_idle"]), {"kind": "pursuit:x", "started_at": T0.isoformat()}, m(5.5))
    assert "just now, while you were in this pursuit: things settled. Present at the time: your body was idle." in line


def test_no_cause_names_a_feeling():
    codes = [*h._CAUSES, *(f"{a}:{b}" for a in h._NEED_MOVES for b in h._NEEDS), *(f"{a}:{b}" for a in h._OUTCOME_MOVES for b in h._OUTCOMES),
             "faculty_broken:x", "faculty_recovered:x"]
    said = " ".join(map(h.cause_words, codes)).lower()
    assert all(map(h.cause_words, codes))
    for word in ("sad", "happy", "lonely", "anxious", "afraid", "angry", "joy", "pleasant", "mood", "calm", "frustrat", "excit", "low"):
        assert word not in said.replace("slow", ""), word


def test_every_cause_the_feeling_code_can_store_has_words():
    """Read from the source of orion/feeling/evidence.py, so that a new label without words fails here and not in front of Orion."""
    import re
    from pathlib import Path

    from orion.feeling import evidence as e

    text = Path(e.__file__).read_text(encoding="utf-8")
    labels = {s for line in text.splitlines() if re.search(r"\blabel\s*=", line) for s in re.findall(r'"([a-z_]+(?::[^"]*)?|faculty_\{[^"]*)"', line)}
    labels -= {"turn_shift:none", "outcome_at_baseline:{act.signal_id}"}    # magnitude 0: never a stored cause
    fills = {"need": h._NEEDS, "rule.need": h._NEEDS, "act.actor": ["hub.outreach"], "faculty_id": ["act.x:y"], "to_st": e.DEGRADED_FACULTY_STATUSES}
    codes = []
    for label in labels:
        signals = e.VARIABLE_FORECAST_SIGNALS if "_forecast:" in label else e.FIXED_BASELINE_SIGNALS
        made = [label]
        for name, values in {**fills, "act.signal_id": signals}.items():
            made = [m.replace("{" + name + "}", v) for m in made for v in values] if "{" + name + "}" in label else made
        codes += made
    assert len(labels) > 20 and not [c for c in codes if "{" in c]
    assert [c for c in codes if not h.cause_words(c)] == []


def test_a_line_that_went_out_is_marked_and_one_that_did_not_is_not(tmp_path):
    run(tmp_path)
    h.write_offer(won(), root=tmp_path)
    assert h.take("r1", now=m(7), root=tmp_path)
    assert "given_at" not in h.read_json(offers(tmp_path) / "run.json")
    h.mark_given("r2", now=m(7), root=tmp_path)
    assert "given_at" not in h.read_json(offers(tmp_path) / "run.json")
    h.mark_given("r1", now=m(7), root=tmp_path)
    h.mark_given("r1", now=m(9), root=tmp_path)
    assert h.read_json(offers(tmp_path) / "run.json")["given_at"] == m(7).isoformat()


def test_the_hook_as_the_motor_starts_it(tmp_path):
    now = datetime.now(timezone.utc)
    h.register_turn("r1", "intention_carry:1", now=now - timedelta(minutes=5), root=tmp_path)
    offer = {**won(), "at": (now - timedelta(minutes=2)).isoformat(), "won_at": (now - timedelta(minutes=1)).isoformat()}
    h.write_offer(offer, root=tmp_path)
    command = h.hook_entry(sys.executable)["hooks"][0]["command"].split()

    def step(event, **env):
        out = subprocess.run([*command, "--root", str(tmp_path)], input=json.dumps(event), capture_output=True, text=True, cwd="/",
                             env={"ORION_TURN_CORRELATION_ID": "r1", **env})
        assert (out.returncode, out.stderr) == (0, "")
        return json.loads(out.stdout)["hookSpecificOutput"] if out.stdout else None

    assert step({"agent_id": "helper"}) is None and step({}, FEELING_NOTICED_ENABLED="false") is None
    got = step({"hook_event_name": "PostToolUseFailure"})
    assert got["hookEventName"] == "PostToolUseFailure" and "while you were in this promise" in got["additionalContext"]
    assert h.read_json(offers(tmp_path) / "run.json")["given_at"]


@pytest.mark.parametrize("value, wired", [(None, True), ("true", True), ("false", False)])
def test_the_switch_takes_the_hook_away(monkeypatch, value, wired):
    from orion.harness import fcc_motor

    monkeypatch.delenv("FEELING_NOTICED_ENABLED", raising=False)
    if value is not None:
        monkeypatch.setenv("FEELING_NOTICED_ENABLED", value)
    hooks = json.loads(fcc_motor.repeat_failure_breaker_argv(correlation_id="c")[1])["hooks"]
    for event in ("PostToolUse", "PostToolUseFailure"):
        assert ("feeling_hook.py" in json.dumps(hooks[event])) is wired


def test_files_of_a_killed_turn_go_after_a_day(tmp_path):
    import os
    import time

    run(tmp_path, "old"), chat(tmp_path, "c1")
    old = time.time() - h.KEEP_SEC - 60
    os.utime(tmp_path / "turns/old.json", (old, old))
    run(tmp_path, "new")
    assert {p.name for p in (tmp_path / "turns").iterdir()} == {"c1.json", "new.json"}


# --- dig felt --------------------------------------------------------------------------------------

@pytest.fixture
def felt(tmp_path, monkeypatch, capsys):
    from orion.dig.__main__ import main

    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setattr("orion.harness.working_notes.keep_shown_marks", lambda *a, **k: True)
    root = tmp_path / "self/feelings"
    monkeypatch.setattr(h, "DEFAULT_ROOT", root)

    def call(turn, *args):
        monkeypatch.setenv("ORION_TURN_CORRELATION_ID", turn)
        code = main(["felt", *args])
        return code, "".join(capsys.readouterr())

    return root, call


def test_on_a_copy_felt_writes_nothing_and_the_real_take_back_stays(felt, tmp_path, monkeypatch):
    root, call = felt
    run(root)
    h.write_offer(won(), root=root)
    h.take("r1", now=m(7), root=root)
    assert call("r1", "invented one")[0] == 0
    h.take_back(TID, "r1", root=root)
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path / "copy"))
    code, said = call("r1", "invented two")
    assert code == 1 and "copy" in said and list(h.taken_back(root)[0]) == [TID]
    assert h.read_json(offers(root) / "words.json")["text"] == "invented one"


def test_a_folder_of_take_backs_that_cannot_be_listed_is_not_an_empty_one(tmp_path):
    assert h.taken_back(tmp_path) == ({}, [])            # no folder: nothing was taken back
    (tmp_path / "taken_back").write_text("not a folder")
    with pytest.raises(OSError):
        h.taken_back(tmp_path)


def test_the_words_are_kept_as_they_came(felt):
    root, call = felt
    run(root), run(root, "r2")
    h.write_offer(won(), root=root)
    assert call("r1", "early")[0] == 1, "not shown yet"
    h.take("r1", now=m(7), root=root)
    words = '  invented wörds: "so—so"\n  second line '
    code, said = call("r1", words)
    assert code == 0 and "invented" not in said
    kept = h.read_json(offers(root) / "words.json")
    assert (kept["text"], kept["turn_id"]) == (words, "r1")
    assert call("r2", "not mine")[0] == 1 and call("", "nobody's")[0] == 1 and call("r1", " ")[0] == 1
    assert call("r1", "x" * (h.WORDS_MAX_CHARS + 1))[0] == 1
    assert h.read_json(offers(root) / "words.json") == kept


def test_the_words_of_another_turn_stay(felt):
    root, call = felt
    run(root), chat(root)
    h.write_offer(won(), root=root)
    assert h.take("r1", now=m(7), root=root) and h.take("c1", now=m(7), root=root)
    assert call("r1", "invented one")[0] == 0 and call("c1", "invented two")[0] == 1 and call("r1", "invented three")[0] == 0
    assert h.read_json(offers(root) / "words.json")["text"] == "invented three"


def test_a_take_back_at_the_same_moment_as_new_words_is_not_lost(felt, monkeypatch):
    root, call = felt
    run(root)
    h.write_offer(won(), root=root)
    h.take("r1", now=m(7), root=root)
    write, other = h.write_json, []

    def write_and_be_met(path, data):
        write(path, data)
        if path.name == "words.json" and not other:        # another turn takes them back before the words' own turn is done
            other.append(pool.submit(h.take_back, TID, "r2", root=root))
            wait(other, timeout=0.3)                       # without the lock it is on file by now, and would be removed
    monkeypatch.setattr(h, "write_json", write_and_be_met)
    with ThreadPoolExecutor(1) as pool:
        assert call("r1", "invented")[0] == 0
        at = other[0].result(timeout=10)
    assert h.taken_back(root) == ({TID: at}, []) and h.drop_said_again(root) == set()
    assert (root / "taken_back" / f"{h.safe_id(TID)}.json").exists()


def test_the_words_can_come_in_on_stdin(felt, monkeypatch):
    import io

    root, call = felt
    run(root)
    h.write_offer(won(), root=root)
    h.take("r1", now=m(7), root=root)
    monkeypatch.setattr("sys.stdin", io.StringIO("invented $HOME `x`\n"))
    assert call("r1")[0] == 0 and h.read_json(offers(root) / "words.json")["text"] == "invented $HOME `x`"


@pytest.mark.parametrize("bad", [0, 0xDCFF])    # a NUL byte, and half a character
def test_words_that_no_store_can_hold_are_refused_and_said_so(tmp_path, bad):
    run(tmp_path)
    h.write_offer(won(), root=tmp_path)
    h.take("r1", now=m(7), root=tmp_path)
    with pytest.raises(ValueError, match="cannot be stored"):
        h.keep_words("r1", "an invented word" + chr(bad), root=tmp_path)
    assert not [p for p in offers(tmp_path).iterdir() if "words" in p.name]
