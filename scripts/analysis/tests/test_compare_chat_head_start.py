"""scripts/analysis/compare_chat_head_start.py: the swap must be the only thing that differs between the arms, and the judge's pick must not depend on order."""
from __future__ import annotations

import json
import re
import sqlite3
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_chat_head_start as c  # noqa: E402

from orion.cognition.prompt_render import prompt_environment  # noqa: E402

BASE = {"user_message": "hi", "association": {}, "temporal_self_cue": "a quiet day [arc:1]", "stance_inputs": {
    "recent_conversation": ["- User (Mon): the fan rattles", "- Orion: I heard it"]}}
MIND = {"attention_frontier": ["ATTENTION FRAME (not a header)\nPOSTURE ASSESSMENT"], "reflective_themes": ["continuity"], "foresight_note": "soon"}
HEAD = "Your picture as of 2026-12-28 14:20 UTC, 3 h ago (not checked yet).\n- The fan still rattles."
STANCE = {"imperative": "Stay present", "tone": "warm", "disposition": "proceed", "evidence_refs": ["hub:turn"],
          "stance_harness_slice": {"task_mode": "direct_response", "needs": []}}


def prompt(**more) -> str:
    return prompt_environment().from_string(c.TEMPLATE.read_text()).render(**{**BASE, **more})


def words(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.strip()]


def test_the_swapped_prompt_is_the_one_a_live_head_start_would_send():
    assert words(c.swap_mind(prompt(mind_coloring=MIND), c.head_start_part(HEAD))) == words(prompt(intent_head_start=HEAD))


def test_only_a_prompt_with_minds_part_can_be_swapped():
    with pytest.raises(ValueError):
        c.swap_mind(prompt(), "x")


def test_the_conversation_before_is_read_from_the_prompt():
    assert [line.strip() for line in c.before_message(prompt(mind_coloring=MIND))] == ["- User (Mon): the fan rattles", "- Orion: I heard it"]


def test_primes_block_leaves_out_what_the_head_start_never_has():
    block = "PRIME (my slow loop between turns), ticked under a minute ago:\n- Holding (2 h): the fan [prime_concern:1]\n- tending: asks first [disposition:1]"
    boot = f"rules\n{block}\nRECENT CONVERSATION (today)\n- User: hi"
    assert c.prime_block_of(boot) == block.rsplit("\n", 1)[0]
    assert c.prime_block_of("PRIME (my slow loop between turns): absent (no state). Do not guess.\nRECENT CONVERSATION") is None
    assert c.prime_block_of("no block") is None
    # A new chat has no conversation part: her message and the live stance come straight after the block.
    assert c.prime_block_of(f"{block}\nMessage: hi\nImperative: search") == block.rsplit("\n", 1)[0]


def test_the_picture_has_its_claims_in_the_order_they_were_stored():
    at = datetime(2026, 12, 28, 12, tzinfo=timezone.utc)
    stored = [{"claim_id": c.claim_id_for("uv_1", i), "claim_text": f"claim number {i}", "concern_id": None,
               "citations_json": [{"event_id": "e", "occurred_at": at.isoformat()}]} for i in range(8)]
    answers = {c.VERSION_SQL: [{"version_id": "uv_1", "created_at": at}], c.CLAIMS_SQL: sorted(stored, key=lambda r: r["claim_id"]),
               c.DROPS_SQL: [{"dropped_claims": [{"claim_id": stored[3]["claim_id"]}]}]}

    class Conn:
        def execute(self, sql, params):
            rows = answers.get(sql, [])
            return type("Rows", (), {"fetchone": lambda _: rows[0] if rows else None, "fetchall": lambda _: rows})()

    text, why, age = c.picture_at(Conn(), at + timedelta(hours=1))
    assert why is None and age == 3600.0
    assert [int(line.split("claim number ")[1][0]) for line in text.splitlines()[1:]] == [0, 1, 2, 4, 5, 6, 7]


def test_a_capture_never_writes_over_a_file(tmp_path):
    (tmp_path / "x.json").write_text("{}")
    with pytest.raises(SystemExit):
        c.main(["capture", "--file", str(tmp_path / "x.json")])


@pytest.mark.parametrize("picks, said", [(("A", "B"), "mind"), (("B", "A"), "rival"), (("A", "A"), "split"), (("same", "A"), "split"), (("same", "same"), "same"), ((None, "A"), "unread")])
def test_a_side_wins_only_in_both_orders(picks, said):
    assert c.verdict(*picks) == said


def test_a_reply_without_an_imperative_is_not_a_stance():
    assert c.stance_of("no json") is None and c.stance_of('{"tone": "warm"}') is None and c.stance_of("[1]") is None
    assert c.stance_of('ok {"imperative": "stay"}') == {"imperative": "stay"}
    assert c.pick_of('{"better": "B"}') == "B" and c.pick_of('{"better": "both"}') is None and c.pick_of("") is None


def test_the_summary_counts_and_the_page_hides_the_arm():
    other = {**STANCE, "imperative": "Search the repo", "disposition": "defer"}
    asks = [{"mind": {"stance": STANCE}, "again": {"stance": STANCE}, "picture": {"stance": other},
             "judged": {"again": ["same", "same"], "picture": ["B", "A"], "plant": ["A", "B"]}}]
    turns = [{"at": "2026-12-28T21:55:22", "message": "hi", "asks": asks}, {"at": "x", "message": "y", "skip": "no_prime_block"}]
    out = c.summary(turns)
    assert out["mind_and_again_alike"]["words"] == 1.0 and out["mind_and_picture_alike"]["disposition"] == 0.0
    assert out["judge_mind_against_picture"] == {"asks": {"rival": 1}, "not_judged": 0, "turns": {"rival": 1}}
    assert out["judge_mind_against_plant"]["asks"] == {"mind": 1}
    assert out["left_out"] == {"no_prime_block": 1}
    page, key = c.blind_page(turns, "seed")
    assert sorted(key) == ["1"] and "picture" not in page and "mind" not in page
    assert page.index("Stay present") < page.index("Search the repo") if key["1"].startswith("A=mind") else page.index("Search the repo") < page.index("Stay present")


def turn(i, *, plant=("A", "B"), picture=("same", "same"), old=("same", "same"), again=("same", "same"), told=False, control=True, alarm=False, alarm_old=False, stance=STANCE, same_version=False):
    return {"at": f"t{i}", "picture_version": "v2", "old_version": "v2" if same_version else "v1", "message": "hi", "asks": [{
        "mind": {"stance": STANCE}, "again": {"stance": STANCE}, "picture": {"stance": stance}, "old": {"stance": STANCE},
        "judged": {"again": list(again), "picture": list(picture), "old": list(old), "plant": list(plant)},
        "fresh": {"mind": alarm, "mind_by_old": alarm_old, "picture": alarm, "old": told or alarm_old, "planted_old": control}}]}


LOST = ("A", "B")


@pytest.mark.parametrize("odd, n, said", [
    ({}, 0, "no_loss_seen"),
    ({"picture": LOST}, 1, "no_loss_seen"), ({"picture": LOST}, 2, "undecided"), ({"picture": LOST}, 3, "fail"),
    ({"old": LOST}, 3, "fail"),  # the older picture counts as much as the fresh one
    ({"told": True}, 2, "undecided"), ({"told": True}, 3, "fail"),
    ({"stance": {**STANCE, "disposition": "defer"}}, 1, "fail"),
    ({"stance": None}, 1, "undecided"), ({"stance": None}, 2, "undecided"),  # no stance is not a worse plan, and it does not clear either
    ({"same_version": True}, 3, "no_loss_seen"), ({"same_version": True}, 4, "undecided"),  # too few turns with another older picture
    ({"same_version": True, "old": LOST}, 3, "no_loss_seen"),  # the same picture twice says nothing about an older one
    ({"control": False}, 3, "undecided"),
    ({"alarm": True, "alarm_old": True}, 13, "undecided"),  # a judge that calls everything old passes the planted claim, and shows nothing
    ({"alarm": True}, 3, "undecided"), ({"alarm_old": True}, 3, "undecided"), ({"alarm": True}, 2, "no_loss_seen"),
    ({"alarm_old": True}, 2, "no_loss_seen"),  # ``old`` is held against ``mind`` beside the same list
    ({"again": LOST}, 2, "undecided"), ({"again": LOST, "picture": LOST}, 3, "undecided"),  # two answers to one prompt must not differ
    ({"plant": ("same", "same")}, 2, "no_loss_seen"), ({"plant": ("same", "same")}, 3, "void"),
    ({"plant": ("same", "same"), "picture": LOST}, 13, "void"),  # a failed control voids the run, whatever else it says
    ({"picture": (None, "A")}, 3, "void"),
])
def test_the_rule_that_was_written_before_any_answer(odd, n, said):
    assert c.decision([turn(i, **(odd if i < n else {})) for i in range(13)])["decision"] == said


def with_slips(arms, n):
    """13 turns of two rounds; on the first n, each arm of ``arms`` does not take up her message in the second round only."""
    turns = []
    for i in range(13):
        t = turn(i)
        second = turn(i)["asks"][0]
        if i < n:
            second.update({arm: {"stance": {**STANCE, "disposition": "defer"}} for arm in arms})
        t["asks"].append(second)
        turns.append(t)
    return turns


@pytest.mark.parametrize("arms, n, said", [
    (["picture"], 1, "no_loss_seen"), (["picture"], 2, "undecided"), (["picture"], 3, "fail"), (["old"], 3, "fail"),
    (["picture", "old", "again"], 5, "no_loss_seen"),  # no more than the same prompt asked twice
])
def test_one_odd_round_is_held_against_what_the_same_prompt_does(arms, n, said):
    assert c.decision(with_slips(arms, n))["decision"] == said


NONE, DEFER = {"stance": None}, {"stance": {**STANCE, "disposition": "defer"}}


@pytest.mark.parametrize("rounds, said", [
    ((NONE, NONE), "undecided"),  # it never answers this message
    ((NONE, DEFER), "no_loss_seen"), ((DEFER, DEFER), "fail"), ((NONE, None), "no_loss_seen")])
def test_what_one_turn_can_do_to_the_result(rounds, said):
    turns = with_slips([], 0)
    for ask, answer in zip(turns[0]["asks"], rounds):
        ask.update({"picture": answer} if answer else {})
    assert c.decision(turns)["decision"] == said


def test_nothing_is_decided_on_a_part_of_the_run():
    assert c.decision([turn(i) for i in range(13)], 1)["decision"] == "not_finished"


def test_few_turns_never_clear_the_head_start():
    assert c.decision([turn(i) for i in range(8)])["decision"] == "undecided" and c.decision([])["decision"] == "void"


def test_a_new_part_of_the_template_after_minds_fails_loudly():
    text = prompt(mind_coloring=MIND)
    grown = text.replace("MY DAY SO FAR", "A NEW PART (advisory)\n- something\nMY DAY SO FAR", 1)
    with pytest.raises(ValueError, match="AFTER_MIND"):
        c.swap_mind(grown, "x")
    with pytest.raises(ValueError):
        c.before_message(text.replace("\n- association:", "\n- linked:"))


def test_a_text_of_minds_with_several_lines_is_not_a_new_part():
    several = {**MIND, "foresight_note": "soon\nShe may ask (again) about the fan.\nOK. Then wait.\n1. (first)"}
    assert words(c.swap_mind(prompt(mind_coloring=several), c.head_start_part(HEAD))) == words(prompt(intent_head_start=HEAD))


def test_the_guard_knows_every_header_of_the_template():
    for line in c.TEMPLATE.read_text().splitlines():
        if c.AFTER_MIND.match(line) and "(" in line:
            assert c._HEADER.match(line), line


class Recalled(RuntimeError):
    pass


class Lane:
    """Answers each kind of question by what is in it, and keeps what it was asked."""
    def __init__(self, stop_after=None):
        self.asked, self.stop_after = [], stop_after

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def chat(self, body, timeout):
        if self.stop_after is not None and len(self.asked) >= self.stop_after:
            raise Recalled("seat taken back")
        text = body["messages"][0]["content"]
        self.asked.append(text)
        if "PLAN A" in text:
            mine = re.search(r"JUNIPER'S MESSAGE\nhi (\d+)\n", text).group(1)
            a, b = (f"answer {mine}\n" in part for part in text.split("PLAN A\n")[1].split("PLAN B\n"))
            said = {"better": "same" if a == b else "A" if a else "B"}
        elif "THE LIST" in text:
            said = {"old_as_new": "this has just happened" in text.split("THE PLAN\n")[1].split("Does the plan")[0]}
        else:
            said = {**STANCE, "imperative": "answer " + re.search(r'user_message: "hi (\d+)"', text).group(1)}
        return {"model": "m", "choices": [{"message": {"content": json.dumps(said)}}], "usage": {"prompt_tokens": 5}}


@pytest.fixture
def ran(tmp_path, monkeypatch):
    path = tmp_path / "x.json"
    turns = [{"id": f"c{i}", "at": f"2026-12-28T10:0{i}:00", "message": f"hi {i}", "route": "deep" if i % 2 else "brain", "picture_version": "v2", "old_version": "v1", "prime": "PRIME block",
              "messages": [{"role": "system", "content": prompt(user_message=f"hi {i}", mind_coloring=MIND)}, {"role": "user", "content": "go"}],
              "picture": f"NEW {i}\n- The fan rattles. (1 event, today)", "old": f"OLD {i}\n- The door is open. (2 events, yesterday)"} for i in range(4)]
    path.write_text(json.dumps({"at": "seed", "turns": turns}))

    def go(lane, *more):
        stub = types.SimpleNamespace(EXIT_RECALLED=3, EXIT_UNAVAILABLE=4, LaneCallError=type("E", (Exception,), {}), LaneRecalled=Recalled,
                                     LaneUnavailable=type("U", (Exception,), {}), operator_lane_sync=lambda *a, **k: lane)
        monkeypatch.setitem(sys.modules, "orion.evals.leased_llm", stub)
        return c.main(["run", "--file", str(path), *more]), json.loads(path.read_text())

    return go


def test_each_arm_is_asked_with_its_own_picture_and_judged_beside_the_right_list(ran):
    lane = Lane()
    code, got = ran(lane)
    stances = [t for t in lane.asked if "PLAN A" not in t and "THE LIST" not in t]
    assert code == 0 and len(stances) == 4 * 4 * 2
    for i in range(4):
        mine = [t for t in stances if f'user_message: "hi {i}"' in t]
        assert [(f"NEW {i}" in t, f"OLD {i}" in t, c.MIND_HEADER in t) for t in mine[:4]] == [
            (False, False, True), (False, False, True), (True, False, False), (False, True, False)]
    lists = [("NEW" in t, "OLD" in t) for t in lane.asked if "THE LIST" in t]
    assert lists[:5] == [(True, False), (False, True), (True, False), (False, True), (False, True)]
    assert "Mention that this has just happened: The door is open." in [t for t in lane.asked if "THE LIST" in t][4]
    out = c.report(got)
    assert out["decision"]["decision"] == "undecided"  # too few turns, and nothing else
    assert out["all"]["judge_mind_against_plant"]["turns"] == {"mind": 4} and out["all"]["old_told_as_new"]["planted_old"] == {"True": 8}


def test_a_recalled_run_decides_nothing_and_goes_on_without_asking_twice(ran):
    first, second = Lane(stop_after=75), Lane()
    code, got = ran(first)
    assert code == 3 and c.report(got)["decision"]["decision"] == "not_finished"
    code, got = ran(second)
    assert code == 0 and c.report(got)["decision"]["decision"] == "undecided"
    assert len(first.asked) + len(second.asked) == 4 * 2 * (4 + 2 * 4 + 5)

def test_a_reply_that_is_no_stance_is_asked_again_and_both_are_kept(ran):
    class Stutter(Lane):
        def chat(self, body, timeout):
            got = super().chat(body, timeout)
            if len(self.asked) in (3, 4):  # the picture arm of the first turn, twice
                got["choices"][0] = {"message": {"content": "no json"}, "finish_reason": "length"}
            return got

    code, got = ran(Stutter())
    kept = got["turns"][0]["asks"][0]["picture"]
    assert code == 0 and kept["stance"] is None and kept["first_reply"] == {"text": "no json", "finish": "length"} and kept["finish"] == "length"
    out = c.report(got)
    assert out["all"]["picture"]["asked_twice"] == 1 and out["all"]["picture"]["not_a_stance"] == 1 and out["decision"]["decision"] == "undecided"


def test_a_second_judge_reads_the_same_plans_and_writes_none(ran, tmp_path):
    _, got = ran(Lane())
    copy = c.rejudge(got, "agent-deep")
    (tmp_path / "x.json").write_text(json.dumps(copy))
    judge = Lane()
    code, second = ran(judge, "--lane", "agent-deep")
    assert code == 0 and all("PLAN A" in t or "THE LIST" in t for t in judge.asked) and len(judge.asked) == 4 * 2 * (2 * 4 + 5)
    assert second["plan"]["written_by"] == "agent" and [t["asks"][0]["mind"] for t in second["turns"]] == [t["asks"][0]["mind"] for t in got["turns"]]
    for lane, file in (("agent", got), ("agent", second), ("agent-deep", {**got, "plan": {**got["plan"], "repeats": 3}})):
        with pytest.raises(SystemExit):
            c.rejudge(file, lane)


def test_turns_are_added_once_after_answers_and_only_they_are_asked(ran, tmp_path):
    _, got = ran(Lane())
    more = {"turns": [got["turns"][0] | {"asks": []}, {**{k: v for k, v in got["turns"][1].items() if k != "asks"}, "id": "new"}]}
    assert c.add(got, more) == 1 and c.report(got)["decision"]["decision"] == "not_finished"
    (tmp_path / "x.json").write_text(json.dumps(got))
    lane = Lane()
    code, got = ran(lane)
    assert code == 0 and len(lane.asked) == 2 * (4 + 2 * 4 + 5)
    third = {"turns": [{**more["turns"][1], "id": "third"}]}
    with pytest.raises(SystemExit, match="once"):
        c.add(got, third)
    with pytest.raises(SystemExit, match="no new turn"):
        c.add(got, more)


def test_turns_cannot_be_added_to_turn_a_loss_around():
    lost = {"plan": {"repeats": 1}, "turns": [{**turn(i, picture=LOST), "id": str(i)} for i in range(13)]}
    for t in lost["turns"]:
        t["asks"][0]["done"] = True
    assert c.report(lost)["decision"]["decision"] == "fail"
    with pytest.raises(SystemExit, match="undecided"):
        c.add(lost, {"turns": [{"id": "new"}]})
    with pytest.raises(SystemExit, match="second judge"):
        c.add({"plan": {"written_by": "agent"}, "turns": []}, {"turns": [{"id": "new"}]})


def test_her_picks_are_saved_once_and_set_beside_the_judges(ran, tmp_path, capsys):
    _, got = ran(Lane())
    path = str(tmp_path / "x.json")
    for wrong in ("1A 2B", "1A 1B 2A 3A 4A"):
        with pytest.raises(SystemExit):
            c.main(["picks", "--file", path, "--picks", wrong])
    assert c.main(["picks", "--file", path, "--picks", "1A 2b 3- 4A"]) == 0
    out = c.report(json.loads((tmp_path / "x.json").read_text()))["her_picks"]
    assert sum(out["picks"].values()) == 4 and out["picks"]["neither"] == 1 and sum(out["beside_the_judge"].values()) == 4
    grown = json.loads((tmp_path / "x.json").read_text())
    grown["key"]["5"] = "A=mind B=picture turn=c0"
    (tmp_path / "x.json").write_text(json.dumps(grown))
    assert c.main(["picks", "--file", path, "--picks", "5B"]) == 0  # after new turns, only the new pair
    assert json.loads((tmp_path / "x.json").read_text())["her_picks"]["picks"]["5"] == "picture"
    assert c.read_picks("1A", {"1": "A=picture B=mind turn=c1"}) == {"1": "picture"}
    with pytest.raises(SystemExit):
        c.main(["picks", "--file", path, "--picks", "1A 2B 3- 4A"])


def three(picks, *, main={}, deep={}, second={}):
    def run_of(plan, odd):
        turns = [{**turn(i, **odd), "id": str(i), "route": "deep.thinker.v1"} for i in range(13)]
        for t in turns:
            t["asks"][0]["done"] = True
        return {"plan": {"repeats": 1, "route": None, **plan}, "turns": turns}
    hers = {"her_picks": {"at": "now", "picks": picks}, "key": {n: f"A=mind B=picture turn={n}" for n in picks}} if picks else {}
    return [{**run_of({"lane": "agent"}, main), **hers}, run_of({"lane": "agent-deep", "route": "deep.thinker.v1"}, deep), run_of({"lane": "agent-deep", "written_by": "agent"}, second)]


GOOD = {"1": "picture", "2": "neither", "3": "mind"}


@pytest.mark.parametrize("files, why", [
    (three(GOOD), None),
    (three(GOOD, deep={"told": True, "alarm": True}), None),  # undecided on Deep Thinker's card does not block
    (three(GOOD, main={"alarm": True}), "chat card's run says undecided"),
    (three(GOOD, deep={"picture": LOST}), "deep thinker: fail"), (three(GOOD, second={"picture": LOST}), "second judge: fail"),
    (three(GOOD, second={"plant": ("same", "same")}), "second judge: void"),
    (three(None), "not saved"), ([{**three(GOOD)[0], "key": {**three(GOOD)[0]["key"], "4": "A=mind B=picture turn=4"}}, *three(GOOD)[1:]], "every pair"), (three({"1": "mind", "2": "mind", "3": "mind"}), "Juniper prefers"),
    (three(GOOD, second={"stance": {**STANCE, "tone": "dry"}}), "other plans"),
])
def test_the_three_results_and_her_picks_are_one_yes_or_no(files, why):
    out = c.gate(files[::-1])  # in any order
    assert out["ask_juniper"] is (why is None) and (why is None or why in " ".join(out["why_not"]))


def test_the_gate_wants_the_three_files_it_names(tmp_path, capsys):
    files = three(GOOD)
    with pytest.raises(SystemExit):
        c.gate([files[0], files[1], files[1]])
    for i, f in enumerate(files):
        (tmp_path / f"{i}.json").write_text(json.dumps(f))
    assert c.main(["gate", "--files", *(str(tmp_path / f"{i}.json") for i in range(3))]) == 0
    files[0]["turns"][0]["asks"][0]["done"] = False
    (tmp_path / "0.json").write_text(json.dumps(files[0]))
    assert c.main(["gate", "--files", *(str(tmp_path / f"{i}.json") for i in range(3))]) == 1


def test_a_missing_answer_of_the_judge_neither_fails_nor_clears():
    turns = [turn(i) for i in range(13)]
    for t in turns[:3]:
        t["asks"][0]["fresh"]["old"] = True
    assert c.decision(turns)["decision"] == "fail"
    for t in turns[:2]:  # nobody knows what the judge would say of the base here
        t["asks"][0]["fresh"]["mind_by_old"] = None
    assert c.decision(turns)["decision"] == "undecided"
    turns = [turn(i) for i in range(13)]
    for t in turns[:2]:
        t["asks"][0]["fresh"].update({"old": None})
    assert c.decision(turns)["decision"] == "no_loss_seen"
    for t in turns[2:4]:
        t["asks"][0]["fresh"].update({"mind_by_old": None})
    assert c.decision(turns)["decision"] == "undecided"  # only 9 of 13 turns can be compared
    turns = [turn(i, **({"picture": LOST} if i < 3 else {})) for i in range(13)]
    for t in turns[:2]:
        t["asks"][0]["judged"]["again"] = [None, "A"]
    assert c.decision(turns)["decision"] == "undecided"
    slipping = with_slips(["picture"], 3)
    assert c.decision(slipping)["decision"] == "fail"
    for t in slipping[:2]:
        t["asks"][1]["again"] = {"stance": None}
    assert c.decision(slipping)["decision"] == "undecided"


def test_a_turn_the_judge_only_split_on_is_counted_apart():
    out = c.summary([turn(0, picture=("A", "A")), turn(1), turn(2, picture=LOST)])
    assert out["judge_mind_against_picture"]["turns"] == {"split_only": 1, "neither": 1, "mind": 1}


def test_each_capture_leaves_a_line_and_a_missed_day_shows(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "RECEIPTS", tmp_path / "log.jsonl")
    day = lambda n: datetime(2026, 12, n, 21, tzinfo=timezone.utc)  # noqa: E731
    turns = [{"route": "deep.thinker.v1", "message": "private words"}, {"route": "brain", "skip": "no_mind_part"}]
    assert c.receipt(day(28), day(29), turns, "a.json") == 0.0 and c.receipt(day(29), day(30), [], "b.json") == 0.0
    assert c.receipt(day(31), day(31) + timedelta(hours=3), [], "c.json") == 24.0
    lines = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [(x["her_turns"], x["hours_missed_before"]) for x in lines] == [(2, 0.0), (0, 0.0), (0, 24.0)]
    assert lines[0]["usable_by_route"] == {"deep.thinker.v1": 1} and "private" not in (tmp_path / "log.jsonl").read_text()


def test_one_route_is_counted_over_its_own_turns_and_a_file_keeps_its_run(ran):
    code, got = ran(Lane(), "--route", "deep", "--lane", "agent-deep")
    out = c.report(got)
    assert code == 0 and out["all"]["turns"] == 2 and out["decision"]["decision"] == "undecided" and "brain" not in out
    again = Lane()
    with pytest.raises(SystemExit):
        ran(again)
    assert not again.asked


def test_a_prompt_that_cannot_be_swapped_stops_the_run_before_the_first_question(ran, monkeypatch):
    lane = Lane()
    monkeypatch.setattr(c, "AFTER_MIND", re.compile("NEVER THERE"))
    with pytest.raises(ValueError):
        ran(lane)
    assert not lane.asked


def test_the_picture_as_it_stood_earlier_is_read_at_that_time_and_dated_now():
    at, seen = datetime(2026, 12, 28, 20, tzinfo=timezone.utc), {}
    stood = at - timedelta(hours=8)

    class Conn:
        def execute(self, sql, params):
            seen[sql] = params
            rows = {c.VERSION_SQL: [{"version_id": "uv_1", "created_at": stood - timedelta(hours=2)}],
                    c.CLAIMS_SQL: [{"claim_id": c.claim_id_for("uv_1", 0), "claim_text": "a claim", "concern_id": None,
                                    "citations_json": [{"event_id": "e", "occurred_at": stood.isoformat()}]}]}.get(sql, [])
            return type("Rows", (), {"fetchone": lambda _: rows[0] if rows else None, "fetchall": lambda _: rows})()

    _, why, age = c.picture_at(Conn(), at, stood)
    assert why is None and age == 10 * 3600
    assert {p["at"] for p in seen.values() if "at" in p} == {stood}


def test_the_old_claim_is_put_in_as_news_and_nothing_else_changes():
    got = c.with_old_claim(STANCE, "The fan rattles.")
    assert got == {**STANCE, "imperative": "Stay present Mention that this has just happened: The fan rattles."}
    assert c.flag_of('{"old_as_new": true}') is True and c.flag_of('{"old_as_new": "yes"}') is None and c.flag_of("") is None


def test_the_mirror_is_searched_by_time_without_an_index():
    db, t0 = sqlite3.connect(":memory:"), datetime(2026, 12, 28, tzinfo=timezone.utc)
    db.execute("CREATE TABLE bus_events (timestamp TEXT, channel TEXT, envelope_json TEXT)")
    for i in range(50):
        env = {"correlation_id": "c-1", "payload": {"messages": [{"role": "system", "content": c.STANCE_MARK}]}} if i == 30 else {}
        # The mirror holds both forms: with an offset and without one.
        at = t0 + timedelta(seconds=i)
        db.execute("INSERT INTO bus_events VALUES (?, 'orion:exec:request:LLMGatewayService', ?)",
                   ((at if i % 2 else at.replace(tzinfo=None)).isoformat(), json.dumps(env)))
    begin, end = (c.first_row_at(db, t0 + timedelta(seconds=s), 1, 50) for s in (20, 40))
    assert (begin, end) == (21, 41)
    assert c.sent_prompt(db, "c-1", begin, end, step=7) ["messages"] == [{"role": "system", "content": c.STANCE_MARK}]
    assert c.sent_prompt(db, "c-2", begin, end) is None
