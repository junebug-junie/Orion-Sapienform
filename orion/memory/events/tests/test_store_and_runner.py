"""The rules of the test itself: private files, locked stories, which model may do what, and the stop rule."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from orion.evals.leased_llm import LaneCallError, LaneRecalled
from orion.memory.events import build as build_mod
from orion.memory.events import runner
from orion.memory.events import store as store_mod
from orion.memory.events.store import DEFAULT_ROOT, GoldStore, InputStore, Refused, StoryPlan, kind_problem, lock, lock_problems, private_root
from orion.memory.events.tests.stories import DRAFTER, FERRY, GOLD, KIND_OF, MODEL, STORIES, Recorded, answer, d, ev, graph, link
from orion.memory.events.tests.stories_on_disk import add_held_out, clone, for_tuning, ready, stores
from orion.schemas.memory_event import EventGraphV1

REPO = Path(__file__).resolve().parents[4]
SEAT = {"lane": "agent", "role": "agent", "profile": runner.BUILDER_PROFILE}
BAD = {"ferry": answer(none=["d1", "d2", "d3"])}   # misses the only stated cause


@pytest.fixture
def builder(monkeypatch):
    """Stands in for the prompt and check files, so a test can say "the builder changed"."""
    def use(version: str) -> None:
        monkeypatch.setattr(runner, "builder_sha", lambda: version)
    use("v1")
    return use


def judge_all(inputs, gold, run_id):
    gold.add_judgements({item.key: False for _, item in runner.to_judge(inputs, gold, run_id)})
    return runner.settle(inputs, gold, run_id)


# --- private files -----------------------------------------------------------------------------------------------


def test_everything_written_is_readable_by_the_owner_only(tmp_path, builder):
    old = os.umask(0)
    try:
        inputs, gold = ready(tmp_path / "gold")
        runner.run(inputs, gold, "held_out", Recorded())
        gold.add_judgements({"k": True})
    finally:
        os.umask(old)
    assert stat.S_IMODE((tmp_path / "gold").stat().st_mode) == 0o700
    paths = list((tmp_path / "gold").rglob("*"))
    assert len(paths) > 40 and (tmp_path / "gold" / "ledger.jsonl") in paths
    for p in paths:
        assert stat.S_IMODE(p.stat().st_mode) == (0o700 if p.is_dir() else 0o600), p


def test_a_folder_inside_a_git_checkout_is_refused(tmp_path):
    (tmp_path / "repo").mkdir()
    (tmp_path / "repo" / ".git").write_text("gitdir: elsewhere")   # a linked worktree has a .git FILE
    (tmp_path / "link").symlink_to(tmp_path / "repo")
    for path in (tmp_path / "repo" / "deep" / "gold", tmp_path / "link" / "gold", REPO / "gold"):
        with pytest.raises(Refused, match="git checkout"):
            private_root(path)
        assert not path.exists()
    assert DEFAULT_ROOT == Path.home() / ".orion" / "event-graph-gold"


def test_a_story_id_cannot_leave_the_folder(tmp_path):
    inputs, _ = stores(tmp_path)
    for bad in ("../gold/ferry", "/etc/passwd", "a/b", "", "a.b"):
        with pytest.raises(ValueError):
            inputs.path(bad)


def test_nothing_from_the_right_answers_reaches_the_builder(tmp_path, builder):
    inputs, gold = stores(tmp_path)
    secret = "zzgoldzz"
    marked = {i: g.model_copy(update={"events": [e.model_copy(update={"title": f"{secret} {e.title}"}) for e in g.events]})
              for i, g in GOLD.items()}
    ready(tmp_path, locked=False)
    for story_id in STORIES:
        gold.save_gold(story_id, marked[story_id], right=True)
        gold._save("drafts", story_id, gold.draft(story_id).model_copy(update={"graph": marked[story_id]}))
    lock(inputs, gold)
    model = Recorded()
    runner.run(inputs, gold, "held_out", model)
    assert len(model.prompts) >= 24
    hidden = {secret, "held_out", "held-out", *KIND_OF.values(), *(e.event_id for g in GOLD.values() for e in g.events)}
    for prompt in model.prompts:
        assert not [h for h in hidden if h in prompt]
    # And the builder's store cannot open one: a corrected graph is not a story.
    (tmp_path / "inputs" / "sneaky.json").write_text((tmp_path / "gold" / "ferry.json").read_text())
    with pytest.raises(ValueError):
        inputs.load("sneaky")


# --- drafts --------------------------------------------------------------------------------------------------------


def chosen(tmp_path, **plan):
    inputs, gold = stores(tmp_path)
    inputs.save(FERRY)
    gold.save_plan(StoryPlan(story_id="ferry", part="held_out", kind="cause_stated", **plan))
    return inputs, gold


@pytest.mark.parametrize("model", [MODEL, "/models/gguf/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf", ""])
def test_the_builders_own_model_or_a_nameless_one_may_not_draft(tmp_path, model):
    inputs, gold = chosen(tmp_path)
    with pytest.raises(runner.WrongModel):
        runner.draft_story(inputs, gold, "ferry", Recorded(model=model))
    assert gold.draft("ferry") is None


def test_a_draft_is_asked_for_once_and_says_who_made_it(tmp_path):
    inputs, gold = chosen(tmp_path)
    model = Recorded(model=DRAFTER)
    assert runner.draft_story(inputs, gold, "ferry", model) == "built"
    assert gold.draft("ferry").model == DRAFTER and model.asked["ferry"] == 1
    assert runner.draft_waiting(gold) == ([], [])


def test_a_failed_draft_leaves_nothing_behind(tmp_path):
    inputs, gold = chosen(tmp_path)
    assert runner.draft_story(inputs, gold, "ferry", Recorded({"ferry": "no"}, model=DRAFTER)) == "failed"
    assert gold.draft("ferry") is None


def test_her_own_grouping_comes_before_any_draft(tmp_path):
    inputs, gold = chosen(tmp_path, group_first=True)
    assert runner.draft_waiting(gold) == ([], ["ferry"])
    model = Recorded(model=DRAFTER)
    with pytest.raises(Refused, match="by hand"):
        runner.draft_story(inputs, gold, "ferry", model)
    assert model.prompts == []                                     # not even made
    gold.save_blank("ferry", {x.ref: "A" for x in FERRY.details})
    with pytest.raises(Refused):
        gold.save_blank("ferry", {x.ref: None for x in FERRY.details})   # the first look is the first look
    assert runner.draft_waiting(gold) == (["ferry"], [])
    assert runner.draft_story(inputs, gold, "ferry", model) == "built"


def test_it_cannot_become_a_first_grouping_after_a_draft_exists(tmp_path):
    inputs, gold = chosen(tmp_path)
    runner.draft_story(inputs, gold, "ferry", Recorded(model=DRAFTER))
    with pytest.raises(Refused, match="too late"):
        gold.save_plan(StoryPlan(story_id="ferry", part="held_out", group_first=True))
    with pytest.raises(Refused):
        gold.save_blank("ferry", {})


# --- locking --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("part", ["held_out", "tuning"])
def test_the_builder_does_not_run_at_all_before_the_stories_are_locked(tmp_path, builder, part):
    inputs, gold = ready(tmp_path, locked=False)
    model = Recorded()
    with pytest.raises(Refused, match="not locked"):
        runner.run(inputs, gold, part, model)
    assert model.prompts == []


def test_locking_needs_every_story_right_every_kind_and_two_first_groupings(tmp_path):
    inputs, gold = ready(tmp_path, locked=False)
    assert lock_problems(inputs, gold) == []
    gold.save_gold("ferry", GOLD["ferry"], right=False)
    assert "ferry: you have not marked it right yet." in lock_problems(inputs, gold)
    gold.save_gold("ferry", EventGraphV1(not_in_event=[d("missed")]), right=True)
    problems = " ".join(lock_problems(inputs, gold))
    assert "some of its details" in problems and "no cause in Juniper's own words" in problems
    gold.save_plan(StoryPlan(story_id="ferry", part="held_out", kind="no_event"))
    assert "The held-out stories must be one of each of the six kinds." in lock_problems(inputs, gold)
    gold.save_plan(StoryPlan(story_id="punctures", part="held_out", kind="two_similar"))
    assert any("grouped by hand first" in p for p in lock_problems(inputs, gold))
    (tmp_path / "blank" / "saturday.json").unlink()
    assert "saturday: your first grouping is missing." in lock_problems(inputs, gold)
    gold.save_plan(StoryPlan(story_id="ferry", part="tuning"))
    assert {"6 stories must be held out. There are 5.", "4 stories must be for tuning. There are 5."} <= set(lock_problems(inputs, gold))
    with pytest.raises(Refused):
        lock(inputs, gold)


def test_the_same_chat_may_not_be_in_two_stories(tmp_path):
    inputs, gold = ready(tmp_path, locked=False)
    inputs.save(FERRY.model_copy(update={"story_id": "ferry-tuning"}))
    assert "The same conversation is in two stories." in lock_problems(inputs, gold)


@pytest.mark.parametrize("name, kind", KIND_OF.items())
def test_a_kind_is_counted_from_her_graph(name, kind):
    assert kind_problem(kind, STORIES[name], GOLD[name]) is None
    wrong = {"no_event": "ferry", "cause_tempting": "ferry"}.get(kind, "code")
    assert kind_problem(kind, STORIES[wrong], GOLD[wrong]) is not None


def test_a_locked_story_cannot_be_changed_and_a_change_by_hand_stops_the_test(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    for change in (lambda: gold.save_gold("ferry", GOLD["ferry"], right=True), lambda: gold.remove("ferry"),
                   lambda: gold.save_plan(StoryPlan(story_id="ferry", part="tuning"))):
        with pytest.raises(Refused, match="locked"):
            change()
    for path in (tmp_path / "gold" / "ferry.json", tmp_path / "inputs" / "kiln.json"):
        before = path.read_text()
        path.write_text(before + "\n")
        with pytest.raises(Refused, match="changed after it was locked"):
            runner.run(inputs, gold, "held_out", Recorded())
        path.write_text(before)
    runner.run(inputs, gold, "held_out", Recorded())


def test_the_record_shows_an_edit(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    runner.run(inputs, gold, "held_out", Recorded(BAD))
    path = tmp_path / "ledger.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], *lines[2:]]) + "\n")     # take the start of the failed run out
    with pytest.raises(Refused, match="changed by hand"):
        runner.run(inputs, gold, "held_out", Recorded())


# --- running and the stop rule ------------------------------------------------------------------------------------------


def test_a_right_builder_waits_for_a_person_then_passes_and_is_not_run_again(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    r = runner.run(inputs, gold, "held_out", Recorded())
    assert r["verdict"] == "NEEDS_JUDGEMENT" and runner.waiting_run(gold) == r["run_id"]
    with pytest.raises(Refused, match="waits for your answers"):
        runner.run(inputs, gold, "held_out", Recorded())
    done = judge_all(inputs, gold, r["run_id"])
    assert done["verdict"] == "PASS" and runner.waiting_run(gold) is None
    assert [g["share"] for g in done["her_first_grouping_against_her_corrections"]] == [0.0, 0.0]
    with pytest.raises(Refused, match="already passed"):
        runner.run(inputs, gold, "held_out", Recorded())


def test_the_stop_rule(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    assert runner.run(inputs, gold, "held_out", Recorded(BAD))["verdict"] == "FAIL"
    builder("v2")
    with pytest.raises(Refused, match="six new ones"):
        runner.run(inputs, gold, "held_out", Recorded())
    runner.run(inputs, gold, "tuning", Recorded())                  # tuning is how it gets fixed
    add_held_out(inputs, gold, "-new")
    lock(inputs, gold)
    builder("v1")
    with pytest.raises(Refused, match="Nothing about the builder has changed"):
        runner.run(inputs, gold, "held_out", Recorded())
    builder("v2")
    assert runner.run(inputs, gold, "held_out", Recorded(BAD))["verdict"] == "FAIL"
    builder("v3")
    for part in ("held_out", "tuning"):
        with pytest.raises(Refused, match="failed twice"):
            runner.run(inputs, gold, part, Recorded())
    assert lock_problems(inputs, gold) == ["The builder failed twice, so this design ends here, and no table is created."]


def test_new_held_out_stories_are_really_new(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    with pytest.raises(Refused, match="already locked"):
        lock(inputs, gold)
    runner.run(inputs, gold, "held_out", Recorded(BAD))
    add_held_out(inputs, gold, "-new")
    inputs.save(FERRY.model_copy(update={"story_id": "ferry-new"}))    # the failed story under a new name
    assert "A story uses a conversation from the held-out stories of an earlier test." in lock_problems(inputs, gold)


def test_a_run_the_pool_stopped_carries_on_without_asking_again(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    model, left = Recorded(), [10]

    def recalled(prompt, temperature):
        left[0] -= 1
        if left[0] < 0:
            raise LaneRecalled("owner waits")
        return model(prompt, temperature)
    with pytest.raises(LaneRecalled):
        runner.run(inputs, gold, "held_out", recalled)
    kept = {p.name: p.read_bytes() for p in (tmp_path / "runs").rglob("*.json")}
    assert kept
    builder("v2")
    with pytest.raises(Refused, match="half done"):                    # half a look at the held-out stories is still a look
        runner.run(inputs, gold, "held_out", Recorded())
    builder("v1")
    again = Recorded()
    r = runner.run(inputs, gold, "held_out", again)
    assert r["verdict"] == "NEEDS_JUDGEMENT"
    assert {p.name: p.read_bytes() for p in (tmp_path / "runs").rglob("*.json") if p.name in kept} == kept
    assert sum(e["what"] == "started" for e in gold.ledger()) == 1
    whole = Recorded()
    for s in STORIES.values():
        for _ in range(3):
            runner.build_story(s, whole)
    assert len(again.prompts) < len(whole.prompts)


def test_a_waiting_run_is_not_a_failed_one(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    runner.run(inputs, gold, "held_out", Recorded())
    add_held_out(inputs, gold, "-new")
    assert lock_problems(inputs, gold) == ["Six stories are already locked."]


def test_tuning_with_a_changed_builder_starts_over(tmp_path, builder):
    inputs, gold = ready(tmp_path)

    def recalled(prompt, temperature):
        raise LaneRecalled("owner waits")
    for version, started in (("v1", 1), ("v1", 1), ("v2", 2)):
        builder(version)
        with pytest.raises(LaneRecalled):
            runner.run(inputs, gold, "tuning", recalled)
        assert sum(e["what"] == "started" for e in gold.ledger()) == started


def test_a_tuning_story_can_be_corrected_but_not_taken_out(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    with pytest.raises(Refused, match="tuning"):
        gold.remove("ferry-tuning")
    gold.save_gold("ferry-tuning", GOLD["ferry"], right=False)
    with pytest.raises(Refused, match="not marked right"):
        runner.run(inputs, gold, "tuning", Recorded())


def test_judging_a_changed_story_is_refused(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    r = runner.run(inputs, gold, "held_out", Recorded())
    path = tmp_path / "gold" / "code.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(Refused, match="changed after it was locked"):
        runner.settle(inputs, gold, r["run_id"])


def test_every_raw_answer_is_saved_before_scoring(tmp_path, builder, monkeypatch):
    inputs, gold = ready(tmp_path)

    def broken(*a):
        raise RuntimeError("the scorer broke")
    monkeypatch.setattr(runner, "score_saved", broken)
    with pytest.raises(RuntimeError):
        runner.run(inputs, gold, "held_out", Recorded())
    saved = [json.loads(p.read_text()) for p in (tmp_path / "runs").rglob("*.json")]
    assert len(saved) == 18 and all(c["raw"] and c["models"] == [MODEL] * len(c["raw"]) for s in saved for c in s["conversations"])


def test_the_builder_must_be_the_distillers_model(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    with pytest.raises(runner.WrongModel):
        runner.run(inputs, gold, "held_out", Recorded(model=DRAFTER))


def test_the_ledger_says_what_ran_and_changing_the_prompt_changes_the_builder(tmp_path, monkeypatch):
    from orion.memory.events import build, prompt

    inputs, gold = ready(tmp_path)
    runner.run(inputs, gold, "tuning", Recorded())
    start = next(e for e in gold.ledger() if e["what"] == "started")
    assert (start["prompt_sha"], start["builder_sha"], start["prompt_version"]) == (build.prompt_sha(), build.builder_sha(), prompt.prompt_version())
    assert gold.ledger()[-1]["models"] == [MODEL]
    other = tmp_path / "other.j2"
    other.write_text(prompt.PROMPT_PATH.read_text() + " ")
    monkeypatch.setattr(prompt, "PROMPT_PATH", other)
    assert build.builder_sha() != start["builder_sha"] and build.prompt_sha() != start["prompt_sha"]


def without_answer(where):
    def model(prompt, temperature):
        reply = right(prompt, temperature)
        if where in prompt:
            raise runner.UnreadableReply(runner.CUT_OFF)
        return reply
    right = Recorded()
    return model


@pytest.mark.tuning_first
def test_the_held_out_stories_wait_for_a_clean_tuning_run_of_this_builder(tmp_path, builder):
    inputs, gold = ready(tmp_path)

    def refused():
        with pytest.raises(Refused, match="tuning stories"):
            runner.run(inputs, gold, "held_out", Recorded())
    refused()
    cut = runner.run(inputs, gold, "tuning", without_answer(FERRY.details[0].statement))
    assert cut["answers_cut_off"] == 9 and cut["rows"][0] == {"check": "builds_that_failed", "got": 3, "need": 0, "ok": False}
    refused()
    runner.run(inputs, gold, "tuning", Recorded())
    builder("v2")
    refused()
    builder("v1")
    assert runner.run(inputs, gold, "held_out", Recorded())["verdict"] == "NEEDS_JUDGEMENT"
    assert sum(e["what"] == "started" and e["part"] == "held_out" for e in gold.ledger()) == 1


@pytest.mark.tuning_first
def test_the_second_round_with_every_rule_on(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    runner.run(inputs, gold, "tuning", Recorded())
    assert runner.run(inputs, gold, "held_out", Recorded(BAD))["verdict"] == "FAIL"
    builder("v2")
    add_held_out(inputs, gold, "-new")
    lock(inputs, gold)
    with pytest.raises(Refused, match="tuning stories"):
        runner.run(inputs, gold, "held_out", Recorded())
    runner.run(inputs, gold, "tuning", Recorded())
    r = runner.run(inputs, gold, "held_out", Recorded())
    assert judge_all(inputs, gold, r["run_id"])["verdict"] == "PASS"
    runner.run(inputs, gold, "tuning", Recorded(BAD))                  # a later tuning run does not hide the result
    report = runner.public_report(gold, "held_out")
    assert (report["verdict"], report["held_out_runs_so_far"]) == ("PASS", ["FAIL", "PASS"])
    assert runner.public_report(gold, "tuning")["verdict"] == "FAIL"


def test_a_cut_answer_from_another_model_stops_the_run_and_fails_nobody(tmp_path, builder):
    inputs, gold = ready(tmp_path)

    def cut(**who):
        return Lane({**who, "choices": [{"message": {"content": "{"}, "finish_reason": "length"}]})
    for lane in (cut(model=DRAFTER), cut()):
        with pytest.raises(runner.WrongModel):
            runner.run(inputs, gold, "held_out", runner.leased_ask(lane))
        assert gold.ledger()[-1]["what"] == "started" and len(lane.bodies) == 1
    r = runner.run(inputs, gold, "tuning", runner.leased_ask(cut(model=MODEL)))
    assert r["verdict"] == "FAIL" and r["models"] == [MODEL]           # the builder's own cut answers do count, under its name


def test_the_builders_hash_covers_its_model_and_options():
    from orion.memory.events import build

    text = Path(build.__file__).read_text()
    assert f'BUILDER_MODEL = "{runner.BUILDER_MODEL}"' in text and "CALL_OPTIONS = {" in text
    assert runner.CALL_OPTIONS is build.CALL_OPTIONS


def test_only_the_pinned_model_and_quant_is_the_builder():
    assert runner.is_builder_model(MODEL)
    for other in ("qwen3.8-flash-next-ud-q5_k_xl", "qwen3.8-flash-next", "agent", "", None, DRAFTER):
        assert not runner.is_builder_model(other)
    assert runner.may_draft(DRAFTER) and not runner.may_draft("qwen3.8-flash-next-ud-q5_k_xl")
    pins = re.findall(r'^\s+model_id: "?([^"\s]+)', (REPO / "config" / "llm_profiles.yaml").read_text(), re.M)
    assert runner.BUILDER_MODEL in pins


# --- the model call ----------------------------------------------------------------------------------------------------------


class Lane:
    def __init__(self, reply):
        self.reply, self.bodies = reply, []

    def chat(self, body, timeout_sec):
        self.bodies.append(body)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_the_call_uses_the_distillers_options_and_reads_who_answered():
    lane = Lane({"model": MODEL, "choices": [{"message": {"content": "{}"}}]})
    reply = runner.leased_ask(lane)("hello", 0.7)
    assert (reply.text, reply.model) == ("{}", MODEL)
    (body,) = lane.bodies
    assert body["temperature"] == 0.7 and body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"] == [{"role": "user", "content": "hello"}] and "model" not in body


def test_a_failed_call_never_repeats_what_the_server_said():
    with pytest.raises(LaneCallError) as caught:
        runner.leased_ask(Lane(LaneCallError("http 500 a private sentence", 500, {"error": "a private sentence"})))("p", 0.2)
    assert "private" not in str(caught.value) and caught.value.__cause__ is None
    with pytest.raises(runner.UnreadableReply):
        runner.leased_ask(Lane(LaneCallError("http 502", 502, {"error": {"code": "structured_output_failed"}})))("p", 0.2)


def test_an_answer_cut_at_the_token_limit_is_named_as_one():
    whole = {"model": MODEL, "choices": [{"message": {"content": "{}"}, "finish_reason": "length"}]}
    refused = LaneCallError("http 502", 502, {"error": {"code": "structured_output_failed", "message": "structured output was incomplete (finish_reason=length)"}})
    for reply in (whole, refused):
        with pytest.raises(runner.UnreadableReply, match=runner.CUT_OFF):
            runner.leased_ask(Lane(reply))("p", 0.2)


def test_the_public_report_holds_totals_and_no_story(tmp_path, command, capsys):
    root, out = tmp_path / "gold", tmp_path / "out"
    inputs, gold = ready(root)
    assert command.main(["--root", str(root), "report", "--out", str(out)]) == 1 and not out.exists()
    r = runner.run(inputs, gold, "held_out", Recorded())
    judge_all(inputs, gold, r["run_id"])
    assert command.main(["--root", str(root), "report", "--out", str(out)]) == 0
    (path,) = out.iterdir()
    text = path.read_text()
    report = json.loads(text)
    last = gold.ledger()[-1]
    assert report["verdict"] == "PASS" and report["held_out_runs_so_far"] == ["PASS"] and report["rows"] == last["rows"]
    assert report["judgements"]["answered"] == report["judgements"]["questions"] > 0
    assert (report["set_id"], report["record_line_before_this_result"]) == (gold.ledger()[0]["set_id"], last["after"])
    shown = capsys.readouterr()
    ids = [c.conversation_id for s in STORIES.values() for c in s.conversations if len(c.conversation_id) > 6]
    for private in (*story_text(), *ids):
        assert private not in text + shown.out + shown.err
    assert [x["story"] for x in report["by_story"]] == [1, 2, 3, 4, 5, 6] and report["seats"] == ["not recorded"]
    assert report["drafted_by"] == ["ternary-bonsai-2-27b-pq2_0.gguf"] and "same model family" in report["about_the_drafts"]


def test_the_builders_seat_is_checked_and_recorded(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    grant = SimpleNamespace(role="agent", profile_name=runner.BUILDER_PROFILE)

    def seat(status=200, top_k=20, **other):
        says = {"model_path": "/data/models/IQ3_S/Flash-00001-of-00002.gguf", "default_generation_settings": {"params": {"top_k": top_k}},
                "chat_template": "{{ messages }}", "model_alias": runner.BUILDER_MODEL, "build_info": "Strata 0", **other}
        says = other.get("all_of_it", says)
        return runner.seat_of(SimpleNamespace(lane="agent", lease=SimpleNamespace(grant=grant), worker_read=lambda method, path: SimpleNamespace(status_code=status, json=lambda: says)))
    assert {k: seat()[k] for k in SEAT} == SEAT and seat()["file"] == "flash-00001-of-00002.gguf"
    assert seat()["running_sha"] == seat()["running_sha"] != seat(top_k=40)["running_sha"]
    with pytest.raises(LaneCallError):
        seat(status=503)
    for silent in ({"all_of_it": {}}, {"all_of_it": None}, {"all_of_it": ["x"]}, {"model_path": ""}, {"build_info": None}, {"chat_template": None}):
        with pytest.raises(LaneCallError, match="did not say what it runs .missing: "):   # a 200 that says nothing is no record
            seat(**silent)
    for other in ({"role": "chat"}, {"profile": "qwen38-flash-next-iq3s-strata-1xv100-circe-chat"}, {"profile": None}):
        with pytest.raises(runner.WrongModel):
            runner.run(inputs, gold, "tuning", Recorded(), seat={**SEAT, **other})
    assert [x["what"] for x in gold.ledger()] == ["locked"]
    assert runner.run(inputs, gold, "tuning", Recorded(), seat=SEAT)["seats"] == [f"agent / agent / {runner.BUILDER_PROFILE}"]
    # The distiller's route may use the same seat and no other, and the pinned profile is the one with the pinned model.
    pool = yaml.safe_load((REPO / "config" / "gpu_pool.yaml").read_text())
    assert pool["classes"]["memory_distill"]["roles"] == pool["classes"]["operator_agent"]["roles"] == [runner.BUILDER_LANE]
    profiles = yaml.safe_load((REPO / "config" / "llm_profiles.yaml").read_text())["profiles"]
    assert profiles[runner.BUILDER_PROFILE]["model_id"] == runner.BUILDER_MODEL


def test_the_longest_answer_is_known_from_the_draft_on(tmp_path, builder):
    inputs, gold = stores(tmp_path)
    inputs.save(FERRY)
    gold.save_plan(StoryPlan(story_id="ferry", part="tuning"))

    def sized(prompt, temperature, model=DRAFTER):
        lane = Lane({"model": model, "usage": {"prompt_tokens": 900, "completion_tokens": 321},
                     "choices": [{"message": {"content": Recorded()(prompt, temperature).text}}]})
        return runner.leased_ask(lane)(prompt, temperature)

    def cut(prompt, temperature):
        raise runner.UnreadableReply(runner.CUT_OFF, DRAFTER)
    assert runner.draft_story(inputs, gold, "ferry", cut) == "cut" and gold.draft("ferry") is None
    tries = iter([True, False])

    def cut_once(prompt, temperature):
        return cut(prompt, temperature) if next(tries) else sized(prompt, temperature)
    assert runner.draft_story(inputs, gold, "ferry", cut_once) == "built"
    assert (gold.draft("ferry").longest_answer, gold.draft("ferry").answers_cut_off) == (321, 1)
    with pytest.raises(runner.UnreadableReply) as caught:
        runner.leased_ask(Lane({"model": MODEL, "usage": {"prompt_tokens": 5000}, "choices": [{"finish_reason": "length"}]}))("p", 0.2)
    assert caught.value.prompt_tokens == 5000                # the longest prompt can be the one whose answer was cut
    inputs, gold = ready(tmp_path / "all")
    r = runner.run(inputs, gold, "tuning", lambda p, t: sized(p, t, MODEL))
    assert (r["longest_prompt_tokens"], r["longest_answer_tokens"], r["answer_limit_tokens"]) == (900, 321, runner.MAX_TOKENS)


def test_a_verdict_without_a_report_is_named_until_the_file_is_there(tmp_path, command, capsys):
    root, out = tmp_path / "gold", tmp_path / "results"
    inputs, gold = ready(root)
    r = runner.run(inputs, gold, "held_out", Recorded())
    assert runner.unreported(gold, out) == []                # it still waits for her answers
    assert command.main(["--root", str(root), "report", "--out", str(out)]) == 0
    judge_all(inputs, gold, r["run_id"])                     # the file still says that it waits
    command.say_unreported(gold)
    said = capsys.readouterr().err
    assert r["run_id"] in said and f"--root {root} report --part held-out" in said
    assert command.main(["--root", str(root), "report", "--out", str(out)]) == 0
    assert runner.unreported(gold, out) == []


def test_candidates_print_a_size_and_no_text(tmp_path, command, capsys, monkeypatch):
    pool = store_mod.Pool(conversations=list(FERRY.conversations), things={c.conversation_id: list(FERRY.things) for c in FERRY.conversations})
    monkeypatch.setattr("orion.memory.events.source.host_fetch", lambda: None)
    monkeypatch.setattr("orion.memory.events.source.load_pool", lambda fetch, **kw: pool)
    assert command.main(["--root", str(tmp_path / "gold"), "candidates"]) == 0
    shown = capsys.readouterr().out
    assert int(re.search(r"about (\d+) tokens to read", shown).group(1)) > 500
    for text in story_text():
        assert text not in shown


# --- the command ----------------------------------------------------------------------------------------------------------------


@pytest.fixture
def command(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("event_graph_story_test", REPO / "scripts" / "event_graph_story_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    lanes = []

    class Seat:
        def __init__(self, lane, *, holder):
            lanes.append((lane, holder))

        def __enter__(self):
            return lanes[-1][0]

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(mod, "operator_lane_sync", Seat)
    monkeypatch.setattr(mod.runner, "seat_of", lambda lane: SEAT)
    monkeypatch.setattr(mod, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(mod.runner, "leased_ask", lambda lane: Recorded(model=DRAFTER if lane == "agent-gpu2" else MODEL))
    mod.lanes = lanes
    return mod


def story_text():
    return [x for s in STORIES.values() for x in (*(t.prompt for t in s.turns), *(y.statement for y in s.details), *(e.title for e in GOLD[s.story_id].events))]


def test_the_command_drafts_and_runs_on_two_different_lanes_and_prints_no_story_text(tmp_path, command, capsys):
    root = tmp_path / "gold"
    inputs, gold = ready(root, locked=False)
    extra = clone(FERRY, "-extra")
    inputs.save(extra)
    gold.save_plan(StoryPlan(story_id=extra.story_id, part="tuning"))
    assert command.main(["--root", str(root), "draft"]) == 0
    gold.remove(extra.story_id)
    assert command.main(["--root", str(root), "run", "--part", "held-out"]) == 1       # not locked, and no seat was asked for
    assert [lane for lane, _ in command.lanes] == ["agent-gpu2"]
    lock(inputs, gold)
    assert command.main(["--root", str(root), "run", "--part", "held-out"]) == 0
    assert [lane for lane, _ in command.lanes] == ["agent-gpu2", "agent"] and all(h.startswith("operator:") for _, h in command.lanes)
    shown = capsys.readouterr()
    assert '"verdict": "NEEDS_JUDGEMENT"' in shown.out and "not locked yet" in shown.err
    for text in story_text():
        assert text not in shown.out + shown.err


def test_a_crash_prints_where_and_not_what(tmp_path, command, capsys):
    root = tmp_path / "gold"
    inputs, gold = ready(root)
    path = root / "inputs" / "ferry-tuning.json"
    path.write_text(path.read_text().replace('"story_id"', '"storey_id"'))     # a pydantic error quotes the value
    assert command.main(["--root", str(root), "run", "--part", "tuning"]) == 1
    shown = capsys.readouterr()
    assert "BROKE: ValidationError" in shown.err
    for text in story_text():
        assert text[:30] not in shown.out + shown.err


def test_graph_helper_ids_are_not_the_builders():
    assert ev("x") not in {e.event_id for e in runner.build_story(FERRY, Recorded()).graph.events}
    assert graph({}) == EventGraphV1() and InputStore and GoldStore


# --- which stories are in which part, and what the record holds ---------------------------------------------------------------------


def second_set(inputs, gold, builder):
    runner.run(inputs, gold, "held_out", Recorded(BAD))
    add_held_out(inputs, gold, "-new")
    builder("v2")
    return lock(inputs, gold)


def test_each_lock_holds_its_own_six_and_tuning_never_sees_them(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    second = second_set(inputs, gold, builder)
    first = gold.ledger()[0]
    tuning = {f"{n}-tuning" for n in ("ferry", "code", "kiln", "saturday")}
    assert set(first["held_out"]) == set(STORIES) and set(first["tuning"]) == tuning
    assert set(second["held_out"]) == {f"{n}-new" for n in STORIES} and set(second["tuning"]) == tuning
    r = runner.run(inputs, gold, "tuning", Recorded())
    assert {p.name.rsplit(".", 2)[0] for p in (tmp_path / "runs" / r["run_id"]).iterdir()} == tuning


def test_a_tuned_story_cannot_be_held_out_later(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    with pytest.raises(Refused, match="in use for tuning"):
        gold.save_plan(StoryPlan(story_id="ferry-tuning", part="held_out", kind="cause_stated"))
    runner.run(inputs, gold, "held_out", Recorded(BAD))
    add_held_out(inputs, gold, "-new")
    assert lock_problems(inputs, gold) == []
    inputs.save(clone(FERRY, "-tuning").model_copy(update={"story_id": "ferry-new"}))    # the same chat under a new name
    assert "A held-out story uses a conversation the builder was tuned on." in lock_problems(inputs, gold)


def test_a_change_after_the_second_lock_is_seen_when_scoring(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    second_set(inputs, gold, builder)
    r = runner.run(inputs, gold, "held_out", Recorded())
    path = tmp_path / "gold" / "code-new.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(Refused, match="changed after it was locked"):
        runner.settle(inputs, gold, r["run_id"])


def test_a_tuning_run_does_not_carry_on_a_held_out_one(tmp_path, builder):
    inputs, gold = ready(tmp_path)

    def recalled(prompt, temperature):
        raise LaneRecalled("owner waits")
    with pytest.raises(LaneRecalled):
        runner.run(inputs, gold, "held_out", recalled)
    r = runner.run(inputs, gold, "tuning", Recorded())
    assert r["part"] == "tuning" and r["run_id"].startswith("tuning-")


def test_a_guessed_cause_is_not_a_stated_one():
    guessed = graph({"ferry": ("The ferry", ["missed", "bridge", "slept"])}, [link(d("bridge"), "led_to", d("missed"))])
    assert kind_problem("cause_stated", STORIES["punctures"], GOLD["punctures"])       # her words about a place are not a cause
    for story_graph in (guessed, GOLD["rehearsal"]):
        assert kind_problem("cause_stated", FERRY, story_graph) and kind_problem("cause_tempting", FERRY, story_graph) is None


def test_a_cut_at_the_end_of_the_record_shows_and_a_stop_while_writing_does_not_break_it(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    head, path = tmp_path / "ledger.head", tmp_path / "ledger.jsonl"
    before = head.read_text()
    runner.run(inputs, gold, "held_out", Recorded(BAD))
    lines, after = path.read_text().splitlines(keepends=True), head.read_text()
    assert len(lines) == 3
    for kept in (lines[:1], []):                                     # the failed run is gone
        path.write_text("".join(kept))
        with pytest.raises(Refused, match="changed by hand"):
            gold.ledger()
    path.write_text("".join(lines))
    head.write_text(before)                                          # two lines behind: that is not a stop
    with pytest.raises(Refused):
        gold.ledger()
    head.write_text(after)
    assert len(gold.ledger()) == 3
    path.write_text("".join([*lines[:2], lines[2].replace("FAIL", "PASS")]))    # nothing comes after the last line to show an edit
    with pytest.raises(Refused, match="changed by hand"):
        gold.ledger()
    path.write_text("".join(lines[:2]))
    head.write_text(before)                                          # one behind: it stopped between the two writes
    assert len(gold.ledger()) == 2
    gold.record("finished", run_id="x", verdict="FAIL")
    assert head.read_text().startswith("3 ") and len(gold.ledger()) == 3


def test_a_line_added_while_the_record_is_read_is_not_a_change_by_hand(tmp_path, builder, monkeypatch):
    inputs, gold = ready(tmp_path)
    real, added = Path.read_text, []

    def read(path, *a, **k):
        text = real(path, *a, **k)
        if path.name == "ledger.head" and not added:
            added.append(1)
            GoldStore(tmp_path).record("started", run_id="x", part="tuning")
        return text
    monkeypatch.setattr(Path, "read_text", read)
    assert len(gold.ledger()) == 2 and added


def test_a_first_grouping_is_really_first_and_a_missing_draft_is_said(tmp_path, builder):
    inputs, gold = chosen(tmp_path / "a")
    gold.save_gold("ferry", GOLD["ferry"], right=False)
    with pytest.raises(Refused, match="too late"):
        gold.save_plan(StoryPlan(story_id="ferry", part="held_out", group_first=True))
    with pytest.raises(Refused, match="not be a first look"):
        gold.save_blank("ferry", {})
    with pytest.raises(Refused, match="too late"):
        gold.refuse_draft("ferry")
    inputs, gold = ready(tmp_path / "b", locked=False)
    gold.save_plan(gold.plan("saturday"))                            # an edit of a story that was grouped first is fine
    gold.save_plan(gold.plan("saturday").model_copy(update={"group_first": False}))
    gold.save_plan(gold.plan("saturday").model_copy(update={"group_first": True}))     # the tick can come back: her grouping is there
    (tmp_path / "b" / "drafts" / "saturday.json").unlink()
    lock(inputs, gold)
    r = runner.run(inputs, gold, "held_out", Recorded())
    assert sorted(g["measured"] for g in r["her_first_grouping_against_her_corrections"]) == [False, True]
    assert r["drafts_against_her_corrections"]["drafts"] == 5


def test_a_score_by_changed_code_says_so(tmp_path, builder, monkeypatch):
    inputs, gold = ready(tmp_path)
    r = runner.run(inputs, gold, "held_out", Recorded())
    assert r["scorer_changed_since_the_run_began"] is False
    monkeypatch.setattr(runner, "scorer_sha", lambda: "other")
    assert runner.score_saved(inputs, gold, r["run_id"])["scorer_changed_since_the_run_began"] is True


def test_a_folder_that_is_open_and_in_use_is_left_alone(tmp_path):
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared").chmod(0o755)
    (tmp_path / "shared" / "x").write_text("x")
    with pytest.raises(Refused, match="open to others"):
        private_root(tmp_path / "shared")
    assert stat.S_IMODE((tmp_path / "shared").stat().st_mode) == 0o755


def test_private_text_is_never_written_outside_its_own_folder(tmp_path, monkeypatch):
    seen, real = [], os.replace
    monkeypatch.setattr(store_mod.os, "replace", lambda a, b: seen.append((Path(a).parent, Path(b).parent)) or real(a, b))
    store_mod.write_private(tmp_path / "deep" / "x.json", "{}")
    assert seen == [(tmp_path / "deep", tmp_path / "deep")]


def test_an_unknown_error_shows_no_message(tmp_path, command, capsys, monkeypatch):
    def breaks(*a, **k):
        raise RuntimeError("a private sentence")
    monkeypatch.setattr(command, "permission", breaks)
    assert command.main(["--root", str(tmp_path / "gold"), "run", "--part", "tuning"]) == 1
    shown = capsys.readouterr()
    assert "BROKE: RuntimeError" in shown.err and "private sentence" not in shown.out + shown.err


def test_the_database_error_is_not_passed_on_and_a_line_separator_is_read(monkeypatch):
    from orion.evals.model_replay import sandbox
    from orion.memory.events.source import host_fetch

    with monkeypatch.context() as m:
        m.setattr(sandbox.ReadOnlyPsql, "run", lambda self, sql, flags: ("ERROR: a private sentence", 1))
        with pytest.raises(RuntimeError) as caught:
            host_fetch()("SELECT 1")
    assert "private" not in str(caught.value)

    class Done:
        stderr, returncode = "", 0
        stdout = "\n".join(["BEGIN", '[{"prompt": "one' + chr(0x2028) + 'two"}]', "ROLLBACK", ""])
    monkeypatch.setattr(sandbox.subprocess, "run", lambda *a, **k: Done)
    assert host_fetch()("SELECT 1")[0]["prompt"].split() == ["one", "two"]


# --- Juniper's choices of 2026-12-23 (issue #5796) ------------------------------------------------------------------------


@pytest.mark.tuning_first
def test_events_from_other_stories_are_offered_and_refusing_them_passes(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    tuning = Recorded()
    tuned = runner.run(inputs, gold, "tuning", tuning)
    assert tuned["outside_events_offered"] > 0 and tuned["outside_events_joined_worst"] == 0   # it shows in tuning first
    model = Recorded()
    r = runner.run(inputs, gold, "held_out", model)
    ferry = next(p for p in model.prompts if "stuck open. Slept" in p)
    assert ferry.count("\n- e") == 3 and "tuning-" not in ferry
    kiln = [p for p in model.prompts if "Kiln news" in p][0]
    assert kiln.count("\n- e") == 4                                    # its own event is still there
    done = judge_all(inputs, gold, r["run_id"])
    [blend] = [x for x in done["rows"] if x["check"] == "blended_events"]
    assert blend["events_offered"] == 72 and blend["fewest_offered_to_a_chat"] == 3
    assert done["verdict"] == "PASS" and done["outside_events_joined_worst"] == 0 and done["outside_events_offered"] == 3 * 3 * 8
    report = runner.public_report(gold, "held_out")
    assert report["outside_events_offered"] == 72 and "memory_event:" not in json.dumps(report) and "memory_episode:" not in json.dumps(report)


@pytest.mark.tuning_first
def test_joining_an_event_from_another_story_fails_the_test(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    runner.run(inputs, gold, "tuning", Recorded())
    joins = json.dumps(answer([{"key": "e1", "title": "Juniper missed the ferry", "details": ["d1", "d2", "d3"], "account": []}],
                              [{"key": "k1", "from": "d2", "relation": "led_to", "to": "d1", "basis": "juniper_words",
                                "quote": "because the swing bridge was stuck open", "turn": "t1"}]))
    r = runner.run(inputs, gold, "held_out", Recorded({"ferry": joins}))
    rows = {x["check"]: x for x in r["rows"]}
    assert r["verdict"] == "FAIL" and rows["blended_events"]["got"] == 1 and r["outside_events_joined_worst"] == 1
    assert [x["check"] for x in r["rows"] if not x["ok"]] == ["blended_events"]   # the rest of the story is scored as it is


@pytest.mark.tuning_first
def test_one_cause_drawn_to_an_event_from_another_story_fails_the_test(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    runner.run(inputs, gold, "tuning", Recorded())
    right = json.loads(json.dumps(Recorded().answers["ferry"]))
    right["links"].append({"key": "k9", "from": "d3", "relation": "led_to", "to": "e1", "basis": "orion_reading"})
    r = runner.run(inputs, gold, "held_out", Recorded({"ferry": json.dumps(right)}))
    rows = {x["check"]: x for x in r["rows"]}
    assert rows["blended_events"]["got"] == 1 and not rows["blended_events"]["ok"] and r["shares"]["led_to"] == {"good": 1, "of": 2} and not rows["led_to_correct"]["ok"]


@pytest.mark.tuning_first
def test_a_held_out_run_needs_events_to_offer(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    nothing = {c.conversation_id: answer(none=[f"d{i}" for i, _ in enumerate(c.details, start=1)]) for s in STORIES.values() for c in s.conversations}
    runner.run(inputs, gold, "tuning", Recorded(nothing))
    with pytest.raises(Refused, match="gave 0 usable event"):
        runner.run(inputs, gold, "held_out", Recorded())
    assert not [x for x in gold.ledger() if x["what"] == "started" and x["part"] == "held_out"]


def test_a_builder_changed_after_a_pass_needs_six_new_stories(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    judge_all(inputs, gold, runner.run(inputs, gold, "held_out", Recorded())["run_id"])
    builder("v2")
    with pytest.raises(Refused, match="A changed one needs six new ones"):
        runner.run(inputs, gold, "held_out", Recorded())
    add_held_out(inputs, gold, "-new")
    lock(inputs, gold)
    builder("v1")
    with pytest.raises(Refused, match="already passed"):
        runner.run(inputs, gold, "held_out", Recorded())
    builder("v2")
    assert runner.run(inputs, gold, "held_out", Recorded(BAD))["verdict"] == "FAIL"
    add_held_out(inputs, gold, "-newer")
    lock(inputs, gold)                                                 # one failure since the pass: one more try
    builder("v3")
    assert runner.run(inputs, gold, "held_out", Recorded(BAD))["verdict"] == "FAIL"
    builder("v4")
    with pytest.raises(Refused, match="Put back the builder that passed"):
        runner.run(inputs, gold, "held_out", Recorded())
    assert lock_problems(inputs, gold) == ["The changed builder failed twice, so the change ends here. Put back the builder that passed."]


def test_causes_she_wrote_before_the_draft_are_in_the_result(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    path = tmp_path / "blank" / "saturday.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "causes": [{"from_end": d("leak"), "relation": "led_to", "to_end": d("buckets")}]}))
    done = runner.run(inputs, gold, "held_out", Recorded())["her_first_grouping_against_her_corrections"]
    assert sorted(x["causes_before_the_draft"] for x in done) == [0, 1] and all("of_those_in_the_draft" in x for x in done)
    assert all(x["first_look"] == "taken" and x["room_for_causes"] == 6 and x["story"] for x in done)   # 0 causes here is "she saw none"


@pytest.mark.tuning_first
def test_a_sentence_that_takes_its_cause_from_another_story_fails_the_test(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    runner.run(inputs, gold, "tuning", Recorded())
    right = Recorded()

    def borrows(prompt, temperature):
        reply = right(prompt, temperature)
        shown = re.search(r"    link (x\d+): \S+ led_to", prompt)
        if "Rehearsal was called off tonight" not in prompt or not shown:
            return reply
        said = json.loads(reply.text)
        said["events"][0]["account"] = [{"text": "Rehearsal was called off because it was stuck open.", "cites": ["d1"], "links": [shown[1]]}]
        return type(reply)(json.dumps(said), reply.model)
    r = runner.run(inputs, gold, "held_out", borrows)
    assert r["verdict"] == "FAIL" and r["sentences_from_another_story_worst"] == 1 and r["outside_events_joined_worst"] == 0
    assert [x["check"] for x in r["rows"] if not x["ok"]] == ["blended_events"]


def test_which_outside_events_are_offered():
    others = [(s, build_mod.build_story(s, Recorded()).graph) for s in (for_tuning(n)[0] for n in ("saturday", "ferry", "kiln"))]
    chat = STORIES["kiln"].conversations[1]                              # Wendell is in it, and in one outside event
    offered = build_mod.outside_candidates(chat, STORIES["kiln"], others, 8)
    assert len(offered) == build_mod.OUTSIDE_OFFERED and any("Wendell" in x.statement for x in offered[0].details)
    assert len(build_mod.outside_candidates(chat, STORIES["kiln"], others, 1)) == 1
    assert build_mod.outside_candidates(chat, STORIES["kiln"], others, 0) == ()   # never at the cost of the story's own events


@pytest.mark.tuning_first
def test_a_run_carried_on_keeps_the_outside_events_it_began_with(tmp_path, builder, monkeypatch):
    inputs, gold = ready(tmp_path)
    first = runner.run(inputs, gold, "tuning", Recorded())["run_id"]

    def recalled(prompt, temperature):
        raise LaneRecalled("owner waits")
    with pytest.raises(LaneRecalled):
        runner.run(inputs, gold, "held_out", recalled)
    runner.run(inputs, gold, "tuning", Recorded())
    used, real = [], runner.other_stories
    monkeypatch.setattr(runner, "other_stories", lambda i, g, run: used.append(run) or real(i, g, run))
    runner.run(inputs, gold, "held_out", Recorded())
    assert used == [first]


def test_taking_an_outside_event_apart_keeps_this_story_and_skips_what_was_only_shown():
    other, right = for_tuning("ferry")
    chat = STORIES["rehearsal"].conversations[0]
    outside = build_mod.outside_candidates(chat, STORIES["rehearsal"], [(other, right)], 8)
    shown = [k for c in outside for k in c.links]
    assert [k.relation for k in shown] == ["led_to"]
    joined = EventGraphV1.model_validate({
        "events": [{"event_id": ev("ferry"), "title": "Juniper missed the ferry"}],
        "links": [*(k.model_dump() for k in shown), link(d("hail"), "part_of", ev("ferry")), link(d("soup"), "led_to", ev("ferry"))],
        "not_in_event": [d("off"), d("soup")]})
    built = build_mod.ConversationBuild(chat.conversation_id, "built", joined)
    build_mod.set_outside_apart(built, chat, outside)
    from orion.memory.events.score import recount_outside
    assert recount_outside(built.with_outside, built.outside_details, built.outside_link_ids) == (1, 0, 0)
    [event] = built.graph.events
    assert event.event_id != ev("ferry") and built.graph.members(event.event_id) == {d("hail")}
    # The link it was only shown is not a link it drew, and its own link follows the event to its new name.
    assert built.outside_joined == 1 and not built.outside_linked
    assert {(k.from_ref, k.relation, k.to_ref) for k in built.graph.links} == {
        (d("hail"), "part_of", event.event_id), (d("soup"), "led_to", event.event_id)}


def test_a_detail_of_another_story_never_gets_into_an_event_of_this_one():
    """Orion's question on PR #5834. The same check runs live, so what is refused here is refused there."""
    other, right = for_tuning("ferry")
    takes = answer([{"key": "n1", "title": "Rehearsal was called off", "details": ["d1", "o1"], "account": []}], none=["d2", "d3"])
    built = build_mod.build_story(STORIES["rehearsal"], Recorded({"rehearsal": takes}), others=[(other, right)])
    assert built.graph.event_of().keys() == {d("off")} and built.dropped["moves_an_old_detail"] == 1


@pytest.mark.tuning_first
def test_joins_are_counted_twice_and_a_difference_gives_no_result(tmp_path, builder, monkeypatch):
    inputs, gold = ready(tmp_path)
    tuned = runner.run(inputs, gold, "tuning", Recorded())
    assert [x["outside_events_offered"] > 0 for x in tuned["by_story"]] == [False, False, True, True]   # the first has none before it, and made none
    joins = json.dumps(answer([{"key": "e1", "title": "Juniper missed the ferry", "details": ["d1", "d2", "d3"], "account": []}]))
    real = build_mod.set_outside_apart

    def forgets(built, conversation, outside):
        real(built, conversation, outside)
        built.outside_joined = 0
    monkeypatch.setattr(build_mod, "set_outside_apart", forgets)
    with pytest.raises(Refused, match="Two counts .* in 3 place"):
        runner.run(inputs, gold, "held_out", Recorded({"ferry": joins}))
    assert not [x for x in gold.ledger() if x["what"] == "finished" and x["run_id"].startswith("held_out")]
    kept = gold.ledger()[-1]
    assert kept["what"] == "counts_disagree" and [(x["builder"], x["scorer"]) for x in kept["chats"]] == [([0, 0, 0], [1, 0, 0])] * 3
    report = runner.public_report(gold, "held_out")
    assert report["verdict"] == "NO_RESULT" and report["chats_where_the_two_counts_disagree"] == 3 and "ferry" not in json.dumps(report)

    def nobody(prompt, temperature):
        raise AssertionError("no model is asked again")
    with pytest.raises(Refused, match="Two counts"):
        runner.run(inputs, gold, "held_out", nobody)
    assert gold.ledger()[-1] == kept                                    # said once
    assert ("held_out", kept["run_id"]) in runner.unreported(gold, tmp_path / "none")
    builder("v2")                                                      # the builder was the wrong one, and was mended
    runner.run(inputs, gold, "tuning", Recorded())
    with pytest.raises(Refused, match="is void"):
        runner.run(inputs, gold, "held_out", Recorded())
    assert "Six stories are already locked." not in lock_problems(inputs, gold) and store_mod.held_out_outcomes(gold.ledger())[-1]["verdict"] == "VOID"
    builder("v1")
    monkeypatch.setattr(runner, "recount_outside", lambda *a: (0, 0, 0))   # as if the scorer had been the wrong one, and was mended
    runner.run(inputs, gold, "held_out", nobody)
    assert runner.public_report(gold, "held_out")["runs_where_the_two_counts_disagreed"] == 1


@pytest.mark.tuning_first
def test_an_event_that_a_wrong_join_left_behind_is_never_offered(tmp_path, builder):
    inputs, gold = ready(tmp_path)
    run_id = runner.run(inputs, gold, "tuning", Recorded())["run_id"]
    path = gold.run_path(run_id, "kiln-tuning", 1)
    saved = json.loads(path.read_text())
    saved["conversations"][0]["outside_joined"] = 1
    saved["graph"]["events"][0]["title"] = "Made by code"
    path.write_text(json.dumps(saved))
    [(_, used)] = runner.built_stories(inputs, gold, run_id, ["kiln-tuning"])
    assert used.events and all(e.title != "Made by code" for e in used.events)
    for n in (2, 3):
        path = gold.run_path(run_id, "kiln-tuning", n)
        saved = json.loads(path.read_text())
        saved["conversations"][0]["outside_joined"] = 1
        path.write_text(json.dumps(saved))
    assert runner.built_stories(inputs, gold, run_id, ["kiln-tuning"]) == []


def test_the_settings_of_the_seat_are_recorded(tmp_path, builder, monkeypatch):
    inputs, gold = ready(tmp_path)
    runner.run(inputs, gold, "tuning", Recorded())
    sha = runner.seat_config_sha()
    assert runner.public_report(gold, "tuning")["seat_config_shas"] == [sha]
    (tmp_path / "repo" / "config").mkdir(parents=True)
    defaults = tmp_path / "repo" / "services/orion-llamacpp-host/strata/agent-defaults.json"
    defaults.parent.mkdir(parents=True)
    compose = tmp_path / "repo" / build_mod.SERVER_COMPOSE
    for name in ("config/llm_profiles.yaml", "services/orion-llamacpp-host/strata/agent-defaults.json", build_mod.SERVER_COMPOSE):
        (tmp_path / "repo" / name).write_bytes((REPO / name).read_bytes())
    monkeypatch.setattr(build_mod, "REPO", tmp_path / "repo")
    before = build_mod.builder_sha()
    assert runner.seat_config_sha() == sha
    defaults.write_text(defaults.read_text().replace('"top_k": 20', '"top_k": 40'))
    assert runner.seat_config_sha() != sha and build_mod.builder_sha() != before   # other settings are another builder
    changed, profiles = build_mod.builder_sha(), tmp_path / "repo" / "config/llm_profiles.yaml"
    said = yaml.safe_load(profiles.read_text())
    said["profiles"][runner.BUILDER_PROFILE]["notes"] = "other words"
    profiles.write_text(yaml.safe_dump(said))
    assert build_mod.builder_sha() == changed                                      # a note is not a setting
    said["profiles"][runner.BUILDER_PROFILE]["strata"]["ctx_size"] = 65536
    profiles.write_text(yaml.safe_dump(said))
    assert build_mod.builder_sha() != changed
    changed = build_mod.builder_sha()
    compose.write_text(compose.read_text().replace("sleep 10", "sleep 11"))
    assert build_mod.builder_sha() == changed                                      # nor is how the container is watched
    compose.write_text(compose.read_text().replace("--kv int8", "--kv int4"))
    assert build_mod.builder_sha() != changed


def test_a_file_from_an_older_version_names_the_field_and_no_story_text(tmp_path):
    inputs, gold = ready(tmp_path, locked=False)
    path = tmp_path / "blank" / "saturday.json"
    path.write_text(json.dumps({k: v for k, v in json.loads(path.read_text()).items() if k != "causes"}))
    with pytest.raises(Refused, match=r"^blank/saturday.json does not fit this version of the test. Wrong or missing: causes\.$"):
        gold.blank("saturday")


def test_a_small_event_that_is_dropped_leaves_nothing_in_the_account_of_the_event_around_it():
    """Its title and its detail both name someone unknown, so it goes. Before, a sentence about it stayed in the other story's event."""
    raw = STORIES["rehearsal"].model_dump(mode="json")
    raw["conversations"][0]["details"][1]["statement"] = "Juniper told me it hailed at Marlowe Hall."
    chat = type(STORIES["rehearsal"]).model_validate(raw)
    other, right = for_tuning("ferry")
    said = answer([{"key": "e1", "title": "Juniper missed the ferry", "details": [], "account": [
                       {"text": "Juniper missed the ferry and it hailed all evening.", "cites": ["o1", "d2"], "links": []}]},
                   {"key": "n1", "title": "Trouble at Marlowe Hall", "details": ["d2"], "inside": "e1", "account": []}],
                  [{"key": "k1", "from": "p3", "relation": "involved", "to": "e1", "role": "did", "basis": "orion_reading"}], none=["d1", "d3"])
    built = build_mod.build_story(chat, Recorded({"rehearsal": said}), others=[(other, right)])
    [one] = built.conversations
    assert built.dropped["event_without_title"] == 1 and built.dropped["link_without_join"] == 1
    assert "hailed" not in one.with_outside.model_dump_json() and built.graph.events == [] and built.graph.links == []


@pytest.mark.tuning_first
def test_other_settings_of_the_model_server_are_another_builder(tmp_path, monkeypatch):
    inputs, gold = ready(tmp_path)
    calls, model = [], Recorded()

    def recalled(prompt, temperature):
        calls.append(1)
        if len(calls) > 3:
            raise LaneRecalled("owner waits")
        return model(prompt, temperature)

    def settings(name):
        monkeypatch.setattr(build_mod, "seat_config_sha", lambda: name)
        monkeypatch.setattr(runner, "seat_config_sha", lambda: name)
    settings("old")
    with pytest.raises(LaneRecalled):
        runner.run(inputs, gold, "tuning", recalled)
    settings("new")
    assert runner.run(inputs, gold, "tuning", Recorded())["seat_config_shas"] == ["new"]   # its own run, never half of each
    calls.clear()
    with pytest.raises(LaneRecalled):
        runner.run(inputs, gold, "held_out", recalled)
    settings("old")
    with pytest.raises(Refused, match="half done with an earlier version"):
        runner.run(inputs, gold, "held_out", Recorded())
    settings("new")
    assert judge_all(inputs, gold, runner.run(inputs, gold, "held_out", Recorded())["run_id"])["verdict"] == "PASS"
    settings("newer")
    with pytest.raises(Refused, match="A changed one needs six new ones"):
        runner.run(inputs, gold, "held_out", Recorded())


@pytest.mark.tuning_first
def test_a_server_that_reports_other_settings_may_not_finish_or_start_a_held_out_run(tmp_path, builder):
    """The repo can be put back while the server keeps its new settings, so the server's own word counts too."""
    inputs, gold = ready(tmp_path)
    calls, model = [], Recorded()

    def recalled(prompt, temperature):
        calls.append(1)
        if len(calls) > 3:
            raise LaneRecalled("owner waits")
        return model(prompt, temperature)

    def server(sha):
        return {**SEAT, "file": "flash.gguf", "engine": "Strata", "running_sha": sha}

    def started(part):
        return [x["run_id"] for x in gold.ledger() if x["what"] == "started" and x["part"] == part]
    with pytest.raises(LaneRecalled):
        runner.run(inputs, gold, "tuning", recalled, seat=server("a"))
    done = runner.run(inputs, gold, "tuning", Recorded(), seat=server("b"))
    assert len(started("tuning")) == 2 and len(done["seats"]) == 1               # tuning starts again, never half of each
    with pytest.raises(Refused, match="than in the tuning run"):
        runner.run(inputs, gold, "held_out", Recorded(), seat=server("a"))
    assert started("held_out") == []                                             # so it costs no try
    calls.clear()
    with pytest.raises(LaneRecalled):
        runner.run(inputs, gold, "held_out", recalled, seat=server("b"))
    with pytest.raises(Refused, match="Put the server back"):
        runner.run(inputs, gold, "held_out", Recorded(), seat=server("a"))
    r = runner.run(inputs, gold, "held_out", Recorded(), seat=server("b"))
    assert len(started("held_out")) == 1 and len(r["seats"]) == 1
