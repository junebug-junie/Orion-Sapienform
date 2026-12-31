"""The correction page over real HTTP, on invented stories. The helper fills the form the page gives and sends
it back, as a browser without JavaScript does."""

from __future__ import annotations

import http.client
import re
import socket
import threading
from html.parser import HTMLParser
from urllib.parse import urlencode

import pytest

from orion.memory.events import runner
from orion.memory.events.page import Page, make_server, new_token, refuse_open_network
from orion.memory.events.store import Pool, Refused, StoryPlan
from orion.memory.events.tests.stories import DRAFTER, FERRY, GOLD, JUNIPER, KILN, KIND_OF, SATURDAY, STORIES, Recorded, d, ev
from orion.memory.events.tests.stories_on_disk import ready, stores
from orion.schemas.memory_event import StoryInputV1


class Form(HTMLParser):
    """The page's form as {name: [values]}, plus every option's text and value."""

    def __init__(self, page: str):
        super().__init__()
        self.values: dict[str, list[str]] = {}
        self.options: dict[str, dict[str, str]] = {}
        self._select = self._area = self._option = None
        self.feed(page)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        name = a.get("name")
        if tag == "input" and (a.get("type") != "checkbox" or "checked" in a):
            self.values.setdefault(name, []).append(a.get("value", ""))
        elif tag == "textarea":
            self._area = name
            self.values[name] = [""]
        elif tag == "select":
            self._select = name
            self.options[name] = {}
        elif tag == "option":
            self._option = a.get("value", "")
            if "selected" in a or self._select not in self.values:
                self.values[self._select] = [self._option]

    def handle_endtag(self, tag):
        self._area = None if tag == "textarea" else self._area
        self._option = None if tag == "option" else self._option

    def handle_data(self, data):
        if self._area:
            self.values[self._area][0] += data
        if self._option is not None:
            self.options[self._select][data] = self._option


class Browser:
    def __init__(self, inputs, gold):
        self.page = Page(inputs, gold, new_token())
        self.server = make_server(self.page, "127.0.0.1", 0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def ask(self, method, path, form=None, *, whole=False, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=10)
        body = urlencode(form, doseq=True) if form is not None else None
        c.request(method, path if whole else f"/{self.page.token}{path}", body,
                  headers or ({"Content-Type": "application/x-www-form-urlencoded"} if form is not None else {}))
        r = c.getresponse()
        self.headers = dict(r.getheaders())
        text = r.read().decode()
        c.close()
        return r.status, text

    def form(self, path) -> Form:
        status, text = self.ask("GET", path)
        assert status == 200
        return Form(text)


@pytest.fixture
def web():
    open_ones = []

    def start(inputs, gold):
        open_ones.append(Browser(inputs, gold))
        return open_ones[-1]
    yield start
    for b in open_ones:
        b.server.shutdown()
        b.server.server_close()


def drafted(tmp_path, story=FERRY, **plan):
    inputs, gold = stores(tmp_path)
    inputs.save(story)
    gold.save_plan(StoryPlan(story_id=story.story_id, part="held_out", kind=KIND_OF[story.story_id], **plan))
    if not plan.get("group_first"):
        runner.draft_story(inputs, gold, story.story_id, Recorded(model=DRAFTER))
    return inputs, gold


# --- who may see it ---------------------------------------------------------------------------------------------------


def test_every_address_needs_the_token_and_the_answer_without_it_says_nothing(tmp_path, web):
    b = web(*drafted(tmp_path))
    token = b.page.token
    assert len(token) >= 32 and new_token() != token
    for path in ("/", "/story/ferry", f"/{token[:-1]}/", f"/{token}x/story/ferry", "/x/story/ferry", f"//x/{token}/"):
        for method, form in (("GET", None), ("POST", {"do": "remove"})):
            status, text = b.ask(method, path, form, whole=True)
            assert status == 404 and "ferry" not in text.lower() and token not in text, path
    assert b.ask("GET", "/story/ferry")[0] == 200


def test_nothing_is_loaded_from_elsewhere_or_kept_in_a_cache(tmp_path, web):
    b = web(*drafted(tmp_path))
    _, text = b.ask("GET", "/story/ferry")
    assert not re.findall(r"(?:src|href|action)=\"(?!/)", text) and "http" not in text
    assert b.headers["Cache-Control"] == "no-store" and b.headers["Referrer-Policy"] == "no-referrer"
    assert b.headers["Content-Security-Policy"].startswith("default-src 'none'") and "unsafe" not in b.headers["Content-Security-Policy"]


def test_story_text_is_escaped_everywhere(tmp_path, web):
    evil = '<script>alert(1)</script>" onfocus="x'
    raw = FERRY.model_dump()
    for t in raw["conversations"][0]["turns"]:
        t["prompt"] += evil
        t["response"] += evil
    for x in raw["conversations"][0]["details"]:
        x["statement"] += evil
    raw["things"][2]["name"] = evil
    inputs, gold = drafted(tmp_path, StoryInputV1.model_validate(raw).model_copy(), group_first=True)
    gold.save_pool(Pool(conversations=[c.model_copy(update={"conversation_id": "other"}) for c in inputs.load("ferry").conversations],
                        things={"other": inputs.load("ferry").things}))
    b = web(inputs, gold)
    pages = [b.ask("GET", "/story/ferry")[1], b.ask("GET", "/choose")[1]]
    gold.save_blank("ferry", {x.ref: None for x in FERRY.details})
    gold.save_gold("ferry", GOLD["ferry"].model_copy(update={"events": [GOLD["ferry"].events[0].model_copy(update={"title": evil})]}), right=False)
    pages.append(b.ask("GET", "/story/ferry")[1])
    for text in pages:
        assert "&lt;script&gt;alert(1)" in text and "<script>alert" not in text and 'onfocus="x' not in text


def test_an_error_shows_its_kind_and_not_the_story(tmp_path, web):
    inputs, gold = drafted(tmp_path)
    inputs.path("ferry").write_text('{"story_id": "I missed the ferry"}')
    status, text = web(inputs, gold).ask("GET", "/story/ferry")
    assert status == 500 and "ValidationError" in text and "missed" not in text


def test_only_a_form_post_is_read(tmp_path, web):
    b = web(*drafted(tmp_path))
    assert b.ask("POST", "/story/ferry", {"do": "remove"}, headers={"Content-Type": "text/plain"})[0] == 400
    assert b.ask("GET", "/story/ferry")[0] == 200


# --- correcting --------------------------------------------------------------------------------------------------------------


def test_the_page_shows_the_chat_the_details_and_the_draft(tmp_path, web):
    _, text = web(*drafted(tmp_path)).ask("GET", "/story/ferry")
    for part in ("I missed the ferry because the swing bridge was stuck open.", "That sounds cold.", "Juniper told me she missed the ferry.",
                 "Juniper missed the ferry", "She slept in the waiting room.", "Another local model made this draft", "This story is right"):
        assert part in text


def test_pressing_right_without_a_change_saves_the_same_graph(tmp_path, web):
    for name in ("ferry", "kiln", "saturday"):
        inputs, gold = drafted(tmp_path / name, STORIES[name])
        b = web(inputs, gold)
        assert b.ask("POST", f"/story/{name}", {**b.form(f"/story/{name}").values, "do": ["right"]})[0] == 303
        saved, draft = gold.gold(name), gold.draft(name).graph
        assert saved.right and saved.graph.events == draft.events and saved.graph.not_in_event == draft.not_in_event
        assert {k.link_id: k.model_dump() for k in saved.graph.links} == {k.link_id: k.model_dump() for k in draft.links}


def test_she_can_move_add_name_and_delete(tmp_path, web):
    inputs, gold = drafted(tmp_path, SATURDAY)
    b = web(inputs, gold)
    f = b.form("/story/saturday")
    f.values.update(new_event=["The buckets"], do=["save"])
    f.values["ev0_title"] = ["The choir skipped a verse"]
    assert b.ask("POST", "/story/saturday", f.values)[0] == 303
    f = b.form("/story/saturday")
    ids = {t: v for t, v in f.options["place0"].items() if v.startswith("memory_event:")}
    assert set(ids) == {"The choir skipped a verse", "The ceiling in the hall leaked", "The buckets"}
    f.values.update(place0=["none"], place3=[ids["The buckets"]], ev1_s0_text=[""])     # detail 4 leaves its sentence behind
    f.values["ev2_inside"] = [ids["The ceiling in the hall leaked"]]
    f.values.update(ev2_s0_text=["Two buckets were full."], ev2_s0_cites=[SATURDAY.details[3].ref])
    # Her sentence cites a detail that is only now in that event: the page takes it.
    assert b.ask("POST", "/story/saturday", f.values)[0] == 303
    g = gold.gold("saturday").graph
    assert g.not_in_event == [d("verse")] and g.event_of()[d("buckets")] == ids["The buckets"]
    assert g.root_of()[d("buckets")] == ids["The ceiling in the hall leaked"]
    assert [s.text for e in g.events if e.event_id == ids["The buckets"] for s in e.account] == ["Two buckets were full."]
    f = b.form("/story/saturday")
    f.values["ev0_delete"] = ["1"]
    assert b.ask("POST", "/story/saturday", f.values)[0] == 303
    g = gold.gold("saturday").graph
    assert len(g.events) == 2 and d("nobody") not in g.event_of() and d("nobody") not in g.not_in_event


def test_she_can_add_a_link_with_her_words_and_the_page_finds_the_message(tmp_path, web):
    inputs, gold = drafted(tmp_path, KILN)
    b = web(inputs, gold)
    f = b.form("/story/kiln")
    n = sum(1 for k in f.values if re.fullmatch(r"lk\d+_relation", k)) - 1
    f.values.update({f"lk{n}_from": [d("batch-meant")], f"lk{n}_relation": ["meant"], f"lk{n}_to": [d("kiln-died")], f"lk{n}_held_by": ["referent:who-wendell"],
                     f"lk{n}_quote": ["Losing that batch felt like"], "do": ["save"]})
    assert b.ask("POST", "/story/kiln", f.values)[0] == 303
    (new,) = [k for k in gold.gold("kiln").graph.links if k.relation == "meant" and k.to_ref == d("kiln-died")]
    assert (new.turn_id, new.held_by, new.basis) == ("kiln-1-t2", JUNIPER, "juniper_words")   # her words are her meaning
    f = b.form("/story/kiln")
    at = next(i for i in range(9) if f.values.get(f"lk{i}_to") == [d("kiln-died")])
    f.values[f"lk{at}_delete"] = ["1"]
    b.ask("POST", "/story/kiln", f.values)
    assert not [k for k in gold.gold("kiln").graph.links if k.to_ref == d("kiln-died")]


@pytest.mark.parametrize("change, says", [
    ({"lk0_quote": ["the captain overslept again"]}, "is not in your messages"),
    ({"lk0_quote": ["That sounds cold"]}, "is not in your messages"),
    ({"lk0_quote": [""]}, "copy your words"),
    ({"lk0_relation": ["at"]}, "do not fit together"),
    ({"ev0_title": [""]}, "needs a name"),
    ({"place1": ["memory_event:gone"]}, "event that is gone"),
    ({"ev0_inside": ["memory_event:gone"]}, "can only be inside"),
    ({"lk1_from": [d("bridge")], "lk1_to": [d("missed")], "lk1_quote": ["because the swing bridge"]}, "is there twice"),
    ({"part": ["nonsense"]}, None),
    ({"place2": ["none"]}, "tick which details"),
])
def test_a_mistake_is_said_in_plain_words_and_nothing_typed_is_lost(tmp_path, web, change, says):
    inputs, gold = drafted(tmp_path)
    b = web(inputs, gold)
    form = {**b.form("/story/ferry").values, "ev0_s2_text": ["A sentence I just typed."], "ev0_s2_cites": [d("missed")], **change}
    status, text = b.ask("POST", "/story/ferry", form)
    if says is None:      # not something the page can send
        assert status == 409 and gold.gold("ferry") is None
        return
    assert status == 400 and says in text and "A sentence I just typed." in text and 'data-unsaved="1"' in text
    assert gold.gold("ferry") is None


def test_right_needs_every_detail_answered(tmp_path, web):
    inputs, gold = drafted(tmp_path, SATURDAY)
    b = web(inputs, gold)
    form = {**b.form("/story/saturday").values, "place0": [""], "do": ["right"]}
    status, text = b.ask("POST", "/story/saturday", form)
    assert status == 400 and "Not ready" in text and gold.gold("saturday") is None
    assert b.ask("POST", "/story/saturday", {**form, "do": ["save"]})[0] == 303      # but she can stop half way
    assert not gold.gold("saturday").right


def test_two_open_windows_do_not_overwrite_each_other(tmp_path, web):
    inputs, gold = drafted(tmp_path)
    b = web(inputs, gold)
    first, second = b.form("/story/ferry").values, b.form("/story/ferry").values
    assert b.ask("POST", "/story/ferry", {**first, "ev0_title": ["From the first window"]})[0] == 303
    status, text = b.ask("POST", "/story/ferry", {**second, "ev0_title": ["From the second window"]})
    assert status == 409 and "another window" in text and "From the second window" in text
    assert gold.gold("ferry").graph.events[0].title == "From the first window"
    assert b.ask("POST", "/story/ferry", {**Form(text).values, "do": ["save"]})[0] == 303       # and now she chose
    assert gold.gold("ferry").graph.events[0].title == "From the second window"


# --- grouping by hand first, choosing, locking ------------------------------------------------------------------------------------


def test_the_first_grouping_page_shows_no_draft_and_saves_once(tmp_path, web):
    inputs, gold = drafted(tmp_path, SATURDAY, group_first=True)
    b = web(inputs, gold)
    status, text = b.ask("GET", "/story/saturday")
    assert "Group saturday yourself" in text and "ev0_title" not in text
    assert b.ask("POST", "/story/saturday", {"do": "right"})[0] == 409
    assert b.ask("POST", "/story/saturday", {"do": "blank", "place0": "Event A"})[0] == 400
    form = {"do": "blank", "place0": "Event A", "place1": "Event A", "place2": "Event B", "place3": "none"}
    line = {"c0_from": d("leak"), "c0_relation": "led_to", "c0_to": "Event A"}
    for wrong in ({}, {**line, "no_causes": "1"}, {**line, "c0_to": ""}, {**line, "c0_to": "Event C"}, {**line, "c0_to": d("leak")},
                  {**line, "c0_relation": "involved"}, {"c0_from": "Event A", "c0_relation": "meant", "c0_to": d("leak")}):
        status, text = b.ask("POST", "/story/saturday", {**form, **wrong})
        assert status == 400 and gold.blank("saturday") is None
        assert Form(text).values["place2"] == ["Event B"] and Form(text).values["c0_from"] == [wrong.get("c0_from", "")]
    form.update(line)
    assert b.ask("POST", "/story/saturday", form)[0] == 303
    assert gold.blank("saturday").groups == {d("verse"): "Event A", d("nobody"): "Event A", d("leak"): "Event B", d("buckets"): None}
    assert [(c.from_end, c.relation, c.to_end) for c in gold.blank("saturday").causes] == [(d("leak"), "led_to", "Event A")]
    assert b.ask("POST", "/story/saturday", form)[0] == 409


def test_a_first_look_with_no_cause_is_saved_as_none_seen(tmp_path, web):
    inputs, gold = drafted(tmp_path, SATURDAY, group_first=True)
    form = {"do": "blank", **{f"place{i}": "Event A" for i in range(4)}, "no_causes": "1"}
    assert web(inputs, gold).ask("POST", "/story/saturday", form)[0] == 303
    assert gold.blank("saturday").causes == [] and set(gold.blank("saturday").groups.values()) == {"Event A"}


def test_choosing_a_story_from_the_chats(tmp_path, web):
    inputs, gold = stores(tmp_path)
    b = web(inputs, gold)
    assert "has to be fetched first" in b.ask("GET", "/choose")[1]
    gold.save_pool(Pool(conversations=[*KILN.conversations, *FERRY.conversations],
                        things={c: KILN.things for c in ("kiln-1", "kiln-2", "ferry")}))
    assert b.ask("POST", "/choose", {"part": "tuning"})[0] == 400
    form = {"chat": ["kiln-2", "kiln-1"], "part": "held_out", "kind": "several_chats"}
    assert b.ask("POST", "/choose", form)[0] == 303 and b.headers["Location"].endswith("/story/story-01")
    assert [c.conversation_id for c in inputs.load("story-01").conversations] == ["kiln-1", "kiln-2"]
    assert gold.plan("story-01").kind == "several_chats"
    assert "kiln-1" not in b.ask("GET", "/choose")[1] and b.ask("POST", "/choose", form)[0] == 400
    assert b.ask("POST", "/story/story-01", {"do": "remove"})[0] == 303 and inputs.ids() == []
    b.ask("POST", "/choose", {**form, "part": "nonsense"})
    assert inputs.ids() == []
    b.ask("POST", "/choose", form)
    assert inputs.ids() == ["story-02"]                                # a number always means one story


def test_locking_then_judging_from_the_page(tmp_path, web, monkeypatch):
    inputs, gold = ready(tmp_path, locked=False)
    b = web(inputs, gold)
    gold.save_gold("ferry", GOLD["ferry"], right=False)
    assert "ferry: you have not marked it right yet." in b.ask("GET", "/")[1]
    assert b.ask("POST", "/lock", {})[0] == 409
    gold.save_gold("ferry", GOLD["ferry"], right=True)
    home = b.ask("GET", "/")[1]
    assert "<li>kiln-tuning and kiln: Wendell</li>" in home            # a tuning story next to a held-out one about the same person
    assert home.count("<li>") == 1 and "Juniper</li>" not in home
    assert "Lock them" in home and b.ask("POST", "/lock", {})[0] == 303
    status, text = b.ask("GET", "/story/ferry")
    assert "locked for the test" in text and "<fieldset disabled>" in text
    assert b.ask("POST", "/story/ferry", {**Form(text).values, "do": ["right"]})[0] == 409

    r = runner.run(inputs, gold, "held_out", Recorded())
    assert "needs your eye" in b.ask("GET", "/")[1]
    shown = 0
    while runner.waiting_run(gold):
        f = b.form("/judge")
        shown += 1
        # What is ticked but was not on the page is not taken.
        assert "bad" not in f.values and b.ask("POST", "/judge", {**f.values, "fine": f.values["seen"], "bad": "made-up"})[0] == 303
        assert shown < 20
    assert shown > 1 and gold.ledger()[-1]["verdict"] == "PASS" and gold.ledger()[-1]["run_id"] == r["run_id"]
    assert "made-up" not in gold.judgements()
    home = b.ask("GET", "/")[1]
    assert "It passed." in home and "Held-out stories." in home
    assert "Nothing to judge" in b.ask("GET", "/judge")[1]


def test_a_tick_on_the_judging_page_fails_the_run(tmp_path, web):
    inputs, gold = ready(tmp_path)
    runner.run(inputs, gold, "held_out", Recorded())
    b = web(inputs, gold)
    f = b.form("/judge")
    key = f.values["seen"][0]
    b.ask("POST", "/judge", {**f.values, "bad": key, "seen": [*f.values["seen"], "never-asked"]})
    assert "never-asked" not in gold.judgements()
    assert runner.waiting_run(gold) and "one is enough to fail the test" in b.ask("GET", "/judge")[1]   # not final yet
    review = b.form("/judge/finish")
    assert review.values["bad"] == [key]
    b.ask("POST", "/judge", {k: v for k, v in review.values.items() if k != "bad"} | {"fine": key, "do": "look"})    # a slip, taken back
    assert gold.judgements()[key] is False and "one is enough" not in b.ask("GET", "/judge")[1]
    b.ask("POST", "/judge", {**review.values, "bad": key})
    assert gold.ledger()[-1]["verdict"] == "FAIL" and runner.waiting_run(gold) is None
    assert ev("x") and "It did not pass." in b.ask("GET", "/")[1]


def test_a_card_she_passed_over_has_no_answer(tmp_path, web):
    inputs, gold = ready(tmp_path)
    run_id = runner.run(inputs, gold, "held_out", Recorded())["run_id"]
    b = web(inputs, gold)
    f = b.form("/judge")
    b.ask("POST", "/judge", f.values)                                  # she pressed the button and ticked nothing
    assert gold.judgements() == {} and b.form("/judge").values["seen"] == f.values["seen"]
    b.ask("POST", "/judge", {**f.values, "fine": f.values["seen"][0], "bad": f.values["seen"][0]})
    assert gold.judgements() == {}                                     # both ticks: that is no answer either
    b.ask("POST", "/judge", {**f.values, "fine": f.values["seen"][0]})
    assert set(gold.judgements().values()) == {False} and len(gold.judgements()) < len(f.values["seen"])
    gold.add_judgements({i.key: False for _, i in runner.to_judge(inputs, gold, run_id)})
    review = b.form("/judge").values
    passed_over = review["fine"][0]
    b.ask("POST", "/judge", {**review, "fine": review["fine"][1:]})    # at the end she takes one answer back and gives none
    assert runner.waiting_run(gold) == run_id and passed_over not in gold.judgements()
    assert b.form("/judge").values["seen"][0] == passed_over
    b.ask("POST", "/judge", {**b.form("/judge").values, "fine": passed_over})
    b.ask("POST", "/judge", b.form("/judge").values)
    last = gold.ledger()[-1]
    n = len(runner.questions(inputs, gold, run_id))
    assert last["verdict"] == "PASS" and last["judgements"] == {"questions": n, "answered": n, "said_wrong": {}}


def test_her_answers_go_to_the_run_the_page_was_about(tmp_path, web):
    inputs, gold = ready(tmp_path)
    held = runner.run(inputs, gold, "held_out", Recorded())["run_id"]
    b = web(inputs, gold)
    f = b.form("/judge")
    runner.run(inputs, gold, "tuning", Recorded())                     # a newer run waits before she presses Save
    assert runner.waiting_run(gold) != held
    assert b.ask("POST", "/judge", {**f.values, "fine": f.values["seen"]})[0] == 303
    assert set(gold.judgements()) == set(f.values["seen"])
    assert b.ask("POST", "/judge", {**f.values, "run": "none"})[0] == 409
    gold.add_judgements({i.key: False for _, i in runner.to_judge(inputs, gold, held)})
    while (waiting := runner.waiting_run(gold)):
        gold.add_judgements({i.key: False for _, i in runner.to_judge(inputs, gold, waiting)})
        last = b.form("/judge").values
        b.ask("POST", "/judge", last)
    before = gold.judgements()
    assert b.ask("POST", "/judge", {**f.values, "bad": f.values["seen"]})[0] == 409 and gold.judgements() == before    # an old tab


# --- nothing she typed is lost, and nobody else gets in ------------------------------------------------------------------


def test_a_refused_change_of_plan_keeps_what_she_typed(tmp_path, web):
    inputs, gold = drafted(tmp_path)
    b = web(inputs, gold)
    form = {**b.form("/story/ferry").values, "ev0_title": ["A long evening at the quay"], "group_first": "1"}
    status, text = b.ask("POST", "/story/ferry", form)
    assert status == 409 and "too late" in text and "A long evening at the quay" in text and 'data-unsaved="1"' in text
    assert gold.gold("ferry") is None
    assert b.ask("POST", "/story/ferry", {**Form(text).values, "do": ["save"]})[0] == 303
    assert gold.gold("ferry").graph.events[0].title == "A long evening at the quay"


def test_a_time_she_marked_wrong_stays_wrong_after_another_mistake(tmp_path, web):
    inputs, gold = drafted(tmp_path, KILN)
    b = web(inputs, gold)
    form = b.form("/story/kiln").values
    at = next(i for i, x in enumerate(KILN.details) if x.ref == d("rewired"))
    status, text = b.ask("POST", "/story/kiln", {**form, f"notime{at}": "1", "ev0_title": [""]})
    assert status == 400
    assert b.ask("POST", "/story/kiln", {**Form(text).values, "ev0_title": ["The kiln"], "do": ["save"]})[0] == 303
    assert [k for k in gold.draft("kiln").graph.links if k.happened_at]
    assert not [k for k in gold.gold("kiln").graph.links if k.happened_at]


def test_the_first_grouping_page_keeps_her_choices_when_one_is_missing(tmp_path, web):
    b = web(*drafted(tmp_path, SATURDAY, group_first=True))
    status, text = b.ask("POST", "/story/saturday", {"do": "blank", "place0": "Event A", "place1": "none", "place3": "Event B"})
    assert status == 400
    values = Form(text).values
    assert [values[f"place{i}"] for i in range(4)] == [["Event A"], ["none"], [""], ["Event B"]]


def test_the_page_is_not_served_on_an_open_network(tmp_path):
    page = Page(*stores(tmp_path), new_token())
    for host in ("0.0.0.0", "192.168.1.20", "100.128.0.1", "::", "::1", "", "athena"):
        with pytest.raises(Refused):
            make_server(page, host, 0)
    refuse_open_network("100.100.1.2")
    make_server(page, "localhost", 0).server_close()


def test_a_large_or_broken_request_is_refused_and_the_address_reaches_no_log(tmp_path, web, capfd):
    b = web(*drafted(tmp_path))
    kind = {"Content-Type": "application/x-www-form-urlencoded"}
    for length in ("5000000", "-1", "many"):
        assert b.ask("POST", "/story/ferry", headers={**kind, "Content-Length": length})[0] == 400
    c = http.client.HTTPConnection("127.0.0.1", b.server.server_address[1], timeout=10)
    c.request("POST", f"/{b.page.token}/story/ferry", b"do=" + bytes([255, 254]), kind)
    assert c.getresponse().status in (400, 409)
    c.close()
    shown = capfd.readouterr()
    assert b.page.token not in shown.out + shown.err and "Traceback" not in shown.err


def test_a_form_that_did_not_arrive_whole_changes_nothing(tmp_path, web):
    inputs, gold = ready(tmp_path)
    runner.run(inputs, gold, "held_out", Recorded())
    gold.add_judgements({i.key: False for _, i in runner.to_judge(inputs, gold, runner.waiting_run(gold))})
    b = web(inputs, gold)
    form = b.form("/judge")
    body = urlencode({**form.values, "bad": form.values["seen"][-1]}, doseq=True).encode()
    assert list(form.values)[-1] == "do"                       # so a cut form does not say "finish" either
    before = gold.ledger()
    with socket.create_connection(("127.0.0.1", b.server.server_address[1]), timeout=10) as s:
        s.sendall(f"POST /{b.page.token}/judge HTTP/1.0\r\nContent-Type: application/x-www-form-urlencoded\r\n"
                  f"Content-Length: {len(body)}\r\n\r\n".encode() + body[:body.rindex(b"&bad=")])
        s.shutdown(socket.SHUT_WR)
        assert b" 400 " in s.recv(4096)
    assert gold.ledger() == before and runner.waiting_run(gold)


def test_a_mistake_keeps_what_she_chose_the_story_for(tmp_path, web):
    b = web(*drafted(tmp_path))
    status, text = b.ask("POST", "/story/ferry", {**b.form("/story/ferry").values, "ev0_title": [""], "part": ["tuning"], "kind": ["two_similar"]})
    values = Form(text).values
    assert status == 400 and (values["part"], values["kind"]) == (["tuning"], ["two_similar"])


def test_an_address_or_length_that_is_none_prints_no_traceback(tmp_path, web, capfd):
    b = web(*drafted(tmp_path))
    with socket.create_connection(("127.0.0.1", b.server.server_address[1]), timeout=10) as s:      # the client library will not send it
        s.sendall(b"POST http://[x HTTP/1.0\r\nContent-Length: 0\r\n\r\n")
        assert b" 404 " in s.recv(4096)
    assert b.ask("POST", "/story/ferry", headers={"Content-Type": "application/x-www-form-urlencoded", "Content-Length": "9" * 5000})[0] == 400
    assert "Traceback" not in capfd.readouterr().err
