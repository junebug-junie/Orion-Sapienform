"""What Prime is shown of its processes, and how its answers are read (issue #5158, tasks D5 and D6)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.prime import agenda as ag
from orion.prime import agenda_acts as aa
from orion.prime.answers import read_answers, read_look, read_steer
from orion.prime.processes import HEADER, ITEMS_SHOWN, LOOKS_SHOWN, SECTION_MAX, THREADS_SHOWN, ProcessInputs, Shown, process_lines, refs_to_open
from orion.prime.state import PrimeStateV1
from orion.prime.tests.test_prime_agenda import H, T0, admit, finding, item, say, thread
from orion.prime.thought import CommissionLookMoveV1, FrameInputs, SteerMoveV1, apply_answer, build_frame, parse_answer, system_prompt
from orion.schemas.agenda import AgendaFindingV1, CommissionedLookReportV1, CommissionedLookV1

CENSUS = {"regions_unread": None, "organ": {"regions": 22, "looked_at": 10, "counts": {"steady": 8, "not_calibrated": 2}, "unavailable": []}}


def look(rid="r1", **kw):
    return CommissionedLookV1(**{"request_id": rid, "start_ref": "want:charger", "domain": "intention", "why": "where did it go", "asked_at": T0,
                                 "thought_id": "th1", **kw})


def row(work_id="w1", state="done", **kw):
    return {"work_id": work_id, "domain": "memory", "start_ref": "want:charger", "state": state, "reason": None, "steps": 2, "steps_max": 6,
            "found": 0 if state == "done" else None, **kw}


def full(**kw):
    """Everything was read, and there is something in every part."""
    base = dict(agenda=admit(finding("a")), warm=["want:charger"], labels={"want:charger": "get the charger back"}, looks=[row()], census=CENSUS, regions=[],
                body=[{"series_id": "cabinet", "rows": 3, "nats": 0.1}])
    return ProcessInputs(**{**base, **kw})


def text(**kw):
    lines, shown = process_lines(full(**kw), T0)
    return "\n".join(lines), shown


# --- the section


def test_each_part_that_could_not_be_read_says_so_and_is_never_empty_or_calm():
    lines, shown = process_lines(ProcessInputs(warm_error="timeout", looks_error="db down", census_error="503", regions_error="503", body_error="no dsn",
                                               agenda_error="it does not parse"), T0)
    for part in ("WARM NOW: could not be read (timeout)", "UNDER WAY: could not be read (db down)", "SINCE YOUR LAST THOUGHT: could not be read",
                 "NEXT: could not be read", "THREADS FORMING: your agenda could not be read (it does not parse)", "MESH: could not be read (503)",
                 "which regions stay changed could not be read", "BODY: could not be read (no dsn)"):
        assert any(part in x for x in lines), part
    assert not any(w in "\n".join(lines) for w in ("nothing", "calm", "no look"))
    assert not shown.threads


def test_each_part_with_nothing_in_it_says_that():
    got, _ = text(agenda=ag.new_agenda(T0), warm=[], looks=[], body=[])
    for part in ("WARM NOW: nothing", "no look is running", "no look ended", "no look is in line", "no thread is open", "WAITING ON YOU: nothing",
                 "no sensor series has been forecast"):
        assert part in got, part


def test_a_warm_ref_that_did_not_open_is_counted_and_not_offered():
    got, shown = text(warm=["want:charger", "graph_node:hidden"])
    assert "get the charger back [want:charger] (1 more could not be opened here)" in got
    assert "graph_node:hidden" not in got and "graph_node:hidden" not in shown.refs


def test_looks_are_told_by_what_they_do():
    got, _ = text(looks=[row("w1", "running", steps=2), row("w2", "requested"), row("w3", found=2), row("w4"), row("w5", "failed", reason="gave up"),
                         row("w6", "refused")])
    under, rest = got.split("SINCE YOUR LAST THOUGHT")
    assert "step 3 of 6" in under
    ended, next_ = rest.split("\nNEXT")
    assert "(3 looks ended, 1 of them found nothing; 1 request was turned away)" in ended and "found 2" in ended and "failed: gave up" in ended
    assert next_.count("memory explorer") == 1


def test_a_look_that_an_answer_opened_says_so_and_goes_first():
    """Orion asked (PR #5853) for a place to read what their steering did. The look a direction opened is marked on its own line."""
    got, _ = text(looks=[row("w1", "done"), row("w2", "done", by_direction=True, start_ref="want:charger")])
    lines = [ln for ln in got.splitlines() if "explorer: from" in ln]
    assert "opened because an answer said to look somewhere first" in lines[0] and "opened because" not in lines[1]
    assert "opened because" not in text(looks=[row("w1", "done", by_direction=False)])[0]


def test_a_look_prime_asked_for_carries_its_request_id_in_every_state():
    a, _ = ag.commission(admit(finding("a")), look(), T0)
    got, shown = text(agenda=a, looks=[])
    assert "request_id r1" in got and "no explorer has taken it yet" in got
    assert shown.requests == {"r1"} and next(i.item_id for i in a.items if i.kind == "request") in shown.items
    a = ag.hear_looks(a, [CommissionedLookReportV1(request_id="r1", state="admitted", work_id="w9", at=T0)], T0)
    got, shown = text(agenda=a, looks=[row("w9", "running")])
    assert "the look you asked for (request_id r1)" in got and got.count("r1") == 1
    a = ag.hear_looks(a, [CommissionedLookReportV1(request_id="r1", state="refused", reason="chain is full", at=T0)], T0)
    assert "was refused: chain is full" in text(agenda=a, looks=[])[0]


def test_a_ripe_thread_comes_first_and_support_that_does_not_count_says_why():
    a = admit(finding("a"), finding("b"), finding("mine", started_by_prime=True), finding("new", ["m:9"], kind="contradiction"))
    t = thread(a, "a")
    got, shown = text(agenda=a, woke_thread=t.thread_id)
    threads = got.split("THREADS FORMING")[1]
    assert threads.index(t.thread_id) < threads.index(thread(a, "new").thread_id)
    assert "ready for you: two sources that do not depend on each other, and it started this thought" in threads
    assert "Support: 2; not counted: 1 from a look you asked for" in threads
    assert "4 findings with no answer yet, 1 thread ready" in threads
    assert t.thread_id in shown.threads and item(a, "b").item_id in shown.items


def test_a_finding_is_told_in_words_and_never_as_a_bare_id():
    one, two, by = "memory_episode:0026ede6-d600-5bea-a825-9eab7c23827c", "memory_episode:a4cba5db-2599-5a4e-b499-ae23a365b7bc", "referent:referent-68be566b-ca77"
    a = admit(finding("a", [one, by, two], label=f"{one} and {two} are joined through {by}"), held={one})
    assert {one, two, by} <= set(refs_to_open(a))
    got = text(agenda=a, labels={one: "the dock was moved", by: "charger"})[0].split("THREADS FORMING")[1]
    line = next(x for x in got.splitlines() if "item_id" in x)
    assert "“the dock was moved” and memory episode a4cba5db are joined through “charger”" in line and one not in line
    assert f"the dock was moved [{one}]" in got       # the ref to copy stays whole


def test_findings_are_cut_only_when_the_section_is_full():
    long = "a-thing-with-a-name-as-long-as-a-real-id"
    about = [[f"t:{n}-{m}-{long}" for m in range(3)] for n in range(THREADS_SHOWN)]
    words = {r: "w" * 300 for refs in about for r in refs}
    few, _ = text(agenda=admit(finding("f", about[0], kind="contradiction", label="x" * 300)), labels=words)
    assert "x" * 250 in few
    many = admit(*(finding(f"f{n}-{k}", about[n], kind="contradiction", label="x" * 300) for n in range(THREADS_SHOWN) for k in range(ITEMS_SHOWN)))
    looks = [row(f"w{n}", "failed", reason="r" * 300) for n in range(9)]
    got, shown = text(agenda=many, labels=words, looks=looks, warm=list(words))
    assert len(HEADER) + 1 + len(got) <= SECTION_MAX and "x" * 250 not in got and "x" * 100 in got
    assert len(shown.threads) == THREADS_SHOWN and len(shown.items) == THREADS_SHOWN * ITEMS_SHOWN


def test_what_is_left_out_is_counted_and_can_not_be_answered():
    a = admit(*(finding(f"f{n}", [f"t:{n}"], kind="contradiction") for n in range(THREADS_SHOWN + 2)),
              *(finding(f"g{n}", ["t:0"], kind="contradiction") for n in range(ITEMS_SHOWN + 1)))
    got, shown = text(agenda=a)
    assert len(shown.threads) == THREADS_SHOWN and "(2 more threads" in got
    assert "older ones are not shown" in got and len(shown.items) < len(a.items)
    hidden = next(t for t in a.threads if t.thread_id not in shown.threads)
    _, refused = ag.answer(a, read_answers([{"thread_id": hidden.thread_id, "action": "keep"}], shown, thought_id="th", at=T0)[0],
                           shown_threads=shown.threads, shown_items=shown.items, now=T0)
    assert "not shown" in refused[0].why


def test_what_made_a_thread_ripe_is_printed_before_newer_findings():
    against = finding("against", ["want:charger", "m:1"], kind="contradiction")
    a = admit(against, held={"want:charger"})
    a = ag.admit(a, [against, *(finding(f"n{n}", found_at=T0 + n * H, started_by_prime=True) for n in range(1, 5))], held={"want:charger"}, now=T0 + 5 * H)
    assert thread(a, "against").ripe_reason == "thread:contradiction"
    got, shown = text(agenda=a)
    assert "finding against" in got and item(a, "against").item_id in shown.items


def test_what_was_cut_from_a_list_was_not_shown():
    rows = [row(f"w{n}", "requested", start_ref=f"m:{n}") for n in range(LOOKS_SHOWN + 3)]
    got, shown = text(looks=rows)
    assert "(3 more)" in got and "m:0" in shown.refs and f"m:{LOOKS_SHOWN}" not in shown.refs


def test_findings_that_were_never_read_are_not_an_empty_agenda():
    got, _ = text(agenda=ag.new_agenda(T0), findings_error="timeout", findings_read=False)
    assert "no thread is open that is known of" in got and "WAITING ON YOU: nothing that is known of, and the newest findings were not read" in got


def test_a_region_that_stays_changed_is_named_and_a_silent_sensor_is_missing_not_calm():
    old = (T0 - 30 * H).isoformat()
    regions = [{"region_id": "chronicle:a", "last_look": {"status": "changed", "changed_since": old}},
               {"region_id": "chronicle:b", "last_look": {"status": "changed", "changed_since": (T0 - H).isoformat()}},
               {"region_id": "chronicle:c", "last_look": {"status": "stable", "changed_since": old}}]
    got, _ = text(regions=regions, body=[{"series_id": "ok", "rows": 1, "nats": 0.1}, {"series_id": "quiet", "rows": 0, "nats": None},
                                         {"series_id": "hot", "rows": 1, "nats": 9.0}, {"series_id": "blank", "rows": 2, "nats": None}])
    assert "changed for more than a day: chronicle:a for 30 h" in got and "chronicle:b" not in got and "chronicle:c" not in got
    assert "8 steady, 2 not calibrated" in got
    assert "4 sensor series in 6 h. 1 calm, 1 surprising (hot), 1 missing (quiet), 1 with no figure" in got


def test_the_frame_and_the_prompt_have_the_section_only_when_they_should():
    lines, _ = process_lines(full(), T0)
    frame = build_frame(PrimeStateV1(), FrameInputs(now=T0, processes=lines))
    assert "WHAT YOUR PROCESSES ARE DOING:\nWARM NOW" in frame
    assert "WHAT YOUR PROCESSES" not in build_frame(PrimeStateV1(), FrameInputs(now=T0))
    with_, without = system_prompt(None, processes=True), system_prompt(None)
    assert '"threads": [] |' in with_ and with_.index('"threads": [] |') < with_.index('"move": null | {"kind": "curiosity_focus"')
    assert "commission_look" in with_ and "commission_look" not in without and '"threads"' not in without


def test_agenda_wake_frame_and_prompt_do_not_hide_ready_threads_or_moves():
    """Live 2026-12-17..12-20 regression (issue #5158): 8/8 agenda wakes had 0 thread answers.
    Explorer chains close in ~0.4s so 178/178 open items had prime_answer='none_before_close',
    WHAT CHANGED printed '(nothing)', and SYSTEM_PROMPT still said 'The one move you have today'."""
    a = admit(finding("a", chain_closed=True), finding("b", chain_closed=True))
    t = thread(a, "a")
    assert all(i.state == "open" and i.prime_answer == "none_before_close" for i in a.items)

    lines, shown = process_lines(full(agenda=a, woke_thread=t.thread_id), T0)
    section = "\n".join(lines)
    assert t.thread_id in shown.threads
    # Open findings whose explorer chain closed before Prime saw them are still open to answer:
    # they must not be stamped as closed in THREADS FORMING (prime_answer stays none_before_close in data).
    assert "its work closed before any answer" not in section

    # On an agenda wake (no pending_changes), WHAT CHANGED names the waking thread instead of "(nothing)".
    frame = build_frame(PrimeStateV1(), FrameInputs(now=T0, processes=lines, woke_thread=t.thread_id))
    what_changed = frame.split("WHAT CHANGED SINCE YOUR LAST THOUGHT:\n", 1)[1].split("\n\n", 1)[0]
    assert "(nothing)" not in what_changed
    assert f"explorer thread {t.thread_id} became ready and started this thought" in what_changed

    # With processes on, the top checklist and reply template advertise threads and extra move kinds
    # instead of claiming curiosity_focus is "The one move you have today".
    prompt = system_prompt({"curiosity": ("slow", "quicken")}, events=True, take_on=True, experiences=True,
                           needs=True, evidence_clock=True, contest=True, stretch=True, processes=True)
    assert "The one move you have today:" not in prompt
    assert "One kind of move you have:" in prompt
    assert "3. choose at most one move (curiosity_focus, regulate, take_on, commission_look, steer), or none;" in prompt
    assert "5. check WHAT YOUR PROCESSES ARE DOING:" in prompt
    # Without any shown region_id item, the template and checklist omit "accept" (which would be refused).
    assert '"action": "keep" | "set_aside" | "join" | "split"' in prompt
    assert '"split" | "accept"' not in prompt
    # Keep the reply template's closing brace shape intact (#3425).
    reply_start = prompt.index("Reply with ONE JSON object")
    reply_template = prompt[reply_start:prompt.index("\n\n", reply_start)]
    assert reply_template.rstrip().endswith('"id": "..."}]}}')

    # When at least one shown finding has a region_id, accept is advertised in both step 5 and the template.
    with_accept = system_prompt({"curiosity": ("slow", "quicken")}, processes=True, accept_threads=True)
    assert '(keep, set_aside, join, split, or accept)' in with_accept
    assert '"action": "keep" | "set_aside" | "join" | "split" | "accept"' in with_accept


# --- the answers


SHOWN = Shown(threads={"t1", "t2"}, items={"i1"}, refs={"want:charger", "m:1"}, requests={"r1"}, at=T0)


def test_the_reply_template_shows_a_thread_answers_ref_fields_and_they_are_read():
    """Replay of 7 real agenda wakes on the live model (2026-12-23): with the fields only in the paragraph, 0 of 35 thread answers carried
    directions; with the two ref fields in the reply template, 10 of 21. So the template must show them, with and without accept."""
    fields = '"reason": "...", "prefer_refs": [], "avoid_refs": []}],'
    for prompt in (system_prompt(None, processes=True), system_prompt(None, processes=True, accept_threads=True)):
        reply = prompt[prompt.index("Reply with ONE JSON object"):]
        line = next(ln for ln in reply.splitlines() if '"threads": [] |' in ln)
        assert line.rstrip().endswith(fields), line
        # Not "domains": Prime is not shown the domain of a thread's starts, and a domain list takes the starts outside it out of the draw
        # (see the next test). In the same replay 23 of the 37 answers that gave domains cut a start of their own thread.
        assert '"domains"' not in line
    # So the reader leaves a domain list out of a thread answer and says so. The answer itself stands.
    [a], problems = read_answers([{"thread_id": "t1", "action": "keep", "reason": "stays", "domains": ["memory"]}], SHOWN, thought_id="th", at=T0)
    assert (a.action, a.domains) == ("keep", []) and len(problems) == 1 and "domains is not taken on a thread answer" in problems[0]
    # An answer shaped like the template is read with its directions. A ref that was not shown is left out and told; the answer stands.
    raw = [{"thread_id": "t1", "action": "keep", "reason": "stays", "prefer_refs": ["m:1", "made:up"], "avoid_refs": []}]
    [a], problems = read_answers(raw, SHOWN, thought_id="th", at=T0)
    assert (a.action, a.prefer_refs, a.avoid_refs, a.domains) == ("keep", ["m:1"], [], [])
    assert len(problems) == 1 and "made:up" in problems[0]
    # Copied as it stands, with empty lists, it is the plain answer and tells the explorers nothing.
    [plain], problems = read_answers([{"thread_id": "t1", "action": "keep", "reason": "stays", "prefer_refs": [], "avoid_refs": []}], SHOWN, thought_id="th", at=T0)
    assert not problems and not (plain.prefer_refs or plain.avoid_refs or plain.domains)


def test_a_domain_list_on_a_keep_takes_the_threads_own_start_out_of_the_draw():
    """Why Prime's thread answers carry no "domains": the limit is on the starts too, and an empty list later does not lift it. The agenda rule
    itself stays, for Juniper's answers and for the steer move."""
    from orion.exploration.direction import Start, allowed_starts
    a = admit(finding("a"))
    t = thread(a, "a")
    start = next(i.start_ref for i in a.items if i.thread_id == t.thread_id)
    starts = [Start(ref=start, domain="intention", first_at=T0, changed_at=T0)]
    kept, refused = ag.answer(a, [ag.AgendaAnswerV1(action="keep", thread_id=t.thread_id, reason="stays", domains=["memory"], at=T0, by="prime")],
                              shown_threads=None, shown_items=None, now=T0)
    assert not refused and allowed_starts(kept, starts, named_at={}) == []
    again, refused = ag.answer(kept, [ag.AgendaAnswerV1(action="keep", thread_id=t.thread_id, reason="stays", at=T0 + timedelta(minutes=5), by="prime")],
                               shown_threads=None, shown_items=None, now=T0 + timedelta(minutes=5))
    assert not refused and allowed_starts(again, starts, named_at={}) == []
    assert allowed_starts(a, starts, named_at={}) == starts


def test_a_ref_in_both_lists_is_left_out_of_both_and_the_answer_is_still_carried_out():
    """The agenda refuses a whole answer that prefers and avoids one thing, so a keep was lost to it. The reader now drops that ref and says so."""
    raw = [{"thread_id": "t1", "action": "keep", "reason": "stays", "prefer_refs": ["m:1", "want:charger"], "avoid_refs": ["m:1"]}]
    [a], problems = read_answers(raw, SHOWN, thought_id="th", at=T0)
    assert (a.action, a.prefer_refs, a.avoid_refs) == ("keep", ["want:charger"], [])
    assert len(problems) == 1 and "in both prefer_refs and avoid_refs" in problems[0] and "m:1" in problems[0]
    agenda = admit(finding("a"))
    t = thread(agenda, "a")
    real = a.model_copy(update={"thread_id": t.thread_id, "prefer_refs": [], "avoid_refs": []})
    assert not ag.answer(agenda, [real], shown_threads=None, shown_items=None, now=T0)[1]
    both = real.model_copy(update={"prefer_refs": ["m:1"], "avoid_refs": ["m:1"]})
    assert "both prefers and avoids" in ag.answer(agenda, [both], shown_threads=None, shown_items=None, now=T0)[1][0].why


@pytest.mark.parametrize("raw", [
    [{"thread_id": "t1", "action": "keep", "reason": "stays"}],
    {"thread_id": "t1", "action": "keep", "reason": "stays"},
    {"t1": {"action": "keep", "reason": "stays"}},
    {"answers": [{"thread_id": "[t1]", "action": "Keep", "reason": "stays"}]},
    [{"answer": {"thread_id": "t1", "action": "keep", "reason": "stays"}}],
])
def test_one_answer_is_read_in_each_shape_the_model_writes_it(raw):
    [a], problems = read_answers(raw, SHOWN, thought_id="th", at=T0)
    assert (a.thread_id, a.action, a.reason, a.by, a.thought_id) == ("t1", "keep", "stays", "prime", "th") and not problems


def test_one_bad_answer_does_not_lose_the_others_and_is_told():
    raw = ["keep it", {"thread_id": "t1", "action": "love"}, {"thread_id": "t1", "action": "stop", "reason": "x"}, {"thread_id": "t1", "action": "split", "item_ids": ["i1", 7]},
           {"thread_id": "t2", "action": "set-aside", "reason": "known", "avoid_refs": ["m:1", "made:up"], "domains": ["Memory", "moon"]}]
    [a], problems = read_answers(raw, SHOWN, thought_id="th", at=T0)
    assert (a.action, a.avoid_refs, a.domains) == ("set_aside", ["m:1"], [])
    assert len(problems) == 6
    for word in ("could not be read", "'keep', 'set_aside'".replace("'", ""), "a move of its own", "a finding that could not be read", "made:up",
                 "domains is not taken on a thread answer"):
        assert any(word in p for p in problems), word


def test_a_whole_answer_under_one_key_is_still_read_and_an_odd_move_is_refused_not_lost():
    answer, err = parse_answer({"response": {"reading": "quiet", "threads": [{"thread_id": "t1", "action": "keep"}], "move": {"kind": "investigate", "q": 1}}})
    assert err is None and answer.reading == "quiet" and answer.threads and answer.move is None
    applied = apply_answer(PrimeStateV1(), answer, now=T0, arc_ids=[], focus_pending=False)
    assert applied.move is None and "'investigate' is not a move you have" in applied.move_refusal
    answer, err = parse_answer({"reading": "quiet", "move": {"kind": "curiosity_focus", "question": ""}})
    assert err is None and "curiosity_focus move could not be read" in answer.move_unread
    assert parse_answer({"reading": "x", "move": {"kind": "none"}})[0].move_unread is None


@pytest.mark.parametrize("bad", [{"concerns": None}, {"concerns": {"add": None}}, {"concerns": "none"}, {"concerns": {"add": [{"text": ""}]}},
                                 {"concerns": {"keep": [{"concern_id": "c1"}], "drop": ["c2"]}}, {"reading": None}, {"reading": ["x"]}])
def test_an_odd_concern_or_reading_does_not_lose_the_answers(bad):
    answer, err = parse_answer({"reading": "quiet", "threads": [{"thread_id": "t1", "action": "keep"}], **bad})
    assert err is None and answer.threads == [{"thread_id": "t1", "action": "keep"}]
    if isinstance(bad.get("concerns"), dict) and "keep" in bad["concerns"]:
        assert answer.concerns.keep == ["c1"] and answer.concerns.drop[0].concern_id == "c2"
    told = apply_answer(PrimeStateV1(), answer, now=T0, arc_ids=[], focus_pending=False).warnings
    assert any("could not be read" in w for w in told) is (bad.get("concerns") == "none" or bad.get("concerns") == {"add": [{"text": ""}]})


def test_a_move_on_the_agenda_is_refused_when_the_agenda_can_not_be_read():
    answer, _ = parse_answer({"reading": "q", "move": {"kind": "commission_look", "start_ref": "want:charger", "why": "w"}})
    assert "could not be read" in apply_answer(PrimeStateV1(), answer, now=T0, arc_ids=[], focus_pending=False).move_refusal
    asked = []
    ok = apply_answer(PrimeStateV1(), answer, now=T0, arc_ids=[], focus_pending=None, agenda_move_check=lambda m: asked.append(m))
    assert ok.move is not None and ok.move_refusal is None and asked == [answer.move]


def test_a_look_starts_only_from_a_ref_the_frame_showed():
    def read(**kw):
        return read_look(CommissionLookMoveV1(**{"kind": "commission_look", "start_ref": "[want:charger]", "why": "w", **kw}), SHOWN, thought_id="th", at=T0,
                         held={"c1"}, added=["c2"])
    got, why, left = read(prefer_refs=["m:1", "m:2"], thread_id="t1", concern_id="c1")
    assert (got.start_ref, got.domain, got.prefer_refs, got.thread_id, got.concern_id) == ("want:charger", "intention", ["m:1"], "t1", "c1")
    assert why is None and "m:2" in left[0]
    assert read(start_ref={"kind": "want", "id": "charger"})[0].start_ref == "want:charger"
    assert read(concern_id="c9")[0].concern_id is None
    for bad in ({"start_ref": "m:2"}, {"start_ref": None}, {"why": " "}, {"thread_id": "t9"}):
        assert read(**bad)[0] is None and read(**bad)[1], bad


def test_a_steer_names_one_thing_the_frame_showed():
    def read(**kw):
        return read_steer(SteerMoveV1(**{"kind": "steer", "action": "stop", "reason": "enough", **kw}), SHOWN, thought_id="th", at=T0)
    assert read(thread_id="t1")[0].thread_id == "t1"
    assert read(request_id="prime_request:r1")[0].applies_to == ["prime_request:r1"]
    for bad in ({}, {"thread_id": "t1", "request_id": "r1"}, {"thread_id": "t9"}, {"request_id": "r9"}, {"thread_id": "t1", "action": "keep"}):
        assert read(**bad)[0] is None and read(**bad)[1], bad


# --- what the two moves are graded on


def test_a_look_is_graded_on_what_came_back_and_not_before_it_ended():
    a, _ = ag.commission(ag.new_agenda(T0), look(), T0)
    assert aa.look_outcome(a, a.looks[0], T0) is None
    done = ag.hear_looks(a, [CommissionedLookReportV1(request_id="r1", state="done", at=T0)], T0)
    assert aa.look_outcome(done, done.looks[0], T0 + timedelta(minutes=5)) is None
    assert aa.look_outcome(done, done.looks[0], T0 + aa.SETTLE_AFTER) == (False, "the look from want:charger found nothing")
    found = ag.admit(done, [finding("f", request_id="r1", started_by_prime=True)], held=(), now=T0)
    assert aa.look_outcome(found, found.looks[0], T0)[0] is True
    no = ag.hear_looks(a, [CommissionedLookReportV1(request_id="r1", state="refused", reason="no room", at=T0)], T0)
    assert aa.look_outcome(no, no.looks[0], T0) == (False, "the look from want:charger was refused: no room")


def test_a_stop_succeeds_when_the_work_is_over_and_a_steer_when_something_new_came():
    a = admit(finding("a"))
    stopped, _ = say(a, "stop", thread(a, "a"), reason="enough", thought_id="th")
    [d] = aa.steers(stopped, T0)
    assert aa.steer_outcome(stopped, d, set()) is None
    assert aa.steer_outcome(stopped, d, {"chain-a"})[0] is True
    wide, _ = say(a, "widen", thread(a, "a"), thought_id="th")
    [d] = aa.steers(wide, T0)
    assert aa.steer_outcome(wide, d, {"chain-a"}) is None
    later = ag.admit(wide, [finding("b", found_at=T0 + H)], held=(), now=T0 + H)
    assert aa.steer_outcome(later, d, set())[0] is True
    assert aa.steers(wide, T0 + 80 * H) == []
