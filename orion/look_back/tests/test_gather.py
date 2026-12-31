"""The sheet: what it says, and what it can never say (orion/look_back/gather.py). Every record here is invented."""
from __future__ import annotations

import asyncio
import inspect
import re
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from orion.curiosity import self_now_gather
from orion.look_back import core, gather as g
from orion.look_back.tests.fake import NOW, Life, act
from orion.temporal_self.sources import REPLICA_ACTORS


def sheet(a, **rows):
    return asyncio.run(g.build_sheet(Life([a], rows=rows.get("rows")).fetch, a, now=NOW))


def test_no_statement_selects_a_mark_or_a_blind_column():
    text = "\n".join(v for k, v in vars(g).items() if k.endswith("_SQL") and isinstance(v, str))
    for banned in ("outcome_value", "predicted", "surprise", "test_before", "realized_nats", "act_downstream_use", "situation",
                   "chosen_market_rank", "experience_shown_shuffle", "n_moved", "SELECT *", "error"):
        assert banned not in text, banned
    # NOT LIKE for a want and for a plan act stand in the statement that finds acts.
    assert "NOT LIKE 'want:%%'" in g.ELIGIBLE_SQL and f"NOT LIKE '{g.PLAN_PREFIX}%%'" in g.ELIGIBLE_SQL
    assert re.findall(r"\('([\w.]+)', '(\w+)'\)", g.ELIGIBLE_SQL) == [tuple(k) for k in core.FAMILIES]
    assert not {a for a, _ in core.FAMILIES} & set(REPLICA_ACTORS)
    assert "random" not in g.ELIGIBLE_SQL.lower()          # the draw is seeded in code, so a retry can repeat it


def test_the_words_kept_back_from_the_market_are_told_from_their_own_place():
    assert g.HELD_BACK_SUFFIX == self_now_gather.HELD_BACK_SUFFIX
    a = act(1)
    s = sheet(a, rows={g.CONCERN_WORDS_SQL: [{"text": f"a promise: {g.HELD_BACK_SUFFIX}", "detail": "I said I would water the fern."}]})
    assert s.meant == "I said I would water the fern."


def test_a_concern_is_shown_whole_with_when_it_closed():
    long = "Find out whether the greenhouse heater should stay on through the coldest week of the year. " * 12
    s = sheet(act(1), rows={g.CONCERN_WORDS_SQL: [{"text": long, "detail": None}]})
    assert s.meant == long.strip() and s.came.startswith("It closed on 2027-03-15 18:00 UTC")
    assert sheet(act(1, closed_at=None, outcome_note=None)).came == "It is still open.\nNo run was started for it."


def real_notes():
    """(a close note as each of Prime's writers builds it, what of it Orion wrote). The writers are run, not copied."""
    from orion.prime.acts import concern_act, lapse_concerns, settle_concern
    from orion.prime.decide import COULD_NOT_NOTE, UNDECIDED_NOTE
    from orion.prime.found import let_go_note, with_found
    from orion.prime.state import PrimeConcernV1, PrimeStateV1, observe

    held = PrimeConcernV1(concern_id="k1", text="the lemon tree", opened_at=NOW, act_opened_at=NOW, last_evidence_at=NOW)
    state = PrimeStateV1(concerns=[held])
    assert concern_act("k1").actor == "prime"
    settled = settle_concern(state, "k1", arm="treated", produced=True, now=NOW, note="answered in a chat turn c-1")[0]
    lapsed = lapse_concerns(state, NOW + timedelta(days=40))
    faded = observe(state, SimpleNamespace(body_ok=False, binding=None), NOW + timedelta(days=40))
    code = [s.concern_record[-1].note for s in (settled, lapsed, faded)]
    assert [n.split(":")[0] for n in code] == ["settled", "lapsed", "faded"]
    return [*((n, None) for n in code), (UNDECIDED_NOTE.format("2 hours"), None), (COULD_NOT_NOTE.format("2 hours"), None),
            ("displaced: by k2; score 0.10 held vs 0.40 new; it lost its place", None), ("dropped: dream 2027-03-14: quiet for days", None),
            ("aged out: its 24 h horizon passed; not taken on", None), ("completed", None), ("failed: TimeoutError: no reply", None),
            ("unused: output was observable, no other organ used it before horizon", None), (None, None), ("", None),
            (let_go_note("The frost is over. I trust the roots."), "The frost is over. I trust the roots."),
            (let_go_note(""), None), (let_go_note("  \n"), None), (let_go_note("Two lines.\nThe second."), "Two lines.\nThe second."),
            (with_found("carried by run r1", "a cracked pane", 900), "a cracked pane"), (with_found("carried by run r1", None, 900), None)]


@pytest.mark.parametrize("n", range(19))
def test_a_close_note_gives_the_sheet_orions_own_words_and_never_how_code_judged(n):
    note, own = real_notes()[n]
    came = sheet(act(1, outcome_note=note)).came.removesuffix("\nNo run was started for it.")
    first, _, rest = came.partition("\n")
    assert first == "It closed on 2027-03-15 18:00 UTC. How code judged that is left out here."
    assert rest == (f"What you wrote when it closed: {own}" if own else "")


def test_only_the_two_builders_put_orions_words_in_a_note():
    """A second writer behind the same prefix would let code's words pass as Orion's."""
    root = Path(g.__file__).resolve().parents[2]
    text = {p: p.read_text(encoding="utf-8") for d in ("orion/prime", "services/orion-mind/app") for p in (root / d).rglob("*.py")
            if "/tests/" not in str(p) and "/evals/" not in str(p)}
    assert len(real_notes()) == 19 and len(text) > 20
    writes = [p.name for p, t in text.items() if re.search(r'f"\{(?:CONCERN_OUTCOME_DROPPED_PREFIX|LET_GO_PREFIX)\} \{|f"dropped unresolved', t)]
    assert writes == ["found.py"]


@pytest.mark.parametrize("text", [
    "realized_nats came to 0.4 here", "The outcome value was 1", "outcome_value=1.0", "It moved 2.1 nats", "unused: nobody read it",
    "It says no other organ used it", "predicted: 0.7", "score of the run: 12", "surprisal was high", "test_before=x"])
def test_a_sentence_about_a_mark_is_left_out_and_said_to_be(text):
    out = g.without_marks(f"I read about moss. {text}. Then I stopped.")
    assert not g.has_mark(out) and "I read about moss." in out and "Then I stopped." in out and g.LEFT_OUT in out


@pytest.mark.parametrize("text", ["I used the moss book.", "It was unused land.", "What a surprise.", "Nobody predicted rain."])
def test_ordinary_words_stay(text):
    assert g.without_marks(text) == text


def test_records_after_are_in_time_order_numbered_without_marks_and_keep_their_ids():
    a = act(1, "curiosity")
    late, early = NOW - timedelta(days=1), NOW - timedelta(days=3)
    s = sheet(a, rows={
        g.JOURNAL_AFTER_SQL: [
            {"entry_id": "j2", "created_at": late, "title": "Later", "body": "Run r1 made me think of ferns."},
            {"entry_id": "j1", "created_at": early, "title": "Moss", "body": "I went back to r1 today."},
            {"entry_id": "j3", "created_at": early, "title": "Marks", "body": "r1 had realized_nats 0.0"}],
        g.LINKS_SQL: [{"act_id": "act_0000ffff", "actor": "prime", "verb": "predict", "opened_at": late, "kind": "cites"}]})
    assert [r.n for r in s.after] == [1, 2, 3]
    assert [r.ref for r in s.after] == ["journal:j1", "act:act_0000ffff", "journal:j2"]
    assert not any(g.has_mark(r.text) for r in s.after)


@pytest.mark.parametrize("family,sql,reason", [
    ("concern", g.CONCERN_WORDS_SQL, "concern_no_words"), ("curiosity", g.JOURNAL_BY_REF_SQL, "curiosity_no_writeup"),
    ("message", g.MESSAGE_SQL, "message_no_text"), ("painting", g.PICTURE_SQL, "painting_no_picture")])
def test_an_act_with_nothing_to_show_is_refused_with_its_reason(family, sql, reason):
    with pytest.raises(g.NoFacts, match=reason):
        sheet(act(1, family), rows={sql: []})


@pytest.mark.parametrize("kw", [{"actor": sorted(REPLICA_ACTORS)[0]}, {"goal_ref": "want:w1"}, {"object_ref": f"{g.PLAN_PREFIX}x"},
                                {"actor": "prime", "verb": "ask"}])
def test_an_act_that_may_not_be_asked_about_never_gets_a_sheet(kw):
    with pytest.raises(g.NoFacts, match="not_an_act"):
        sheet(act(1, **kw))


def test_every_family_makes_a_sheet_that_says_code_found_what_came_after():
    for family in ("concern", "curiosity", "message", "painting"):
        text = core.sheet_text(sheet(act(1, family)))
        assert "it does not say this act caused them" in text and "found no records" in text
        assert not g.has_mark(text)


def test_the_module_only_reads():
    text = inspect.getsource(g).upper()
    assert not any(w in text for w in ("INSERT INTO", "DELETE FROM", "UPDATE "))


PULL = "https://github.com/some/repo/pull/71"
WORKED = [{"act_id": "act_take", "actor": "prime", "correlation_id": None, "closed_at": NOW - timedelta(days=4), "outcome_note": None},
          {"act_id": "act_run", "actor": "durable.intention", "correlation_id": "corr-run", "closed_at": NOW - timedelta(days=4), "outcome_note": "completed"}]


def worked(note, **rows):
    """The page of a concern whose take-on closed with ``note``."""
    return sheet(act(1), rows={g.CARRIED_SQL: [{**WORKED[0], "outcome_note": note}, WORKED[1]], **{getattr(g, k): v for k, v in rows.items()}})


def test_a_concern_shows_the_letter_and_the_words_its_run_left_and_never_how_code_counted_it():
    at = NOW - timedelta(days=4)
    s = worked("carried: the reply is stored for my next daily letter (tool calls in that run: 32) | found: The lemon tree has new buds.",
               LETTER_REPLY_SQL=[{"correlation_id": "corr-run", "stored_at": at, "reply_text": "Long reply.", "letter_date": "2027-03-16",
                                  "letter_at": at + timedelta(hours=9), "emailed_at": at + timedelta(hours=10)}])
    text = core.sheet_text(s)
    assert [r.ref for r in s.after] == ["act:act_take", "letter_input:corr-run", "day_letter:2027-03-16"]
    assert '"The lemon tree has new buds."' in text and "mailed to Juniper on 2027-03-17 03:00 UTC" in text
    assert not re.search(r"carried|tool calls|32|completed|No run was started", text)


@pytest.mark.parametrize("note,said", [
    ("nothing to fix: The hinge was already oiled.", "The hinge was already oiled."), ("blocked: The key is missing.", "The key is missing."),
    ("verified fixed: It swings.", "It swings."), ("not deployed (attempt 2): The old door hangs there.", "The old door hangs there."),
    ("carried: x | found: (no FOUND line; the reply begins:) I looked at the hinge.", "I looked at the hinge."),
    ("project step closed produced=1 artifact=abc note='commit: \"x\"'", ""), ("unclear: it said nothing to fix, but 0 of 3 parts were read", ""),
    ("not deployed (attempt 1): it said fixed, but no service is known to run the files it changed", ""), ("blocked: no reason given", ""), ("carried: the reply is stored", ""), (None, "")])
def test_only_orions_words_are_taken_from_the_end_of_a_run(note, said):
    assert g.end_words(note) == said
    s = worked(note)
    assert [r.text for r in s.after] == ([f'What you wrote at the end of the run: "{said}"'] if said else [])


def test_the_words_of_a_reply_are_used_when_the_note_has_none_and_a_mark_in_them_is_taken_out():
    at = NOW - timedelta(days=4)
    s = worked("carried: the reply is in the chat thread t1 (90 chars; Juniper was not pinged)",
               CHAT_REPLY_SQL=[{"correlation_id": "corr-run", "created_at": at, "session_id": "t1", "response": "The hinge is dry. outcome_value=1.0 it says. I oiled it."}],
               NEXT_IN_CHAT_SQL=lambda p: [{"correlation_id": "c9", "created_at": at + timedelta(hours=2), "prompt": "Thank you!"}] if p["session"] == "t1" else [])
    text = core.sheet_text(s)
    assert {r.ref for r in s.after} == {"act:act_take", "chat_turn:corr-run", "chat_turn:c9"}
    assert "The hinge is dry." in text and "I oiled it." in text and g.LEFT_OUT in text and "outcome_value" not in text and '"Thank you!"' in text


def test_a_pull_request_a_commit_and_a_run_that_broke_off_are_said_as_they_were():
    s = worked(f"pull request {PULL}", MERGED_SQL=lambda p: [{"event_id": "chore:x:done", "at": NOW - timedelta(days=3)}] if p["url"] == PULL else [],
               JOURNAL_AFTER_SQL=lambda p: [{"entry_id": "j1", "created_at": NOW - timedelta(days=2), "title": "Day", "body": "I went back to #71."}]
               if {"#71", PULL, "intention-c1", "act_take", "corr-run"} <= set(p["keys"]) else [])
    assert [r.ref for r in s.after] == ["pull_request:71", "chore:x:done", "journal:j1"] and PULL in s.after[0].text and "merged" in s.after[1].text
    step = {"step_id": "s1", "project_id": "p", "closed_at": NOW - timedelta(days=4), "artifact": "abc123", "note": 'commit: "the hinge swings"'}
    assert worked(None, STEP_SQL=[step]).after[0].text == 'The run left a commit, "the hinge swings", in a project of yours.'
    assert "left no commit" in worked("project step closed produced=0 (plan only)", STEP_SQL=[{**step, "artifact": None, "note": "plan only"}]).after[0].text
    assert "ended before it finished" in worked("not carried", RUN_END_SQL=[{"terminal": "failed"}]).after[0].text
    assert worked("not carried", RUN_END_SQL=[{"terminal": "completed"}]).after == []


def test_a_concern_nobody_worked_on_says_so_and_an_empty_page_says_what_was_looked_for():
    s = sheet(act(1))
    text = core.sheet_text(s)
    assert s.after == [] and s.came.endswith("No run was started for it.")
    for kind in ("a pull request", "a commit", "daily letters", "found no records of any of these"):
        assert kind in text, kind
    assert set(g.SEARCHED) == set(core.FAMILY_WORDS)
    old = core.SheetV1.model_validate({"kind": "k", "when": "w", "meant": "m", "came": "c"})      # a page stored before the search was named
    assert "The search found no records that mention it afterward." in core.sheet_text(old)


def test_a_project_concern_takes_its_words_and_its_later_commits_from_the_project():
    from orion.prime.project_concerns import concern_id_for
    a = act(1, object_ref=f"prime_concern:{concern_id_for('proj_door', NOW, set())}")
    rows = {g.CONCERN_WORDS_SQL: [], g.PROJECTS_SQL: [{"project_id": "proj_other", "title": "No", "why": "no"},
                                                      {"project_id": "proj_door", "title": "The garden door", "why": "It squeaks."}],
            g.STEPS_AFTER_SQL: lambda p: [{"step_id": "s2", "closed_at": NOW - timedelta(days=1), "note": 'commit: "oil"'}] if p["project"] == "proj_door" else []}
    s = sheet(a, rows=rows)
    assert s.meant == "The garden door: It squeaks." and s.after[0].text == 'The same project went on: a commit, "oil".'


def test_the_start_of_a_concerns_words_in_primes_own_note_is_the_last_place_looked():
    note = "woke: 1 thing I hold waits for my decision: c1 'A read on Juniper's old door hinges stops being wor' | concerns +0 -1"
    s = sheet(act(1), rows={g.CONCERN_WORDS_SQL: [], g.CONCERN_QUOTED_SQL: [{"note": note}]})
    assert s.meant == "A read on Juniper's old door hinges stops being wor … (only the start of the words was kept)"


def test_a_painting_shows_the_chat_it_went_to_and_the_picture_that_started_from_it():
    a, at = act(1, "painting", object_ref="durable_run:paint-1"), NOW - timedelta(days=4)
    picture = {"chain_id": "v1", "created_at": NOW - timedelta(days=5), "sha256": "f00d", "prompt": "a lit window", "memory_text": None,
               "description": "A small house at night.", "event_id": "e1"}
    nxt = {"chain_id": "v2", "created_at": at, "prompt": "A small house at night. A bird.", "description": "A bird on a roof."}
    rows = {g.PICTURE_SQL: [picture], g.NEXT_PICTURE_SQL: [nxt],
            g.SHOWN_SQL: lambda p: [{"correlation_id": "c1", "created_at": at, "response": "Look at this.", "source": None}] if (p["sha"], p["run"]) == ("f00d", "paint-1") else [],
            g.NEXT_CHAT_SQL: [{"correlation_id": "c2", "created_at": at + timedelta(hours=1), "prompt": "Pretty!"}],
            g.DAYDREAM_QUESTION_SQL: lambda p: [{"question_id": "q1", "created_at": at + timedelta(hours=2), "question": "Who lives there?"}]
            if p["ref"] == "reverie_visual_chain:v1" else []}
    s = sheet(a, rows=rows)
    assert {r.ref for r in s.after} == {"chat_turn:c1", "chat_turn:c2", "picture:v2", "reverie_question:q1"}
    assert "Look at this." in str(s) and "Pretty!" in str(s) and "A bird on a roof." in str(s) and "Who lives there?" in str(s)
    fresh = sheet(a, rows={**rows, g.NEXT_PICTURE_SQL: [{**nxt, "prompt": "A bird."}]})
    assert "picture:v2" not in [r.ref for r in fresh.after]           # that one started from something else


@pytest.mark.parametrize("note", ["take-on at 13:02 produced nothing [act_take]", "193 tool calls [intention-c1]", "act_take: verdict='produced'",
                                  "act_take closed produced=1", "act_take: carried: the reply is stored", "act_run (tool calls in that run: 32)"])
def test_a_journal_line_that_repeats_how_code_counted_the_run_is_left_out(note):
    rows = lambda body: [{"entry_id": "j1", "created_at": NOW - timedelta(days=2), "title": "Day", "body": body}]   # noqa: E731
    assert worked("not carried", JOURNAL_AFTER_SQL=rows(note)).after == []
    assert [r.ref for r in worked("not carried", JOURNAL_AFTER_SQL=rows("I carried the pot in after act_take.")).after] == ["journal:j1"]


def test_a_take_on_without_a_run_and_a_run_that_goes_on_are_said():
    assert sheet(act(1), rows={g.CARRIED_SQL: WORKED[:1]}).came.endswith("You took it on, but no run was started for it.")
    s = sheet(act(1), rows={g.CARRIED_SQL: [{**WORKED[0], "closed_at": None}, {**WORKED[1], "closed_at": None}]})
    assert s.came.endswith("The run you started for it has not ended yet.") and s.after == []
