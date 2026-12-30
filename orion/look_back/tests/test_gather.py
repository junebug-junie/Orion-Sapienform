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
    assert sheet(act(1, closed_at=None, outcome_note=None)).came == "It is still open."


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
    came = sheet(act(1, outcome_note=note)).came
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
