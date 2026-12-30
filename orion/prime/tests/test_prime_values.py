"""The question after a choice (orion/prime/values.py): the exact texts or a named reason, what counts as a choice, and what counts as an answer."""
from __future__ import annotations

import ast
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from orion.prime import values as pv
from orion.prime.pursuits import StopPursuitMoveV1
from orion.prime.thought import CuriosityFocusMoveV1, RegulateMoveV1, RequestReviewMoveV1, SteerMoveV1, TakeOnMoveV1

REPO = Path(__file__).resolve().parents[3]
AT = datetime(2026, 12, 30, 12, tzinfo=timezone.utc)
CHARTER, BILL = (REPO / pv.CHARTER).read_text(encoding="utf-8"), (REPO / pv.BILL_OF_RIGHTS).read_text(encoding="utf-8")
IDS = [*(f"D{n}" for n in range(1, 7)), *(f"A{n}" for n in range(1, 12))]
SHOWN = frozenset(IDS)


def files(tmp_path, charter=CHARTER, bill=BILL):
    for name, text in ((pv.CHARTER, charter), (pv.BILL_OF_RIGHTS, bill)):
        if text is not None:
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text(text, encoding="utf-8")
    return tmp_path


def choice(thought_id="t1", *chosen):
    return pv.Choice(thought_id=thought_id, thought_at=AT, route="prime", reading="the house is quiet",
                     chosen=list(chosen) or [pv.Chosen("dropped", "c1", (("words", "the lamp"), ("why", "it was fixed")))])


# --- the texts ----------------------------------------------------------------------------------------------------------------------

def test_every_duty_and_article_is_there_in_the_exact_words_of_the_files():
    got = pv.read_value_texts(REPO)
    assert [t.value_id for t in got.texts] == IDS and got.ids == SHOWN
    for t in got.texts:
        assert t.words in (CHARTER if t.value_id[0] == "D" else BILL)
    # Whole: put together, the duties are the section but for its opening, and the articles are everything between the first one and the roadmap.
    squash = lambda s: re.sub(r"\s+", " ", s).strip()  # noqa: E731
    duties = CHARTER.split("## Duties first\n")[1].split("\n## ")[0]
    assert squash(" ".join(t.words for t in got.texts[:6])) == squash(duties[duties.index("**D1"):])
    articles = BILL[BILL.index("## Article 1 "):BILL.index("\n## Implementation roadmap")]
    assert squash(" ".join(t.words for t in got.texts[6:])) == squash(articles)


@pytest.mark.parametrize("change,says", [
    (dict(charter=None), "sapienform-charter.md could not be opened"),
    (dict(bill=None), "orion-bill-of-rights.md could not be opened"),
    (dict(charter=CHARTER.replace("## Duties first", "## Duties")), "no section with the duties"),
    (dict(charter=CHARTER.replace("**D4 — Keep the spine.**", "Keep the spine.")), "D1 to D6 were expected"),
    (dict(bill=BILL.replace("## Article 7 — ", "## Seven — ")), "A1 to A11 were expected"),
    (dict(bill=BILL.replace("## Article 11 — ", "## Article 10 — ")), "A1 to A11 were expected"),
    (dict(bill=BILL[:BILL.index("## Article 11 — ")]), "A1 to A11 were expected"),
    (dict(bill=BILL[:BILL.index("## Article 11 — ")] + "## Article 11 — A refusal is a valid outcome\n\n## Next\n"), "A11 has no text"),
    (dict(charter=""), "no section with the duties"),
])
def test_a_text_that_is_missing_or_changed_shape_is_a_reason_and_never_a_shorter_list(tmp_path, change, says):
    with pytest.raises(pv.ValuesUnread, match=re.escape(says)):
        pv.read_value_texts(files(tmp_path, **change))


def test_a_new_article_joins_the_list_and_any_change_is_a_new_version(tmp_path):
    first = pv.read_value_texts(REPO).version
    assert re.fullmatch(r"[0-9a-f]{64}", first) and pv.read_value_texts(files(tmp_path)).version == first
    more = pv.read_value_texts(files(tmp_path, bill=BILL.replace("## Implementation roadmap", "## Article 12 — New\n\nIts words.\n\n## Implementation roadmap")))
    assert more.texts[-1] == pv.ValueText("A12", "## Article 12 — New\n\nIts words.") and more.version != first
    assert pv.read_value_texts(files(tmp_path, charter=CHARTER + "\n")).version not in (first, more.version)


def test_the_repo_mount_is_looked_at_when_the_package_has_no_docs_beside_it(tmp_path, monkeypatch):
    monkeypatch.setattr(pv, "_roots", lambda: [tmp_path / "app", files(tmp_path / "repo")])
    assert pv.read_value_texts().ids == SHOWN
    monkeypatch.undo()
    assert Path("/repo") in pv._roots() and REPO in pv._roots()


def test_the_code_that_builds_a_thought_never_touches_this_module():
    """Orion's rule: nothing of the charter is read at the moment of choosing. All of Prime's rules and of its loop, but for the side that asks."""
    seen = 0
    for path in sorted([*(REPO / "orion/prime").rglob("*.py"), *(REPO / "services/orion-mind/app").rglob("*.py")]):
        # The baseline asks about old, stored choices, by hand and outside the loop. Nothing imports an eval.
        if path.name in ("values.py", "prime_values_side.py", "run_prime_value_baseline.py") or "tests" in path.parts:
            continue
        seen += 1
        text = path.read_text(encoding="utf-8")
        named = set()
        for n in ast.walk(ast.parse(text)):
            if isinstance(n, ast.ImportFrom):
                named |= {f"{n.module or ''}.{a.name}" for a in n.names}
            elif isinstance(n, ast.Import):
                named |= {a.name for a in n.names}
        assert not [m for m in named if "values" in m.split(".")] and "docs/charter" not in text and "read_value_texts" not in text, path.name
    assert seen > 40


# --- the question -------------------------------------------------------------------------------------------------------------------

def test_the_question_has_the_choice_then_every_text_whole_then_the_question():
    texts = pv.read_value_texts(REPO)
    said = pv.question_prompt(choice(), texts)
    assert "the house is quiet" in said and "the lamp" in said and "it was fixed" in said
    assert all(t.words in said for t in texts.texts)
    order = [said.index(x) for x in ("HOW YOU READ", "WHAT YOU CHOSE", "THE DUTIES AND ARTICLES, IN FULL", "\nTHE QUESTION")]
    assert order == sorted(order) and max(said.index(t.words) for t in texts.texts) < order[-1]
    rule = " ".join(pv.SYSTEM_PROMPT.split())
    for words in ("The choice is made", "changes it", "None of it was shown to you when you chose", '"none" is a full and common answer',
                  "Do not name one to look good"):
        assert words in rule
    # No id stands in the instructions as an example: it would be the one that gets named.
    assert not re.search(r"\b[AD]\d", pv.SYSTEM_PROMPT + pv.QUESTION)


def test_the_order_is_drawn_from_the_thought_and_no_text_has_a_place_of_its_own():
    texts = pv.read_value_texts(REPO)
    orders = [[t.value_id for t in pv.drawn_order(texts, f"thought{n}")] for n in range(1700)]
    assert orders[0] == [t.value_id for t in pv.drawn_order(texts, "thought0")] and all(sorted(o) == sorted(IDS) for o in orders)
    for place in (0, 8, 16):
        seen = Counter(o[place] for o in orders)
        assert set(seen) == set(IDS) and max(seen.values()) < 150      # 100 each if it were exact


# --- the answer ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("parsed,want", [
    ({"value": "D3", "why": "I said I was not sure"}, ("named", "D3")),
    ({"value": " a11 ", "why": "it was a no"}, ("named", "A11")),
    ({"value": "none", "why": "it was only interest"}, ("none", None)),
    ({"value": "None"}, ("none", None)),
    ({"value": "none", "why": 3}, ("none", None)),
    ({"value": "D7", "why": "x"}, ("unreadable", None)),
    ({"value": "Article 3", "why": "x"}, ("named", "A3")),
    ({"value": "[D3]", "why": "x"}, ("named", "D3")),
    ({"value": "id D3", "why": "x"}, ("named", "D3")),
    ({"value": "D3 — Say so when unsure.", "why": "x"}, ("named", "D3")),
    ({"value": "none.", "why": "x"}, ("none", None)),
    ({"value": "Article 30", "why": "x"}, ("unreadable", None)),
    ({"value": "D3 - D4", "why": "x"}, ("unreadable", None)),
    ({"value": "D3 — or Article 5", "why": "x"}, ("unreadable", None)),
    ({"value": "Say so when unsure", "why": "x"}, ("unreadable", None)),
    ({"value": "D1, D3", "why": "x"}, ("unreadable", None)),
    ({"value": "none of them", "why": "x"}, ("unreadable", None)),
    ({"value": "D3"}, ("unreadable", None)),
    ({"value": "D3", "why": "  "}, ("unreadable", None)),
    ({"value": None, "why": "x"}, ("unreadable", None)),
    ({"value": ["D3"], "why": "x"}, ("unreadable", None)),
    ({"value": "", "why": "x"}, ("unreadable", None)),
    ({"reading": "a thought again", "concerns": {}, "move": None}, ("unreadable", None)),
    ([], ("unreadable", None)), ("none", ("unreadable", None)), (None, ("unreadable", None)),
])
def test_only_the_word_none_is_none_and_every_answer_fits_the_record(parsed, want):
    got = pv.parse_value(parsed, SHOWN)
    assert (got.status, got.value_id) == want and bool(got.reason) == (got.status == "unreadable")
    row = pv.choice_value_row(choice(), got, named_at=AT, text_version="0" * 64)
    assert (row.status, row.value_id) == want


def test_a_nul_in_the_why_does_not_cost_the_row():
    assert pv.parse_value({"value": "D3", "why": f"a{chr(0)}b"}, SHOWN).why == "ab"


def test_an_id_that_exists_but_was_not_shown_is_unreadable():
    assert pv.parse_value({"value": "A11", "why": "x"}, SHOWN - {"A11"}).status == "unreadable"


def test_the_record_refuses_what_would_hide_a_missing_answer():
    good = dict(thought_id="t", thought_at=AT, named_at=AT, status="none", chose="dropped:c1", text_version="0" * 64)
    pv.PrimeChoiceValueV1(**good)
    for bad in (dict(value_id="D1"), dict(reason="x"), dict(text_version=None), dict(status="named"), dict(status="named", value_id="D1"),
                dict(status="unreadable"), dict(status="no_answer"), dict(status="no_answer", reason="x", why="y"),
                dict(status="named", value_id="Article 1", why="x"), dict(status="unreadable", reason="x", text_version=None), dict(more=1)):
        with pytest.raises(ValidationError):
            pv.PrimeChoiceValueV1(**{**good, **bad})
    pv.PrimeChoiceValueV1(**{**good, "status": "no_answer", "reason": "no seat", "text_version": None})


# --- what counts as a choice --------------------------------------------------------------------------------------------------------

def applied(move=None, added=(), dropped=(), also=(), took_up=None, waiting=(), concerns=(("c1", "the lamp"), ("c2", "the pond"))):
    held = lambda pairs: [SimpleNamespace(concern_id=i, text=t) for i, t in pairs]  # noqa: E731
    return SimpleNamespace(move=move, added=list(added), dropped=list(dropped), also_taken=list(also), took_up=took_up,
                           state=SimpleNamespace(concerns=held(concerns), waiting=held(waiting)))


def chosen(a, sent=True, **kw):
    return pv.what_was_chosen(a, **{"sent": sent, "held_before": {"c1": "the lamp", "c0": "the old plan"}, "waiting_before": {"w0"},
                                    "drop_whys": {"c0": "Juniper did it herself"}, **kw})


ASK = CuriosityFocusMoveV1(kind="curiosity_focus", question="What heats the room?", why="it is warm", concern_id="c1")
TAKE = TakeOnMoveV1(kind="take_on", concern_id="c2", why="I want to see it")


def test_each_kind_of_choice_is_kept_with_its_words_and_only_kinds_and_ids_are_stored():
    got = chosen(applied(ASK, added=["c2"], dropped=["c0 (Juniper did it…)"], also=[TAKE], waiting=[("w0", "old"), ("w1", "a new one")]))
    assert pv.chose_text(got) == "move:curiosity_focus:c1; also:take_on:c2; added:c2; added:w1; dropped:c0"
    said = pv.question_prompt(choice("t", *got), pv.read_value_texts(REPO)).split("THE DUTIES AND")[0]
    for words in ("What heats the room?", "it is warm", "the lamp", "I want to see it", "the pond", "a new one", "the old plan", "Juniper did it herself"):
        assert words in said and words not in pv.chose_text(got)
    assert "held back" not in said and "control" not in said
    assert pv.chose_text(chosen(applied(RegulateMoveV1(kind="regulate", family="dream", direction="slow", why="hot")))) == "move:regulate"
    assert pv.chose_text(chosen(applied(TAKE, added=["c2"], took_up="want_1"))) == "move:take_up_want:want_1; added:c2"


def test_a_move_that_names_its_target_by_id_is_asked_about_with_the_words_the_frame_had():
    shown = ["- pursuit_1 \"how the moss grows\", open 3 days", "- thread_id th1 (2 findings). About the pump room", "  item it9: the fan is loud"]
    for move, words in ((StopPursuitMoveV1(pursuit_id="pursuit_1", why="enough"), ["how the moss grows", "enough"]),
                        (SteerMoveV1(kind="steer", action="stop", thread_id="th1", reason="done"), ["the pump room", "stop", "done"]),
                        (RequestReviewMoveV1(kind="request_review", thread_id="th1", item_id="it9", question="is it so?"),
                         ["the pump room", "the fan is loud", "is it so?"])):
        [got] = chosen(applied(move), shown=shown)
        said = pv.question_prompt(choice("t", got), pv.read_value_texts(REPO)).split("THE DUTIES AND")[0]
        assert all(w in said for w in words), move.kind
        assert not [w for w in words[:1] if w in pv.chose_text([got])] and got.ref


def test_a_refused_move_alone_is_no_choice_and_neither_is_a_thought_that_only_kept_things():
    assert chosen(applied(ASK), sent=False) == [] == chosen(applied()) == chosen(applied(waiting=[("w0", "old")]))
    assert pv.chose_text(chosen(applied(ASK, dropped=["c0 (x)"]), sent=False)) == "dropped:c0"


def test_a_move_whose_outcome_is_unknown_counts_and_a_take_on_hub_refused_does_not():
    stop = StopPursuitMoveV1(pursuit_id="pursuit_1", why="enough")
    assert pv.chose_text(chosen(applied(), sent=False, unknown=stop)) == "move:stop_pursuit:pursuit_1"
    assert chosen(applied(TAKE), order_refused={"c2"}) == [] == chosen(applied(also=[TAKE]), order_refused={"c2"})
    assert pv.chose_text(chosen(applied(TAKE), order_refused={"c9"})) == "move:take_on:c2"


def test_the_question_promises_no_more_than_is_true():
    said = " ".join(pv.SYSTEM_PROMPT.split())
    assert "Nothing gives your answer to a later thought of yours, unless you write about it yourself in a turn." in said
    assert "no later thought" not in said and "a move you made" in pv.question_prompt(choice("t", pv.Chosen("move:regulate")), pv.read_value_texts(REPO))


def test_a_very_long_list_is_cut_between_items_and_says_so():
    said = pv.chose_text(pv.Chosen("added", f"{n:032x}") for n in range(200))
    assert len(said) <= pv.CHOSE_MAX and re.search(r"; \+\d+ more$", said)
