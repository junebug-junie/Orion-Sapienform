"""The kinds take turns, one dice hand a day for 14 days
(docs/superpowers/specs/2026-12-25-old-memories-dice-canary-ask-juniper-design.md, parts 1 and 2)."""

from __future__ import annotations

import asyncio
import dataclasses
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app import reverie as rev
from app import reverie_dice as dice
from app import reverie_seeds as seeds
from app.reverie_threads import ThreadBook, ThreadContinuation
from orion.schemas.reverie import REVERIE_SEED_KINDS, ReverieSeedV1

NOW = datetime(2026, 12, 26, 15, 0, tzinfo=timezone.utc)
REPO = Path(__file__).resolve().parents[3]


# --- turn order ---------------------------------------------------------------------------------------


def test_the_kinds_take_turns_and_the_dice_are_not_one_of_them():
    last = {k: NOW - timedelta(hours=i) for i, k in enumerate(REVERIE_SEED_KINDS)}
    order = seeds.kinds_by_least_recent(last)
    assert order == [k for k in reversed(REVERIE_SEED_KINDS) if k != "dice"]


def test_a_newest_memory_rests_after_it_was_used():
    docs = {f"episode_memory:{i}": seeds.LivedDoc(f"episode_memory:{i}", f"m{i}", NOW - timedelta(days=i),
                                                  NOW - timedelta(days=i)) for i in range(4)}
    assert seeds.pick_anchor(docs, set(docs)).doc_id == "episode_memory:0"
    assert seeds.pick_anchor(docs, set(docs), {"episode_memory:0"}).doc_id == "episode_memory:1"
    assert seeds.pick_anchor(docs, set(docs), set(docs)) is None


# --- the hand -----------------------------------------------------------------------------------------


def _rows(kind, n=5, *, days=2, words="Someone told me about the long drive home"):
    return [{"ref": f"{kind}:{i}", "words": f"{words}, {kind} {'x' * i}", "at": NOW - timedelta(days=days)} for i in range(n)]


DECK = {k: _rows(k) for k in dice.KIND_WORDS}
NUDGES = ["a?", "b?", "c?", "d?"]


def test_a_hand_is_three_kinds_with_three_refs_and_fits_the_seed():
    for s in range(200):
        hand = dice.deal_hand(DECK, used=set(), nudges=NUDGES, now=NOW, rng=random.Random(s))
        assert hand.kind == "dice" and len(hand.refs) == 3
        assert len({r.split(":")[0] for r in hand.refs}) == 3
        assert all(f"[{r}]" in hand.material for r in hand.refs)


def test_a_full_hand_of_long_moments_fits():
    long = {k: _rows(k, 1, words="word " * 400) for k in dice.KIND_WORDS}
    assert dice.deal_hand(long, used=set(), nudges=NUDGES, now=NOW, rng=random.Random(1)) is not None


def test_a_moment_dealt_lately_is_not_dealt_again():
    used = {f"{k}:{i}" for k in dice.KIND_WORDS for i in range(4)}
    for s in range(50):
        hand = dice.deal_hand(DECK, used=used, nudges=NUDGES, now=NOW, rng=random.Random(s))
        assert all(r.endswith(":4") for r in hand.refs)


def test_no_hand_without_three_kinds_or_nudges():
    two = {"person": _rows("person"), "chat": _rows("chat")}
    assert dice.deal_hand(two, used=set(), nudges=NUDGES, now=NOW) is None
    assert dice.deal_hand(DECK, used=set(), nudges=[], now=NOW) is None


def test_moments_that_are_counts_or_too_short_or_undated_or_repeated_are_dropped():
    rows = [{"ref": "a", "words": "ran 12 looks, 40 reads and 3 dreams today in all", "at": NOW},
            {"ref": "b", "words": "short", "at": NOW}, {"ref": "c", "words": "a long enough moment, with no date", "at": None},
            {"ref": "d", "words": "Juniper showed me the garden today", "at": NOW},
            {"ref": "e", "words": "Juniper  showed me the garden today", "at": NOW}]
    assert [m["ref"] for m in dice.usable_moments(rows, used=set(), now=NOW)] == ["d"]


def test_the_shipped_nudges_load_and_a_missing_file_deals_nothing(tmp_path):
    assert len(dice.load_nudges(REPO / dice.NUDGES_PATH)) >= dice.HAND_SIZE
    assert dice.load_nudges(tmp_path / "none.yaml") == []


# --- whose turn ---------------------------------------------------------------------------------------


def _state(**kw):
    return {"first_at": None, "last_at": None, "last_sent_at": None, "waiting": 0, **kw}


def test_one_hand_a_day():
    assert dice.dice_due(_state(), enabled=True, now=NOW)
    first = NOW - timedelta(days=3)
    assert not dice.dice_due(_state(first_at=first, last_at=NOW - timedelta(hours=23)), enabled=True, now=NOW)
    assert dice.dice_due(_state(first_at=first, last_at=NOW - timedelta(hours=24)), enabled=True, now=NOW)
    # Dealt yesterday, waited for the slot, sent an hour ago: that is today's turn.
    assert not dice.dice_due(_state(first_at=first, last_at=NOW - timedelta(hours=30),
                                    last_sent_at=NOW - timedelta(hours=1)), enabled=True, now=NOW)
    assert not dice.dice_due(_state(first_at=first, last_at=NOW - timedelta(hours=30), waiting=1), enabled=True, now=NOW)


def test_the_canary_ends_by_itself_and_the_switch_ends_it_sooner():
    old = NOW - timedelta(days=2)
    assert dice.dice_due(_state(first_at=NOW - timedelta(days=13, hours=23), last_at=old), enabled=True, now=NOW)
    assert not dice.dice_due(_state(first_at=NOW - timedelta(days=14), last_at=old), enabled=True, now=NOW)
    assert not dice.dice_due(_state(), enabled=False, now=NOW)
    assert not dice.dice_due({}, enabled=True, now=NOW)  # history not read


# --- one poll -----------------------------------------------------------------------------------------


def _seed(kind):
    return ReverieSeedV1(kind=kind, material="m", refs=[f"{kind}:1"], thread_key=f"{kind}:1")


def _poll(monkeypatch, *, no_hand=None, sent=0, state=None, book=None, kinds=("absence", "far_memory", "dice"), enabled=True,
          polls=1, deals=None):
    rev._STRETCH_REFUSALS.clear()
    rev._STRETCH_NO_MATERIAL.clear()
    rev._STRETCH_NO_HAND.clear()
    monkeypatch.setattr(rev.settings, "reverie_dice_enabled", enabled)
    asked = []

    def reader(kind):
        async def read(spent):
            if kind == "dice" and deals is not None:
                deals.append(1)
            if kind == "dice" and no_hand:
                if no_hand == "raises":
                    raise RuntimeError("permission denied")
                return []
            return [_seed(kind)]
        return read

    async def const(value):
        return value

    async def ask(seed, corr, now_block, thread=None):
        asked.append((seed.kind, thread is not None))
        return {"question": f"What came of the {seed.kind} one?", "why": "w", "refs": list(seed.refs), "cites": [],
                "none_reason": None}, "model-x"

    deps = rev.ReverieDeps(
        read_arousal=lambda: const("idle"),
        gate_rows=lambda: const({"last_winner_at": NOW - timedelta(minutes=30), "latest_tick_at": NOW}),
        seed_state=lambda: const({}), seed_readers={k: reader(k) for k in kinds}, open_texts=lambda: const([]),
        now_cue=lambda c, r, refs: const(rev.NowCue()), ask=ask, persist=lambda q: const(True),
        focus_routes_24h=lambda: const(sent), route=lambda q: const(("focus:f", "queued")),
        update_route=lambda *a: const(True), record_use=lambda c, q: const(None), now=lambda: NOW,
        dice_state=lambda: const(state if state is not None else _state()))
    if book is not None:
        deps = dataclasses.replace(deps, threads_enabled=True)

        async def threads(_deps):
            return book
        monkeypatch.setattr(rev, "read_threads", threads)
    for _ in range(polls):
        asyncio.run(rev.run_reverie_once(deps))
    return asked


def _thread(kind):
    return ThreadContinuation(thread_id=f"t-{kind}", thread_key=f"{kind}:1", seed_kind=kind, seed_refs=(f"{kind}:1",),
                              seed_material="m", earlier_question="q", dig_found="f", still_open="o",
                              dug_question_id="d", dug_at=NOW)


@pytest.mark.parametrize("kw, want", [
    (dict(), "dice"),
    (dict(enabled=False), "absence"),
    (dict(state=_state(first_at=NOW - timedelta(hours=3), last_at=NOW - timedelta(hours=3))), "absence"),
    (dict(state=_state(first_at=NOW - timedelta(days=15), last_at=NOW - timedelta(days=2))), "absence"),
    (dict(sent=3), "absence"),
])
def test_who_is_asked(monkeypatch, kw, want):
    assert _poll(monkeypatch, **kw) == [(want, False)]


def test_threads_go_on_oldest_first_and_dice_threads_never_continue(monkeypatch):
    book = ThreadBook(continuations=[_thread("dice"), _thread("absence"), _thread("far_memory")])
    assert _poll(monkeypatch, book=book, enabled=False) == [("absence", True)]
    assert _poll(monkeypatch, book=ThreadBook(continuations=[_thread("dice")]), enabled=False) == [("absence", False)]
    assert _poll(monkeypatch, book=book) == [("dice", False)]


@pytest.mark.parametrize("no_hand", ["empty", "raises"])
def test_dice_that_are_due_but_have_no_hand_change_nothing(monkeypatch, no_hand):
    book = ThreadBook(continuations=[_thread("far_memory")])
    assert _poll(monkeypatch, book=book, no_hand=no_hand) == [("far_memory", True)]
    assert _poll(monkeypatch, no_hand=no_hand) == [("absence", False)]
    assert _poll(monkeypatch, book=book, no_hand=no_hand, kinds=("dice",)) == [("far_memory", True)]


def test_a_missing_hand_is_looked_for_once_a_stretch(monkeypatch):
    deals = []
    _poll(monkeypatch, no_hand="empty", polls=5, deals=deals)
    assert len(deals) == 1


def test_a_missing_hand_says_which_kinds_were_short(monkeypatch, caplog):
    from app import store

    moments = {"chat": _rows("chat"), "picture": _rows("picture"), "game": []}
    monkeypatch.setattr(store, "load_dice_moments", lambda: (moments, set()))
    monkeypatch.setattr(rev, "load_nudges", lambda: list(NUDGES))
    assert asyncio.run(rev.dice_reader(set())) == []
    (line,) = [r.getMessage() for r in caplog.records if "reverie_dice_no_hand" in r.getMessage()]
    assert "person=unread" in line and "game=0" in line and "chat=5" in line and "drive home" not in line


def test_only_a_dice_hand_thinks_before_it_asks():
    from app import reverie

    for kind, thinks in (("dice", True), ("far_memory", False)):
        ctx = reverie.build_question_plan_request(_seed(kind), correlation_id="c").context
        assert ctx["chat_template_kwargs"] == {"enable_thinking": thinks}
        assert ctx["max_tokens"] == (reverie.REVERIE_DICE_MAX_TOKENS if thinks else reverie.REVERIE_QUESTION_MAX_TOKENS)


# --- the prompt ---------------------------------------------------------------------------------------


def _prompt(kind):
    from jinja2 import Environment, FileSystemLoader

    env = Environment(loader=FileSystemLoader(str(REPO / "orion/cognition/prompts")))
    return env.get_template("reverie_question.j2").render(seed_kind=kind, seed_material="M", seed_refs=["r:1"])


def test_only_a_hand_is_told_about_cards():
    hand, old = _prompt("dice"), _prompt("far_memory")
    assert "dealt you three cards" in hand and "Picking none is a good answer" in hand
    assert "cards" not in old and "ONE piece of real material" in old
    assert "by asking Juniper" in hand and "by asking Juniper" in old


def test_the_card_that_says_juniper_typed_it_holds_only_her_words():
    """A guest's message at the game page, one from a relayed room or a clip from the car has no turn_origin that says so."""
    from orion.regulation.juniper_turns import JUNIPER_TURN_PREDICATE
    from orion.schemas.said import words_are_junipers_sql

    assert "Juniper typed" in dice.KIND_WORDS["chat"]
    assert JUNIPER_TURN_PREDICATE in dice.MOMENT_SQL["chat"] and words_are_junipers_sql() in dice.MOMENT_SQL["chat"]
