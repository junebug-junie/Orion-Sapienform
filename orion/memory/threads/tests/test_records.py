"""The records: what each one refuses, and the ids that make a resend add nothing."""

from __future__ import annotations

import subprocess
from uuid import UUID, uuid5

import pytest
from pydantic import ValidationError

from orion.memory.threads.fold import move_id_for
from orion.memory.threads.keeper import KEEP_PROMPT, prompt_version, template_id
from orion.memory.threads.tests.helpers import NS, at, fix, move, thread, tid
from orion.schemas.chat_thread import KeeperShownV1, ThreadFixV1, ThreadKeepV1, ThreadOutageV1

FIX = uuid5(NS, "fix-1")
SHOWN = KeeperShownV1(now=at(1), seen_through_seq=3)


def test_a_move_of_the_keeper_keeps_the_id_that_patch_1_gave_it():
    # Written down from Patch 1. If it changes, every turn that is read again would double its moves.
    assert move_id_for("t3", "orion", "asks", "Which leg?", tid("dog")) == UUID("397e334d-3431-5b5f-a432-e15b67ef1d79")


def test_two_cuts_on_one_message_are_two_rows_and_the_same_fix_sent_twice_is_one():
    a, b = (fix("cut", "dog", at(5), n=1, responds_to=uuid5(NS, x)) for x in "ab")
    again = fix("cut", "dog", at(5), n=1, responds_to=uuid5(NS, "a"))
    assert a.move_id != b.move_id and a.move_id == again.move_id


def test_a_cut_says_where_and_only_orion_says_that_a_part_belongs_to_no_thread():
    with pytest.raises(ValidationError, match="unsure is allowed"):
        fix("cut", "dog", at(5), responds_to=FIX, right_place=None)
    assert fix("stands", None, at(5), "t3", side="juniper", right_place="none").thread_id is None
    with pytest.raises(ValidationError, match="no thread"):
        fix("cut", None, at(5), responds_to=FIX, right_place="none")
    assert fix("cut", "dog", at(5), responds_to=FIX, right_place="new", other_thread=tid("vet")).other_thread == tid("vet")


def test_nobody_but_orion_makes_a_fix():
    with pytest.raises(ValidationError, match="only Orion"):
        move("adds", "dog", at(5), fix_id=FIX)


def test_a_fix_is_one_command_whole():
    split = [fix("split", "dog", at(5), n=1, responds_to=uuid5(NS, x), other_thread=tid("car"), right_place="new") for x in "abc"]
    whole = ThreadFixV1(fix_id=FIX, new_thread=thread("car"), moves=split)
    assert ThreadFixV1.model_validate_json(whole.model_dump_json()) == whole and len({m.move_id for m in whole.moves}) == 3
    other = fix("split", "dog", at(5), n=2, responds_to=FIX, other_thread=tid("car"), right_place="new")
    for moves, new, why in ((split + [other], thread("car"), "carries its id"), ([], None, "at least 1"), (split + split[:1], thread("car"), "same row"),
                            (split, thread("vet"), "used by none"), ([split[0], split[1].model_copy(update={"made_in_turn": "x"})], None, "one turn")):
        with pytest.raises(ValidationError, match=why):
            ThreadFixV1(fix_id=FIX, new_thread=new, moves=moves)


def test_a_waiting_turn_is_not_finished_and_a_finished_one_says_what_was_asked():
    waits = ThreadKeepV1(turn_id="t1", outcome="waiting", attempts=0, refused=2, last_refusal="shed:cabinet_hot", asked_at=at(1))
    assert waits.finished_at is None and waits.shown is None
    done = dict(turn_id="t1", outcome="nothing", attempts=1, shown=SHOWN, input_sha256="x", prompt_version="p@1", finished_at=at(1))
    assert ThreadKeepV1(**done).read_no == 1
    for wrong in ({"finished_at": None}, {"attempts": 0}, {"input_sha256": None}, {"outcome": "waiting"}, {"read_no": 3},
                  {"outcome": "waiting", "finished_at": None}):
        with pytest.raises(ValidationError):
            ThreadKeepV1(**{**done, **wrong})


def test_an_outage_says_works_again_only_after_it_was_told_and_closed():
    out = dict(outage_id=FIX, reason="not_kept", started_at=at(1))
    assert ThreadOutageV1(**out, notified_at=at(2), closed_at=at(3), recovery_notified_at=at(3)).reason == "not_kept"
    for wrong in ({"closed_at": at(0)}, {"recovery_notified_at": at(3)}, {"closed_at": at(3), "recovery_notified_at": at(3)}, {"reason": "tired"}):
        with pytest.raises(ValidationError):
            ThreadOutageV1(**{**out, **wrong})


def test_the_template_id_is_gits_own():
    git = subprocess.run(["git", "hash-object", "--no-filters", str(KEEP_PROMPT)], capture_output=True, text=True, check=True).stdout.strip()
    assert template_id(KEEP_PROMPT) == git and prompt_version(KEEP_PROMPT) == f"chat_thread_keep.v2@{git}"


def test_the_pull_may_apply_the_migration_by_itself():
    from pathlib import Path

    from orion.sql_migration_drift import auto_apply_refusals

    path = Path(__file__).resolve().parents[4] / "services/orion-sql-db/manual_migration_chat_threads_v1.sql"
    assert auto_apply_refusals(path.read_text(encoding="utf-8"), existing_tables=set()) == []


def test_every_record_resolves():
    from orion.schemas.registry import resolve

    for name in ("ChatThreadV1", "ThreadMoveV1", "ThreadTellingV1", "ThreadKeepV1", "ThreadNightV1", "ThreadFixV1", "ThreadOutageV1"):
        assert resolve(name).__name__ == name
