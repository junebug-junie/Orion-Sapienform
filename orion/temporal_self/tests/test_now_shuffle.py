"""One read in ten in random order (issue #5155, A7): only the order changes, and only for rows nobody placed."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.integration.organs import load_organs
from orion.temporal_self.now import build_now

T0 = datetime(2026, 12, 15, 12, tzinfo=timezone.utc)
KINDS = ["reading_turn", "curiosity_run", "chat_turn", "memory_episode", "dream_day", "visual_run", "reverie_question"]


def rows():
    return [{"event_id": f"{k}:{i}", "source_kind": k, "occurred_at": T0 - timedelta(minutes=7 * n + i), "label": k,
             "verdict": None, "payload": {}, "related_refs": [], "salience": None, "surprise_nats": None,
             "source_ref": str(i), "correlation_id": None, "subject_ref": None}
            for n, k in enumerate(KINDS) for i in range(3)]


def now(**kw):
    placed: dict = {}
    n = build_now(rows(), "prime", since=T0 - timedelta(days=1), as_of=T0, shown_id="s", registry=load_organs(),
                  pinned=[rows()[0]], held=["memory_episode:2"], placed=placed, **kw)
    return n, [i.event_id for i in n.items], placed


def test_the_same_rows_are_shown_and_pinned_and_held_rows_keep_their_places():
    plain, before, placed = now()
    mixed, after, placed_too = now(shuffle=lambda rs: rs.reverse())
    assert sorted(before) == sorted(after) and before != after and placed == placed_too
    assert placed["pinned"] == ["reading_turn:0"] and placed["held"] == ["memory_episode:2"]
    for eid in placed["pinned"] + placed["held"]:
        assert before.index(eid) == after.index(eid)
    free = [e for e in before if e not in placed["pinned"] + placed["held"]]
    assert [e for e in after if e in free] == free[::-1]
    assert (plain.candidates, plain.dropped_by_organ_cap) == (mixed.candidates, mixed.dropped_by_organ_cap)


def test_nothing_in_the_now_says_it_was_shuffled():
    plain, _, _ = now()
    mixed, _, _ = now(shuffle=lambda rs: rs.reverse())
    assert set(plain.model_dump(mode="json")) == set(mixed.model_dump(mode="json"))
    assert "shuffl" not in mixed.model_dump_json()


def test_no_reader_is_told_an_order_a_shuffled_read_would_break():
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    for f in ("orion/curiosity/now_section.py", "orion/prime/thought.py", "services/orion-thought/app/temporal_self_cue.py"):
        text = " ".join((root / f).read_text().replace('"', " ").split())
        assert "before any organ's second" not in text and "one per organ" not in text, f
