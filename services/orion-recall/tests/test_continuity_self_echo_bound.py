"""Epic 4: continuity self-echo -- authorship from row columns, the 800-char leak, the bound.

Evidence: docs/superpowers/evidence/2026-12-08-continuity-self-echo-gate/README.md.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
_RECALL_ROOT = _REPO / "services" / "orion-recall"
if str(_RECALL_ROOT) not in sys.path:
    sys.path.insert(0, str(_RECALL_ROOT))
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from app import continuity_authorship as ca
from app import sql_chat
from app.fusion import render_continuity_bundle

CONTINUITY_PROFILE = {
    "profile": "chat.continuity.v1",
    "render_budget_tokens": 1200,
    "max_total_items": 6,
    "max_per_source": 6,
    "render_lane": "continuity",
    "render_transcript_user_only": True,
}

OUTREACH = {"unsolicited": True, "source": "curiosity_outreach"}
ROOM_CLAUDE = {
    "external_room": {"room_id": "hub-direct", "platform": "hub"},
    "external_responder": {"participant_id": "claude", "participant_kind": "peer_ai", "participant_name": "Claude"},
}
LONG_REPLY = " ".join(f"Sentence {i} of Orion's long reply about the cabinet heat." for i in range(40))


class _Conn:
    def __init__(self, rows):
        self._rows = rows

    async def fetch(self, query):
        return self._rows

    async def close(self):
        return None


def _candidates(monkeypatch, rows):
    """Rows -> fetch_chat_history_pairs -> the candidate dicts worker._sql_chat builds."""

    async def _connect(_dsn):
        return _Conn(rows)

    monkeypatch.setattr(sql_chat, "asyncpg", type("_AsyncPg", (), {"connect": _connect}))
    items = asyncio.run(sql_chat.fetch_chat_history_pairs(limit=10, since_minutes=120))
    return [
        {
            "id": it.id,
            "source": "sql_chat",
            "source_ref": it.source_ref,
            "text": it.text,
            "ts": it.ts,
            "tags": ["sql", "chat", "pairs"] + (ca.author_tags(it.author, it.author_name) if it.author else []),
            "score": 0.75,
        }
        for it in items
    ]


def _render(monkeypatch, rows, **profile_overrides):
    profile = {**CONTINUITY_PROFILE, **profile_overrides}
    bundle, _ = render_continuity_bundle(candidates=_candidates(monkeypatch, rows), profile=profile, query_text="")
    stamp = (bundle.stats.diagnostic or {}).get("continuity_authorship")
    return bundle, stamp


def _row(rid, prompt, response, ts, meta=None):
    return {"correlation_id": rid, "prompt": prompt, "response": response, "created_at": ts, "client_meta": meta}


# --- authorship rule: columns decide, never labels ---------------------------------------


def test_row_author_comes_from_columns():
    assert ca.row_line_author("what's the cabinet temp?", "It is 31 C.", None) == (ca.USER, None)
    assert ca.row_line_author("", "I read a paper today.", OUTREACH) == (ca.ORION_UNPROMPTED, None)
    assert ca.row_line_author("", "I read a paper today.", '{"unsolicited": true}') == (ca.ORION_UNPROMPTED, None)
    assert ca.row_line_author("", "Here is my review.", ROOM_CLAUDE) == (ca.PEER, "Claude")
    assert ca.row_line_author("", "a reply with no stored prompt", None) == (ca.ORION_REPLY, None)
    aitown = {"external_room": {"platform": "aitown"}, "external_participant": {"participant_name": "Bob"}}
    assert ca.row_line_author("hi Orion", "hi Bob", aitown) == (ca.NPC, None)


def test_empty_prompt_row_is_never_user_even_under_a_user_shaped_label(monkeypatch):
    # render_quoted_chat_text puts an outreach row under 'ExactUserText: ""' -- a user-shaped
    # block. The rule reads the empty prompt column, so the line is Orion's, not Juniper's.
    rows = [_row("o1", "", "About four hours ago one of my digs hit a PDF wall.", 100.0, OUTREACH)]
    assert sql_chat.render_quoted_chat_text("", rows[0]["response"], OUTREACH).startswith('ExactUserText: ""')
    _, stamp = _render(monkeypatch, rows)
    assert stamp["user_chars"] == 0
    assert stamp["orion_unprompted_chars"] > 0


# --- the leak: long pairs must still render user-only -----------------------------------


def test_long_pair_renders_user_only_past_the_800_char_cut(monkeypatch):
    """Regression: 78 of 78 leaked pairs (2026-12-01..07) were cut at 800 chars before the
    user-only render, lost their closing quote, and put Orion's whole reply back in the thread."""
    rows = [_row("p1", "sorry you lost me", LONG_REPLY, 100.0)]
    bundle, stamp = _render(monkeypatch, rows)
    assert 'Older_user_turn: "sorry you lost me"' in bundle.rendered
    assert "OrionResponse" not in bundle.rendered
    assert "Sentence 3 of Orion" not in bundle.rendered
    assert stamp["orion_share"] == 0.0
    assert stamp["orion_reply_chars"] == 0


# --- the measurement ---------------------------------------------------------------------


def test_user_only_thread_reads_calm_zero(monkeypatch):
    rows = [_row("u1", "how warm is the closet?", "Warm.", 200.0), _row("u2", "and the office?", "Cool.", 100.0)]
    _, stamp = _render(monkeypatch, rows)
    assert stamp["orion_share"] == 0.0
    assert stamp["bound_fired"] is False
    assert stamp["latest_user_line_kept"] is True


def test_empty_thread_has_no_stamp_not_a_calm_zero(monkeypatch):
    bundle, stamp = _render(monkeypatch, [])
    assert bundle.rendered == ""
    assert stamp is None


def test_quoted_fences_cannot_dilute_the_share(monkeypatch):
    pasted = "```" + ("log line from a coding session " * 40) + "```"
    rows = [
        _row("u1", "look at this " + pasted, "ok", 200.0),
        _row("o1", "", "I noticed the closet fan stalled twice tonight and I logged both.", 100.0, OUTREACH),
    ]
    measured = ca.measure(
        [
            ca_item("u1", 'Older_user_turn: "look at this ' + pasted[:200] + '```"', ca.USER, 200.0),
            ca_item("o1", "Orion: I noticed the closet fan stalled twice tonight and I logged both.", ca.ORION_UNPROMPTED, 100.0),
        ]
    )
    assert measured["quoted_chars"] > measured["user_chars"]
    # Share is over Orion + Juniper's own words only: the pasted block is outside it.
    own = measured["user_chars"]
    orion = measured["orion_unprompted_chars"]
    assert measured["orion_share"] == round(orion / (orion + own), 4)
    assert measured["orion_share"] > 0.5
    del rows


def ca_item(rid, snippet, author, ts, name=None):
    from orion.core.contracts.recall import MemoryItemV1

    return MemoryItemV1(id=rid, source="sql_chat", snippet=snippet, ts=ts, tags=ca.author_tags(author, name))


# --- the bound ---------------------------------------------------------------------------


def test_bound_caps_outreach_and_keeps_the_user_line_whole(monkeypatch):
    rows = [
        _row("u1", "can you check whether the fan stalled again tonight please?", "Checking.", 300.0),
        _row("o1", "", LONG_REPLY, 200.0, OUTREACH),
    ]
    bundle, stamp = _render(monkeypatch, rows)
    assert stamp["bound_fired"] is True
    assert stamp["orion_share_before_bound"] > 0.9
    allowed = max(int(0.25 / 0.75 * stamp["user_chars"]), 280)
    assert stamp["orion_unprompted_chars"] <= allowed
    assert 'Older_user_turn: "can you check whether the fan stalled again tonight please?"' in bundle.rendered
    assert "Orion (reached out unprompted): Sentence 0" in bundle.rendered
    assert stamp["latest_user_line_kept"] is True
    assert stamp["orion_lines_clamped"] == 1
    # Latest user line is last in the thread, after Orion's line.
    assert bundle.rendered.rstrip().endswith('Older_user_turn: "can you check whether the fan stalled again tonight please?"')


def test_bound_keeps_the_newest_orion_line_and_drops_the_older(monkeypatch):
    rows = [
        _row("o_new", "", "NEWEST " + LONG_REPLY, 300.0, OUTREACH),
        _row("o_old", "", "OLDEST " + LONG_REPLY, 100.0, OUTREACH),
    ]
    bundle, stamp = _render(monkeypatch, rows)
    assert stamp["bound_fired"] is True
    assert "NEWEST" in bundle.rendered
    assert "OLDEST" not in bundle.rendered
    assert stamp["orion_lines_dropped"] == 1
    # No user words in the thread: Orion keeps one user-turn's worth, not nothing.
    assert 0 < stamp["orion_unprompted_chars"] <= 280


def test_peer_lines_are_relabelled_and_sit_outside_the_share(monkeypatch):
    rows = [
        _row("u1", "Claude, what do you think of PR 4020?", "", 300.0),
        _row("c1", "", "I read PR 4020 and the migration looks safe to me.", 200.0, ROOM_CLAUDE),
    ]
    bundle, stamp = _render(monkeypatch, rows)
    assert "Claude (in the room, not Orion): I read PR 4020" in bundle.rendered
    assert "Orion: I read PR 4020" not in bundle.rendered
    assert stamp["peer_chars"] > 0
    assert stamp["orion_share"] == 0.0


def test_bound_off_measures_but_changes_nothing(monkeypatch):
    rows = [
        _row("u1", "short ask", "ok", 300.0),
        _row("o1", "", LONG_REPLY, 200.0, OUTREACH),
    ]
    bundle, stamp = _render(monkeypatch, rows, continuity_self_echo_bound_enabled=False)
    assert stamp["bound_enabled"] is False
    assert stamp["bound_fired"] is False
    assert stamp["orion_share"] > 0.9
    # Rendered exactly as before the bound existed: old label, fusion's own 800-char cut.
    assert "] Orion: Sentence 0" in bundle.rendered
    assert "Sentence 13" in bundle.rendered
    assert "reached out unprompted" not in bundle.rendered


def test_untagged_items_pass_through_and_count_as_unknown():
    items = [ca_item("x", "Recent sensor note", ca.UNKNOWN, 1.0)]
    items[0] = items[0].model_copy(update={"tags": ["sql"]})
    out, stamp = ca.apply_self_echo_bound(items, max_share=0.25, floor_chars=280)
    assert [it.snippet for it in out] == ["Recent sensor note"]
    assert stamp["unknown_chars"] == len("Recent sensor note")
    assert stamp["orion_share"] is None
