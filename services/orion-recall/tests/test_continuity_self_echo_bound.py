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
    assert stamp["latest_user_line_kept"] is True
    assert stamp["orion_share_before_bound"] > 0.9
    allowed = max(int(0.25 / 0.75 * stamp["user_chars"]), 280)
    assert stamp["orion_unprompted_chars"] <= allowed
    assert 'Older_user_turn: "can you check whether the fan stalled again tonight please?"' in bundle.rendered
    assert "Orion (reached out unprompted): Sentence 0" in bundle.rendered
    assert stamp["latest_user_line_kept"] is True
    assert stamp["orion_lines_clamped"] == 1
    # Oldest first: the user line (t=300) is newer than the outreach (t=200), so it is last.
    assert bundle.rendered.rstrip().endswith('Older_user_turn: "can you check whether the fan stalled again tonight please?"')


def test_bound_keeps_every_orion_opening_and_gives_the_rest_to_the_newest(monkeypatch):
    rows = [
        _row("o_new", "", "NEWEST " + LONG_REPLY, 300.0, OUTREACH),
        _row("o_old", "", "OLDEST " + LONG_REPLY, 100.0, OUTREACH),
    ]
    bundle, stamp = _render(monkeypatch, rows)
    assert stamp["bound_fired"] is True
    # Orion r2 q1: the older line keeps its opening sentence; it is not dropped.
    assert "OLDEST Sentence 0 of Orion's long reply about the cabinet heat." in bundle.rendered
    assert "NEWEST Sentence 0" in bundle.rendered and "NEWEST" in bundle.rendered
    assert "OLDEST Sentence 1" not in bundle.rendered
    by_id = {it.id: str(it.snippet) for it in bundle.items}
    assert "Sentence 1" in by_id["o_new"]  # the room past the openings went to the newest
    assert stamp["orion_lines_dropped"] == 0
    assert stamp["orion_lines_clamped"] == 2
    # No user words in the thread: Orion keeps the floor, not nothing.
    assert 0 < stamp["orion_unprompted_chars"] <= 280 + 4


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


# --- review round 1 -----------------------------------------------------------------------


def _thread(bundle):
    return [ln.split("] ", 1)[1] for ln in bundle.rendered.split("\n") if ln.startswith("- [")]


def test_thread_renders_oldest_first_even_when_orion_spoke_last(monkeypatch):
    rows = [
        _row("o_newest", "", "Fan stalled again at 21:40, logged it.", 990.0, OUTREACH),
        _row("u_old", "is the fan ok?", "Yes.", 700.0),
        _row("o_mid", "", "Closet is at 31 C, I am watching it.", 800.0, OUTREACH),
        _row("u_new", "tell me if it stalls", "Will do.", 900.0),
    ]
    bundle, stamp = _render(monkeypatch, rows)
    thread = _thread(bundle)
    assert [t.split(":")[0] for t in thread] == [
        "Older_user_turn",
        "Orion (reached out unprompted)",
        "Older_user_turn",
        "Orion (reached out unprompted)",
    ]
    assert "is the fan ok?" in thread[0] and "tell me if it stalls" in thread[2]
    assert stamp["latest_user_line_kept"] is True


def test_latest_user_line_kept_reads_false_when_the_budget_cuts_it(monkeypatch):
    rows = [
        _row("u_old", "an older question " * 10, "ok", 100.0),
        _row("u_new", "the newest question " * 10, "ok", 300.0),
    ]
    bundle, stamp = _render(monkeypatch, rows, render_budget_tokens=40)
    assert "the newest question" not in bundle.rendered
    assert stamp["latest_user_line_kept"] is False
    assert stamp["rendered_lines"] == len(bundle.items)


def test_user_lines_are_capped_at_280_by_the_user_only_render_and_counted_as_rendered(monkeypatch):
    long_prompt = "word " * 120  # 600 chars
    bundle, stamp = _render(monkeypatch, [_row("u1", long_prompt, "ok", 100.0)])
    line = _thread(bundle)[0]
    assert line.startswith('Older_user_turn: "') and line.endswith('…"')
    assert stamp["user_chars"] <= 280


def test_same_orion_reply_does_not_drop_a_different_user_prompt(monkeypatch):
    reply = "I checked the closet sensors and everything reads normal right now."
    rows = [_row("u1", "is the fan ok?", reply, 200.0), _row("u2", "is the closet ok?", reply, 100.0)]
    bundle, stamp = _render(monkeypatch, rows)
    assert "is the fan ok?" in bundle.rendered
    assert "is the closet ok?" in bundle.rendered
    assert stamp["rendered_lines"] == 2


def test_empty_orion_row_never_renders_as_a_bare_label(monkeypatch):
    rows = [_row("u1", "hello there", "hi", 200.0), _row("o1", "", "", 100.0, OUTREACH)]
    bundle, _ = _render(monkeypatch, rows)
    assert "reached out unprompted):" not in bundle.rendered
    assert not any(t.rstrip().endswith(":") for t in _thread(bundle))


def test_orionresponse_inside_juniper_words_is_not_leaked_orion_text():
    item = ca_item("u1", 'Older_user_turn: "she said "OrionResponse: no" to me"', ca.USER, 1.0)
    m = ca.measure([item])
    assert m["orion_reply_chars"] == 0
    assert m["orion_share"] == 0.0


def test_failed_user_only_render_still_counts_the_leak():
    item = ca_item("u1", 'ExactUserText: "is it hot?" OrionResponse: "Yes, the cabinet is at 34 C', ca.USER, 1.0)
    m = ca.measure([item])
    assert m["user_chars"] == len("is it hot?")
    assert m["orion_reply_chars"] == len("Yes, the cabinet is at 34 C")


def test_message_rows_are_tagged_by_role():
    assert ca.message_role_author("assistant") == ca.ORION_REPLY
    assert ca.message_role_author("user") == ca.USER
    assert ca.message_role_author("system") == ca.UNKNOWN
    m = ca.measure([ca_item("m1", "user: the fan stalled", ca.USER, 1.0)])
    assert m["user_chars"] == len("the fan stalled")


def test_other_user_only_profiles_also_stop_leaking_long_replies():
    """assist.light.v1 / chat.story.kids.v1 share render_transcript_user_only: their rendered text
    is user-only for long pairs too now (and the item snippet holds only the user line)."""
    from app.fusion import fuse_candidates

    text = sql_chat.render_quoted_chat_text("short ask", LONG_REPLY, None)
    bundle, _ = fuse_candidates(
        candidates=[{"id": "p1", "source": "sql_chat", "text": text, "ts": 1.0, "score": 0.75}],
        profile={"profile": "assist.light.v1", "render_transcript_user_only": True, "render_budget_tokens": 400},
    )
    assert "OrionResponse" not in bundle.rendered
    assert bundle.items[0].snippet == 'Older_user_turn: "short ask"'


def test_share_setting_is_clamped():
    assert ca.clamp_share(1.0) == 0.95
    assert ca.clamp_share(-1) == 0.0
    assert ca.clamp_share("x") == 0.25


def test_worker_puts_the_stamp_in_recall_debug_pcr(monkeypatch):
    from app import worker
    from orion.core.contracts.recall import RecallQueryV1

    monkeypatch.setattr(worker.settings, "RECALL_PCR_ENABLED", True)
    monkeypatch.setattr(worker.settings, "RECALL_ENABLE_SQL_CHAT", True)
    monkeypatch.setattr(worker.settings, "RECALL_ENABLE_SQL_TIMELINE", False)
    monkeypatch.setattr(worker.settings, "RECALL_ENABLE_RDF", False)
    monkeypatch.setattr(worker.settings, "RECALL_INTENT_ROUTING_ENABLED", False)
    monkeypatch.setattr(worker.settings, "RECALL_LIVED_MEMORY_ENABLED", False)
    monkeypatch.setattr(worker, "get_profile", lambda _name: {
        "profile": "chat.continuity.v1", "enable_query_expansion": False, "enable_anchor_candidates": False,
        "enable_sql_timeline": False, "enable_sql_chat": True, "sql_chat_top_k": 6, "sql_since_minutes": 120,
        "max_total_items": 6, "render_budget_tokens": 1200, "render_lane": "continuity",
        "render_transcript_user_only": True,
    })

    import time

    now = time.time()  # recall drops sql_chat rows older than the profile's window

    async def _fetch_pairs(**kwargs):
        return [
            sql_chat.ChatItem(id="u1", ts=now - 60, text=sql_chat.render_quoted_chat_text("short ask", "ok", None),
                              source_ref="chat_history_log", author=ca.USER),
            sql_chat.ChatItem(id="o1", ts=now - 120, text=sql_chat.render_quoted_chat_text("", LONG_REPLY, OUTREACH),
                              source_ref="chat_history_log", author=ca.ORION_UNPROMPTED),
        ]

    async def _empty(**kwargs):
        return []

    async def _anchor(**kwargs):
        return [], {}

    monkeypatch.setattr(worker, "fetch_chat_history_pairs", _fetch_pairs)
    monkeypatch.setattr(worker, "fetch_chat_messages", _empty)
    monkeypatch.setattr(worker, "_fetch_anchor_candidates", _anchor)
    q = RecallQueryV1(fragment="did it stall", profile="chat.continuity.v1", recall_phase="continuity", session_id="s")
    _bundle, decision = asyncio.run(worker.process_recall(q, corr_id="corr-echo-stamp"))
    stamp = decision.recall_debug["pcr"]["continuity_authorship"]
    assert stamp["schema"] == ca.SCHEMA
    assert stamp["bound_fired"] is True
    assert decision.recall_debug["selected_ids_source"] == "fusion_pre_bound"
    assert decision.selected_ids[: len(stamp["fusion_selected_ids"])] == stamp["fusion_selected_ids"]


# --- Orion review round 1 (PR #4679) -----------------------------------------------------


def test_unclosed_fence_counts_as_juniper_not_quoted():
    # The user-only render cuts at 280 chars, so a lone opening fence is usually a cut fence.
    line = 'Older_user_turn: "here is the log ```ERROR fan stalled at 21:40 and again at 22:10"'
    m = ca.measure([ca_item("u1", line, ca.USER, 1.0)])
    assert m["quoted_chars"] == 0
    assert m["user_chars"] == len('here is the log ```ERROR fan stalled at 21:40 and again at 22:10')


def test_closed_fence_still_counts_as_quoted():
    line = 'Older_user_turn: "see ```trace line``` please"'
    m = ca.measure([ca_item("u1", line, ca.USER, 1.0)])
    assert m["quoted_chars"] == len("```trace line```")


def test_untagged_lines_get_a_stamp_and_are_never_capped():
    from app.fusion import render_continuity_bundle

    cands = [{"id": "x1", "source": "sql_chat", "text": "Orion: " + LONG_REPLY, "ts": 5.0, "score": 0.75}]
    bundle, _ = render_continuity_bundle(candidates=cands, profile=dict(CONTINUITY_PROFILE), query_text="")
    stamp = bundle.stats.diagnostic["continuity_authorship"]
    assert stamp["unknown_lines"] == 1
    assert stamp["unknown_chars"] > 0
    assert stamp["bound_fired"] is False
    assert stamp["orion_share"] is None


def test_stamp_says_the_floor_set_orions_room_on_live_shapes(monkeypatch):
    # Live shape: Juniper ~355 chars in the window, outreach median 669 chars.
    rows = [
        _row("u1", "x " * 177, "ok", 300.0),
        _row("o1", "", LONG_REPLY[:669], 200.0, OUTREACH),
    ]
    _, stamp = _render(monkeypatch, rows)
    assert stamp["bound_fired"] is True
    assert stamp["allowance_from"] == "floor"
    assert stamp["allowance_chars"] == 280


def test_stamp_keeps_fusion_picks_apart_from_rendered_ids(monkeypatch):
    rows = [
        _row("o_new", "", "NEWEST " + LONG_REPLY, 300.0, OUTREACH),
        _row("o_empty", "", "", 200.0, OUTREACH),
        _row("o_old", "", "OLDEST " + LONG_REPLY, 100.0, OUTREACH),
    ]
    bundle, stamp = _render(monkeypatch, rows)
    assert "o_empty" in stamp["not_rendered_ids"]
    assert set(stamp["fusion_selected_ids"]) >= {"o_new", "o_old"}
    assert stamp["rendered_ids"] == [it.id for it in bundle.items]
    assert "o_empty" not in stamp["rendered_ids"]


# --- Orion review round 2 (PR #4679) -----------------------------------------------------


def test_a_long_newest_outreach_does_not_starve_older_orion_lines():
    # Live week 12-01..07: unprompted median 1,923 chars. One such line used to eat the whole
    # 280-char floor and every older Orion line dropped.
    items = [
        ca_item("o1", 'Orion: "First outreach about the fan. More detail follows here."', ca.ORION_UNPROMPTED, 100.0),
        ca_item("o2", 'Orion: "Second outreach about the closet. More detail follows."', ca.ORION_UNPROMPTED, 200.0),
        ca_item("o3", 'Orion: "' + "Newest long outreach opening. " + LONG_REPLY + '"', ca.ORION_UNPROMPTED, 300.0),
    ]
    out, stamp = ca.apply_self_echo_bound(items, max_share=0.25, floor_chars=280)
    text = " | ".join(str(it.snippet) for it in out)
    assert stamp["bound_fired"] is True
    assert stamp["orion_lines_dropped"] == 0
    assert "First outreach about the fan." in text
    assert "Second outreach about the closet." in text
    assert "Newest long outreach opening." in text
    assert stamp["allowance_chars"] >= stamp["orion_openings_chars"]


def test_leaked_reply_in_a_user_line_is_removed_not_charged_to_outreach():
    # Orion r2 q2: leak chars inside a user-tagged line used to count toward Orion's total and
    # fire the bound, but the cut only walked Orion lines -- outreach was cut, the leak stayed.
    leak = 'ExactUserText: "is the fan ok?" OrionResponse: "' + LONG_REPLY + '"'
    outreach = "The fan stalled twice tonight. I logged both stalls."
    items = [
        ca_item("u1", leak, ca.USER, 300.0),
        ca_item("o1", 'Orion: "' + outreach + '"', ca.ORION_UNPROMPTED, 200.0),
    ]
    assert ca.measure(items)["orion_reply_chars"] > 280  # the leak is there before the bound
    out, stamp = ca.apply_self_echo_bound(items, max_share=0.25, floor_chars=280)
    text = " | ".join(str(it.snippet) for it in out)
    assert "Sentence 3 of Orion" not in text  # leak gone
    assert 'Older_user_turn: "is the fan ok?"' in text
    assert outreach in text  # legit outreach untouched
    assert stamp["bound_fired"] is False
    assert stamp["user_lines_releaned"] == 1
    assert stamp["leaked_reply_chars_removed"] > 280
    assert stamp["orion_reply_chars"] == 0


def test_untimed_orion_line_gets_room_after_the_newest_timed_line():
    # Orion r2 q5: -(ts or 0.0) sorted an untimed line ahead of every timed one.
    items = [
        ca_item("o_untimed", 'Orion: "UNTIMED opening. ' + LONG_REPLY + '"', ca.ORION_UNPROMPTED, None),
        ca_item("o_new", 'Orion: "NEWEST opening. ' + LONG_REPLY + '"', ca.ORION_UNPROMPTED, 300.0),
    ]
    out, stamp = ca.apply_self_echo_bound(items, max_share=0.25, floor_chars=280)
    by_id = {it.id: str(it.snippet) for it in out}
    assert "NEWEST opening. Sentence 0" in by_id["o_new"]  # extra room went to the timed line
    assert "UNTIMED opening." in by_id["o_untimed"]
    assert "Sentence 0" not in by_id["o_untimed"]


def test_worker_selected_ids_stay_fusion_picks():
    from types import SimpleNamespace

    from app import worker

    bundle = SimpleNamespace(
        items=[SimpleNamespace(id="o_new"), SimpleNamespace(id="lived_1")],
        stats=SimpleNamespace(diagnostic={"continuity_authorship": {
            "fusion_selected_ids": ["o_new", "o_empty"], "rendered_ids": ["o_new"],
        }}),
    )
    assert worker._recall_selected_ids(bundle) == (["o_new", "o_empty", "lived_1"], "fusion_pre_bound")
    plain = SimpleNamespace(items=[SimpleNamespace(id="a")], stats=SimpleNamespace(diagnostic={}))
    assert worker._recall_selected_ids(plain) == (["a"], "fusion_unbounded")
    # Orion r3 q4: a stamp without the pre-bound list is marked, never passed off as fusion's picks.
    broken = SimpleNamespace(items=[SimpleNamespace(id="a")],
                             stats=SimpleNamespace(diagnostic={"continuity_authorship": {"rendered_ids": ["a"]}}))
    assert worker._recall_selected_ids(broken) == (["a"], "post_bound_fallback")


# --- Orion review round 3 (PR #4679) -----------------------------------------------------


def test_outreach_only_thread_has_no_share_and_is_flagged():
    items = [ca_item("o1", 'Orion: "The fan stalled. I logged it."', ca.ORION_UNPROMPTED, 1.0)]
    m = ca.measure(items)
    assert m["orion_share"] is None
    assert m["outreach_only"] is True
    m2 = ca.measure([ca_item("u1", 'Older_user_turn: "hi"', ca.USER, 1.0)] + items)
    assert m2["outreach_only"] is False and m2["orion_share"] is not None


def test_opening_of_a_body_with_no_sentence_end_is_capped_at_the_floor():
    body = "word " * 400  # 2,000 chars, no sentence end
    assert ca.opening_sentence_len(body) == len(body)
    assert ca.opening_sentence_len(body, 280) == 280
    items = [
        ca_item("o1", 'Orion: "' + body + '"', ca.ORION_UNPROMPTED, 1.0),
        ca_item("o2", 'Orion: "' + body + '"', ca.ORION_UNPROMPTED, 2.0),
    ]
    out, stamp = ca.apply_self_echo_bound(items, max_share=0.25, floor_chars=280)
    assert stamp["orion_openings_chars"] <= 2 * 280
    assert stamp["over_allowance"] is False
    assert stamp["orion_unprompted_chars"] <= stamp["allowance_chars"]



def test_every_cut_line_ends_with_the_ellipsis_and_is_named():
    # Orion r2 on PR #4741, q7: a cut at the opening sentence used to drop text with no mark.
    items = [
        ca_item("o_old", 'Orion: "OLD opening sentence here. ' + LONG_REPLY + '"', ca.ORION_UNPROMPTED, 100.0),
        ca_item("o_new", 'Orion: "NEW opening sentence here. ' + LONG_REPLY + '"', ca.ORION_UNPROMPTED, 200.0),
        ca_item("o_short", 'Orion: "Short and whole."', ca.ORION_UNPROMPTED, 150.0),
    ]
    out, stamp = ca.apply_self_echo_bound(items, max_share=0.25, floor_chars=280)
    by_id = {it.id: str(it.snippet) for it in out}
    assert stamp["bound_fired"] is True
    assert sorted(stamp["orion_cut_line_ids"]) == ["o_new", "o_old"]
    for rid in stamp["orion_cut_line_ids"]:
        assert by_id[rid].endswith(ca._ELLIPSIS), by_id[rid]
    assert "Short and whole." in by_id["o_short"] and ca._ELLIPSIS not in by_id["o_short"]
    assert "OLD opening sentence here." in by_id["o_old"]
    assert stamp["over_allowance"] is False


def _long(prefix):
    return 'Orion: "' + prefix + " " + LONG_REPLY + '"'


def test_cut_never_ends_mid_word_when_the_opening_sits_at_the_floor():
    # Review on PR #4741: an opening at or just past floor_chars was cut mid-word.
    for floor in (40, 41, 42, 60):
        opening = ("word " * 20)[: floor - 1].rstrip() + "."
        items = [ca_item("o1", _long(opening), ca.ORION_UNPROMPTED, 1.0),
                 ca_item("o2", _long(opening), ca.ORION_UNPROMPTED, 2.0)]
        out, stamp = ca.apply_self_echo_bound(items, max_share=0.25, floor_chars=floor)
        for it in out:
            body = str(it.snippet).partition(": ")[2].strip('"')
            assert body.endswith(ca._ELLIPSIS), body
            kept = body[: -len(ca._ELLIPSIS)].rstrip()
            assert kept.endswith(("word", "word.", ".")), (floor, body)
        assert stamp["over_allowance"] is False


def test_body_with_no_sentence_end_is_cut_at_a_word_with_the_mark():
    body = "alpha beta gamma delta " * 60
    items = [ca_item("o1", 'Orion: "' + body + '"', ca.ORION_UNPROMPTED, 1.0),
             ca_item("o2", 'Orion: "' + body + '"', ca.ORION_UNPROMPTED, 2.0)]
    out, stamp = ca.apply_self_echo_bound(items, max_share=0.25, floor_chars=280)
    for it in out:
        text = str(it.snippet).partition(": ")[2]
        assert text.endswith(ca._ELLIPSIS)
        assert text[: -len(ca._ELLIPSIS)].rstrip().split()[-1] in {"alpha", "beta", "gamma", "delta"}
    assert stamp["over_allowance"] is False


def test_tiny_floor_is_raised_so_cut_lines_keep_words():
    items = [ca_item("o1", _long("First sentence here."), ca.ORION_UNPROMPTED, 1.0)]
    for floor in (0, 1, 3):
        out, stamp = ca.apply_self_echo_bound(items, max_share=0.25, floor_chars=floor)
        assert stamp["floor_chars"] == ca.MIN_FLOOR_CHARS
        assert "First sentence here." in str(out[0].snippet)


# --- Orion r3 on PR #4741, q1: one turn, one line --------------------------------------------


def test_same_turn_from_two_chat_backends_renders_once(monkeypatch):
    rows = [_row("t-1", "is the fan stalled again", "Checking the cabinet fan now.", 1_700_000_000.0)]
    cands = _candidates(monkeypatch, rows)
    # FalkorDB copy of the same chat_history_log row: same turn id, text from the same columns.
    falkor = {**cands[0], "source": "falkor_chat", "source_ref": "falkordb", "uri": "t-1",
              "text": cands[0]["text"] + " ", "score": 0.5, "tags": ["falkor", "chat", "chatturn", "author:user"]}
    bundle, _ = render_continuity_bundle(candidates=cands + [falkor], profile=dict(CONTINUITY_PROFILE), query_text="")
    stamp = bundle.stats.diagnostic["continuity_authorship"]
    assert stamp["fusion_selected_ids"] == ["t-1"]
    assert stamp["duplicate_turn_ids"] == 0
    assert bundle.rendered.count("is the fan stalled again") == 1


def test_stamp_counts_a_turn_id_selected_twice(monkeypatch):
    from app.fusion import _bound_continuity_self_echo

    rows = [_row("t-1", "is the fan stalled again", "Checking.", 1_700_000_000.0),
            _row("t-2", "and the closet temp", "Reading it.", 1_700_000_060.0)]
    bundle, _ = _render(monkeypatch, rows)
    # A path that bypasses fusion's turn-id key (e.g. a new source) would leave two items with
    # one id; the stamp must count it so acceptance fails.
    first = bundle.items[0]
    bundle.items = [first, first.model_copy()] + list(bundle.items[1:])
    stamp = _bound_continuity_self_echo(bundle, dict(CONTINUITY_PROFILE))
    assert stamp["duplicate_turn_ids"] == 1
