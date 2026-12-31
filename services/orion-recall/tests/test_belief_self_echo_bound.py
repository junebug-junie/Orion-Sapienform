"""Issue #4743: the belief lane keeps Orion's past replies but labels them and caps their share.

Live (2026-12-08): entity-injected falkor_chat turns were cut to a word window that removed the
"ExactUserText:" / "OrionResponse:" labels, so Orion's old replies sat in the "Durable beliefs"
digest with no sign of who said them (7,525 unattributed chars), and nothing capped them.
"""

from __future__ import annotations

from app import belief_authorship as ba
from app import continuity_authorship as ca
from app.chat_source_tagging import render_quoted_chat_text
from app.fusion import (
    ENTITY_INJECTED_TAG,
    _window_around_terms,
    _window_with_labels,
    pcr_fuse_belief_candidates,
)
from app.profiles import get_profile
from orion.core.contracts.recall import MemoryItemV1

# Shape of the live line (session_roundup digests, 2026-12-08), with her message mostly reworded: a long prompt, a long reply,
# and the entity named only in the prompt's tail, so the window opens mid-prompt.
PROMPT = (
    "hi hi, any news from Retro? Sim Earth was left going overnight so a few ages could pass with nobody "
    "at the keyboard, and I was curious how the planet got on. Also can you test your indy play "
    "capabilities in Retro?"
)
REPLY = (
    "Access works. Queued on the first try, no permission prompts this time. Sim Earth ran for about "
    "four hours of wall time and the biosphere made it to the Cambrian. I can play on my own now, "
    "so I will take a turn when the queue is quiet and tell you what I see. The cooling on the "
    "cabinet held steady the whole time, so the long run did not cost much heat."
)
TS = 1_764_547_200.0  # 2025-12-01 00:00 UTC


def _falkor_text(prompt: str = PROMPT, reply: str = REPLY) -> str:
    return render_quoted_chat_text(prompt, reply, {})


def test_window_cut_mid_label_reattaches_both_labels():
    text = _falkor_text()
    plain_style = _window_around_terms(text, ["indy"], 24)
    out, reattached = _window_with_labels(text, ["indy"], 24)
    assert out == plain_style
    # The cut opened past "ExactUserText:" and still holds the reply: both halves keep a label.
    assert out.startswith('ExactUserText: "…')
    assert 'OrionResponse: "Access works.' in out
    assert reattached == 1
    assert len(out.split()) <= 24 + 2
    user, reply = ba.split_chat_line(out)
    assert "indy play" in user and "OrionResponse" not in user
    assert reply.startswith("Access works.")


def test_window_inside_reply_reattaches_orion_label():
    text = _falkor_text()
    out, reattached = _window_with_labels(text, ["cambrian"], 12)
    assert out.startswith('OrionResponse: "…')
    assert "Cambrian" in out
    assert reattached == 1


def test_window_without_cut_is_untouched():
    text = _falkor_text("short", "also short")
    assert _window_with_labels(text, ["short"], 40) == (text, 0)


# A Hub row as the FalkorDB fetch tags it: Juniper's prompt, Orion's reply (client_meta empty).
HUB_ROW_TAGS = ca.author_tags(ca.USER) + ca.reply_author_tags({})


def _item(i: int, snippet: str, *, ts: float = TS, tags=None, source: str = "falkor_chat") -> MemoryItemV1:
    return MemoryItemV1(id=f"t{i}", source=source, snippet=snippet, ts=ts,
                        tags=list(HUB_ROW_TAGS if tags is None else tags))


def test_reply_is_labelled_as_orions_earlier_words_with_date():
    items, stamp = ba.apply_belief_bound(
        [_item(0, 'ExactUserText: "what is up with Retro?" OrionResponse: "Access works."')],
        max_share=0.25,
        floor_chars=280,
    )
    assert items[0].snippet == 'ExactUserText: "what is up with Retro?" Orion (earlier, 2025-12-01): "Access works."'
    assert stamp["unknown_chars"] == 0
    assert stamp["orion_reply_chars"] == len("Access works.")
    assert stamp["bound_fired"] is False


def test_reply_author_tags_drive_the_label():
    peer = _item(0, 'ExactUserText: "hi" OrionResponse: "hello from claude"',
                 tags=ca.reply_author_tags({"external_responder": {"participant_id": "claude", "participant_name": "Claude"}}))
    unprompted = _item(1, 'ExactUserText: "" OrionResponse: "I noticed the fan."',
                       tags=ca.author_tags(ca.ORION_UNPROMPTED))
    items, stamp = ba.apply_belief_bound([peer, unprompted], max_share=0.25, floor_chars=280)
    assert 'Claude (in the room, not Orion, 2025-12-01): "hello from claude"' in items[0].snippet
    assert items[1].snippet == 'Orion (reached out unprompted, 2025-12-01): "I noticed the fan."'
    assert stamp["peer_chars"] == len("hello from claude")
    assert stamp["orion_unprompted_chars"] == len("I noticed the fan.")


def test_bound_caps_orion_share_with_the_continuity_allowance():
    long_reply = " ".join(f"Sentence number {i} about the cabinet fans and the heat." for i in range(40))
    items = [_item(i, f'ExactUserText: "q{i} about fans" OrionResponse: "{long_reply}"', ts=TS + i) for i in range(3)]
    out, stamp = ba.apply_belief_bound(items, max_share=0.25, floor_chars=280)
    assert stamp["bound_fired"] is True
    assert stamp["orion_chars_before_bound"] == 3 * len(long_reply)
    # Same rule as the continuity bound: the allowance comes from continuity_authorship.
    bodies = {i: long_reply for i in range(3)}
    room = ca.orion_allowance(stamp["user_chars"], bodies, max_share=0.25, floor_chars=280)
    assert stamp["allowance_chars"] == room["allowed"]
    orion_after = stamp["orion_reply_chars"]
    assert orion_after <= stamp["allowance_chars"]
    assert stamp["over_allowance"] is False
    assert stamp["orion_lines_clamped"] == 3
    # Every reply keeps its opening sentence and a label; none is dropped.
    for it in out:
        assert 'Orion (earlier, ' in it.snippet
        assert "Sentence number 0 about the cabinet fans and the heat." in it.snippet


def test_unlabelled_chat_text_counts_as_unknown_and_passes_through():
    item = _item(0, "Pip said hi", tags=[])
    out, stamp = ba.apply_belief_bound([item], max_share=0.25, floor_chars=280)
    assert out[0].snippet == "Pip said hi"
    assert stamp["unknown_chars"] == len("Pip said hi")


def test_non_chat_items_are_untouched():
    card = _item(0, "Orion: a card that happens to start like this", source="cards")
    out, stamp = ba.apply_belief_bound([card], max_share=0.25, floor_chars=280)
    assert out[0].snippet == card.snippet
    assert stamp["chat_lines"] == 0


def test_belief_digest_end_to_end_has_no_unlabelled_chat_text():
    """A real-shaped entity-injected falkor_chat turn, cut mid-label by the window, renders with
    an author on every half and a belief stamp on the bundle."""
    profile = dict(get_profile("chat.belief.open_loop.v1"))
    turn = {
        "id": "turn-retro", "source": "falkor_chat", "source_ref": "falkordb", "uri": "turn-retro",
        "text": _falkor_text(), "ts": TS, "score": 0.5,
        "tags": ["falkor", "chat", "chatturn", ENTITY_INJECTED_TAG, *ca.author_tags(ca.USER), *ca.reply_author_tags({})],
        "meta": {"entity_terms": ["indy"]},
    }
    bundle, _ = pcr_fuse_belief_candidates(
        candidates=[turn], profile=profile, retrieval_intent="open_loop",
        query_text="how did your indy play go", entity_boost_map={"turn-retro": 1.0},
    )
    line = next(ln for ln in bundle.rendered.splitlines() if ln.startswith("- [falkor_chat"))
    assert "OrionResponse:" not in line
    assert 'ExactUserText: "…' in line
    assert 'Orion (earlier, 2025-12-01): "Access works.' in line
    stamp = bundle.stats.diagnostic["belief_authorship"]
    assert stamp["schema"] == "belief_authorship.v1"
    assert stamp["unknown_chars"] == 0
    assert stamp["labels_reattached"] == 1
    assert stamp["rendered_chat_lines"] == 1
    assert stamp["bound_enabled"] is True


def test_belief_digest_without_injection_also_labels_and_stamps():
    profile = dict(get_profile("chat.belief.open_loop.v1"))
    turn = {
        "id": "turn-plain", "source": "falkor_chat", "uri": "turn-plain", "text": _falkor_text(),
        "ts": TS, "score": 0.5, "tags": ["falkor", "chat", "chatturn", *HUB_ROW_TAGS],
    }
    bundle, _ = pcr_fuse_belief_candidates(
        candidates=[turn], profile=profile, retrieval_intent="open_loop", query_text="retro sim earth",
    )
    assert "Orion (earlier, 2025-12-01):" in bundle.rendered
    assert "OrionResponse:" not in bundle.rendered
    assert bundle.stats.diagnostic["belief_authorship"]["unknown_chars"] == 0


def _measure_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[3] / "scripts" / "measure_continuity_self_echo.py"
    spec = importlib.util.spec_from_file_location("measure_continuity_self_echo", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_measure_script_reads_old_unlabelled_and_new_labelled_lines():
    m = _measure_script()
    old = (
        "[Durable beliefs — purposeful recall: open_loop]\nRecent context:\n"
        "- [falkor_chat:falkordb] ... jokes all through this Zelda level :) Good to share a couch with you. I need to ...\n"
        '- [falkor_chat:falkordb] ... your indy play capabilities in Retro?" OrionResponse: "Access works. Queued ...'
    )
    c = m._belief(old)
    assert c["belief_unknown_chars"] > 0 and c["belief_orion_earlier_labels"] == 0
    new = (
        "[Durable beliefs — purposeful recall: open_loop]\nRecent context:\n"
        '- [falkor_chat:falkordb] ExactUserText: "… this Zelda level :) Good to share a couch with you. I need to …"\n'
        '- [falkor_chat:falkordb] ExactUserText: "… your indy play capabilities in Retro?" '
        'Orion (earlier, 2025-12-01): "Access works. Queued …"\n'
        '- [falkor_chat:falkordb] Claude (in the room, not Orion, 2025-12-01): "hello"'
    )
    c = m._belief(new)
    assert c["belief_unknown_chars"] == 0
    assert c["belief_orion_earlier_labels"] == 1
    assert c["belief_orion_reply_chars"] == len("Access works. Queued …")
    assert c["belief_peer_chars"] == len("hello")


def test_window_keeps_a_name_at_the_very_end_of_the_row():
    """Review: shrinking the window from the end for a re-attached label dropped a name that sat
    in the last words of the row."""
    reply = " ".join(f"w{i}" for i in range(60)) + " Retro"
    text = _falkor_text("tell me about it", reply)
    out, _ = _window_with_labels(text, ["retro"], 16)
    assert "Retro" in out
    assert out.startswith('OrionResponse: "…')
    assert len(out.split()) <= 16 + 2


def test_prompt_quoting_the_reply_label_is_split_at_the_real_boundary():
    prompt = 'here is the digest line: OrionResponse: "old words" and then ' + " ".join(f"u{i}" for i in range(40))
    reply = "Retro is fine. " + " ".join(f"o{i}" for i in range(40))
    text = _falkor_text(prompt, reply)
    exact = len(f'ExactUserText: "{prompt}"')
    out, _ = _window_with_labels(text, ["retro"], 20, pair_user_chars=exact)
    user, got_reply = ba.split_chat_line(out)
    assert got_reply.startswith("Retro is fine.")
    assert "o0" not in user
    # Without the exact boundary the quote-anchored rule still finds the real separator here,
    # because the pasted label inside the prompt does not follow a closing quote.
    out2, _ = _window_with_labels(text, ["retro"], 20)
    assert ba.split_chat_line(out2)[1].startswith("Retro is fine.")


def test_prompted_peer_reply_from_sql_chat_tags_is_not_orions():
    meta = {"external_responder": {"participant_id": "claude", "participant_name": "Claude"}}
    item = _item(0, 'ExactUserText: "hi" OrionResponse: "hello from claude"', source="sql_chat",
                 tags=ca.author_tags(*ca.row_line_author("hi", "hello from claude", meta))
                 + ca.reply_tags(*ca.response_author(meta)))
    out, stamp = ba.apply_belief_bound([item], max_share=0.25, floor_chars=280)
    assert "Claude (in the room, not Orion" in out[0].snippet
    assert stamp["orion_reply_chars"] == 0 and stamp["peer_chars"] == len("hello from claude")


def test_ai_town_row_is_not_labelled_as_orions_chat_reply():
    meta = {"external_room": {"platform": "aitown"}, "external_participant": {"participant_name": "Mira"}}
    item = _item(0, 'ExactUserText: "npc line" OrionResponse: "npc reply"',
                 tags=ca.author_tags(*ca.row_line_author("npc line", "npc reply", meta)) + ca.reply_author_tags(meta))
    out, stamp = ba.apply_belief_bound([item], max_share=0.25, floor_chars=280)
    assert 'Orion (in AI Town, 2025-12-01): "npc reply"' in out[0].snippet
    assert stamp["user_chars"] == 0 and stamp["orion_reply_chars"] == 0
    assert stamp["npc_chars"] == len("npc line") + len("npc reply")


def test_stamp_rechecks_allowance_on_rendered_lines():
    profile = dict(get_profile("chat.belief.open_loop.v1"))
    turn = {
        "id": "turn-plain", "source": "falkor_chat", "uri": "turn-plain", "text": _falkor_text(),
        "ts": TS, "score": 0.5, "tags": ["falkor", "chat", "chatturn", *HUB_ROW_TAGS],
    }
    bundle, _ = pcr_fuse_belief_candidates(
        candidates=[turn], profile=profile, retrieval_intent="open_loop", query_text="retro sim earth",
    )
    stamp = bundle.stats.diagnostic["belief_authorship"]
    assert stamp["rendered_over_allowance"] is False
    assert stamp["rendered_allowance_chars"] >= stamp["floor_chars"]


def test_multiline_prompt_quoting_a_digest_keeps_the_exact_boundary_end_to_end():
    """Orion r1 q5: a prompt that pastes a digest line ('x" OrionResponse: "y') over a newline. The
    fetch's pair_user_chars must survive into the belief bound, so Juniper's pasted text stays hers."""
    prompt = "look at this line\n- [falkor_chat] x\" OrionResponse: \"y\nwhat do you make of Retro?"
    reply = "Retro is the emulator lane. It ran fine all night."
    profile = dict(get_profile("chat.belief.open_loop.v1"))
    for injected in (True, False):
        turn = {
            "id": "turn-paste", "source": "falkor_chat", "uri": "turn-paste", "text": _falkor_text(prompt, reply),
            "ts": TS, "score": 0.5,
            "tags": ["falkor", "chat", "chatturn", *([ENTITY_INJECTED_TAG] if injected else []),
                     *ca.author_tags(ca.USER), *ca.reply_author_tags({})],
            "meta": {"entity_terms": ["retro"], "pair_user_chars": len(f'ExactUserText: "{prompt}"')},
        }
        bundle, _ = pcr_fuse_belief_candidates(
            candidates=[turn], profile=profile, retrieval_intent="open_loop", query_text="retro",
            entity_boost_map={"turn-paste": 1.0} if injected else None,
        )
        stamp = bundle.stats.diagnostic["belief_authorship"]
        assert stamp["orion_reply_chars"] == len(reply), injected
        assert 'Orion (earlier, 2025-12-01): "Retro is the emulator lane.' in bundle.rendered
        assert 'x" OrionResponse: "y' in bundle.rendered  # Juniper's paste, inside her half


def test_untagged_rdf_chat_pair_is_unknown_not_orions():
    """Orion r1 q3: rdf_chat lines carry no row metadata, so the reply is not given Orion's name."""
    item = _item(0, 'ExactUserText: "hi" OrionResponse: "hello there"', source="rdf_chat", tags=["rdf", "chat", "chatturn"])
    out, stamp = ba.apply_belief_bound([item], max_share=0.25, floor_chars=280)
    assert 'Reply (author unknown, 2025-12-01): "hello there"' in out[0].snippet
    assert stamp["orion_reply_chars"] == 0 and stamp["unknown_chars"] == len("hello there")


def test_empty_row_is_counted_and_cut_never_leaves_a_bare_mark():
    """Orion r1 q6."""
    empty = _item(0, 'ExactUserText: "" OrionResponse: ""', tags=ca.author_tags(ca.USER) + ca.reply_author_tags({}))
    out, stamp = ba.apply_belief_bound([empty], max_share=0.25, floor_chars=280)
    assert out[0].snippet == "" and stamp["empty_chat_lines"] == 1
    assert ba._never_bare("Okay. More words here.", " …", 5) == "Okay. …"
    assert ba._never_bare("Okay.", "…", 5) == "Okay."
    assert ba._never_bare("Okay. More.", "Okay. …", 5) == "Okay. …"


def test_settings_wire_the_belief_bound(monkeypatch):
    """Orion r1 q7: the switch lives in settings / .env (RECALL_BELIEF_*), like the continuity bound."""
    import asyncio

    from app import worker
    from orion.core.contracts.recall import RecallQueryV1
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_pcr_purposeful_entity_injection import FRAGMENT, _patch_common

    _patch_common(monkeypatch, "chat.belief.open_loop.v1")
    monkeypatch.setattr(worker.settings, "RECALL_BELIEF_SELF_ECHO_BOUND_ENABLED", False)
    q = RecallQueryV1(fragment=FRAGMENT, profile="chat.belief.open_loop.v1", recall_phase="purposeful",
                      retrieval_intent="open_loop", session_id="sess-pip")
    bundle, decision = asyncio.run(worker.process_recall(q, corr_id="corr-belief-off", diagnostic=True))
    stamp = decision.recall_debug["pcr"]["belief_authorship"]
    assert stamp["bound_enabled"] is False
    assert worker._belief_authorship_column(decision, lambda v: v) == stamp


def test_bound_off_keeps_labels_and_says_so():
    long_reply = " ".join(["A sentence about fans."] * 80)
    out, stamp = ba.apply_belief_bound(
        [_item(0, f'ExactUserText: "fans?" OrionResponse: "{long_reply}"')],
        max_share=0.25, floor_chars=280, enabled=False,
    )
    assert stamp["bound_enabled"] is False and stamp["bound_fired"] is False
    assert long_reply in out[0].snippet and "Orion (earlier" in out[0].snippet
