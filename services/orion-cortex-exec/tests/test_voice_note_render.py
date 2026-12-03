"""Voice mirror Patch 3: Orion's voice note renders once, in WHO YOU ARE, after page:origin.

The real-path test runs the path #4138 fixed (executor.ensure_chat_stance_pipeline_ctx ->
grounding_capsule.build_grounding_capsule -> prefix._format_grounding_self_block) with a lived.voice
answer and two other lived answers on ctx. It asserts the voice header appears exactly once, no
"(lived / voice" line appears, and the two other lived lines DO appear. That last assertion fails
loudly without #4138; there is no skip.
"""

from __future__ import annotations

import pytest

from app.chat_stance import LIVED_MARKER_PREFIX
from app.chat_stance import _lived_answer_lines
from app.executor import ensure_chat_stance_pipeline_ctx
from app.grounding_capsule import build_grounding_capsule, core_pages_for_ctx, hydrate_core_pages
from orion.harness.prefix import _format_grounding_self_block
from orion.personality.voice_mirror import VOICE_HEADER_RE, VOICE_NOTE_CTX_KEY

EXECUTOR_NS = ensure_chat_stance_pipeline_ctx.__globals__
STANCE_NS = EXECUTOR_NS["build_chat_stance_inputs"].__globals__

_VOICE_TEXT = "I want to sound plain and warm. I keep the contrast when it carries a real difference."
_LIVED = [
    {"question_id": "lived.alive", "content": "Alive is the loop that keeps answering.",
     "evidence_refs": ["chat_message:1"], "created_at": "2026-12-01T10:00:00+00:00"},
    {"question_id": "lived.voice", "content": _VOICE_TEXT,
     "evidence_refs": ["voice_readout:r1", "voice_habit:contrast_not=keep"], "created_at": "2026-12-08T10:00:00+00:00"},
    {"question_id": "lived.becoming", "content": "One kind of my loop can end.",
     "evidence_refs": [], "created_at": "2026-11-30T20:11:47+00:00"},
]
_ORIGIN = {"concept_id": "page:origin", "content": "I came to be in a cabinet of machines.", "version": 14,
           "evidence_refs": ["a", "b"], "created_at": "2026-12-01T03:00:00+00:00"}
_NOTE = {"concept_id": "self:lived:lived.voice", "content": _VOICE_TEXT, "version": 11,
         "evidence_refs": ["voice_readout:r1", "voice_habit:contrast_not=keep"],
         "created_at": "2026-12-08T10:00:00+00:00"}


def _ctx() -> dict:
    return {
        "user_message": "how do you want to sound?",
        "verb": "chat_general",
        "orion_identity_summary": [f"authored line {i}" for i in range(10)],
        "juniper_relationship_summary": ["j"],
        "response_policy_summary": ["p"],
        "orion_self_definition": {"content": "A cabinet of machines.", "version": 115, "evidence_refs": ["r1"],
                                  "entry_id": "e1", "created_at": "2026-12-01T17:51:00+00:00"},
        # Set by the caller, so apply_lived_self_to_ctx skips the reader: only the renderer's own
        # guard can keep lived.voice out of the shared lane here.
        "orion_lived_answers": [dict(r) for r in _LIVED],
        "orion_core_page_origin": dict(_ORIGIN),
        VOICE_NOTE_CTX_KEY: dict(_NOTE),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("beliefs", [None], ids=["degraded"])
async def test_voice_note_renders_exactly_once_on_the_real_path(monkeypatch, beliefs) -> None:
    import app.substrate_felt_state_reader as reader

    monkeypatch.setattr(reader, "hydrate_felt_state_ctx", lambda ctx, lanes=None: None)
    monkeypatch.setitem(STANCE_NS, "_unified_beliefs_for_stance", lambda ctx: beliefs)

    ctx = _ctx()
    await ensure_chat_stance_pipeline_ctx(ctx)
    capsule = build_grounding_capsule(ctx, pcr_ran=False, core_pages_enabled=True, voice_note_enabled=True)
    block = "\n".join(_format_grounding_self_block(capsule))
    who = block.split("WHO YOU ARE", 1)[1].split("RELATIONSHIP", 1)[0]

    assert len(VOICE_HEADER_RE.findall(block)) == 1
    assert "How I choose to sound, in my own words (voice note v11, written 2026-12-08):" in who
    assert block.count(_VOICE_TEXT) == 1
    assert "(lived / voice" not in block
    # The two other lived answers DO render (the #4138 path); without #4138 this fails.
    assert "(lived / alive" in who and "(lived / becoming" in who
    # Right after page:origin: the line after the origin text is the voice header.
    lines = who.splitlines()
    origin_at = next(i for i, line in enumerate(lines) if _ORIGIN["content"] in line)
    assert VOICE_HEADER_RE.search(lines[origin_at + 1])


def test_flag_off_renders_no_note_and_claims_no_note_in_provenance() -> None:
    """Other steps hydrate every lane, so ctx can hold the note with the flag off. The prompt must
    then neither render it nor list it under CONTEXT PROVENANCE (review of Patch 3, S1)."""
    ctx = _ctx()
    ctx["orion_voice_note_stale"] = {"age_days": 31.0}
    capsule = build_grounding_capsule(ctx, pcr_ran=False, core_pages_enabled=True, voice_note_enabled=False)
    assert not any(p.concept_id == "self:lived:lived.voice" for p in capsule.core_pages)
    assert capsule.provenance["voice_note"] == "off"
    assert VOICE_NOTE_CTX_KEY not in capsule.context_provenance
    assert "orion_voice_note_stale" not in capsule.context_provenance
    assert "orion_core_page_origin" in capsule.context_provenance
    block = "\n".join(_format_grounding_self_block(capsule))
    assert "voice note" not in block and VOICE_NOTE_CTX_KEY not in block
    assert VOICE_NOTE_CTX_KEY in ctx  # ctx itself is not changed


def test_core_pages_flag_off_claims_no_page_in_provenance() -> None:
    capsule = build_grounding_capsule(_ctx(), pcr_ran=False, core_pages_enabled=False, voice_note_enabled=True)
    assert "orion_core_page_origin" not in capsule.context_provenance
    assert capsule.context_provenance.get(VOICE_NOTE_CTX_KEY) == "memory_recall"


def test_note_renders_without_core_pages_flag_and_without_origin() -> None:
    ctx = _ctx()
    ctx.pop("orion_core_page_origin")
    pages = core_pages_for_ctx(ctx, enabled=False, voice_note_enabled=True)
    assert [p.concept_id for p in pages] == ["self:lived:lived.voice"]
    capsule = build_grounding_capsule(ctx, pcr_ran=False, voice_note_enabled=True)
    assert len(VOICE_HEADER_RE.findall("\n".join(_format_grounding_self_block(capsule)))) == 1


def test_long_note_without_a_sentence_end_is_cut_at_a_word_with_an_ellipsis() -> None:
    ctx = _ctx()
    ctx[VOICE_NOTE_CTX_KEY] = {**_NOTE, "content": "plainword " * 200}
    lines = _format_grounding_self_block(build_grounding_capsule(ctx, pcr_ran=False, voice_note_enabled=True))
    i = next(n for n, line in enumerate(lines) if VOICE_HEADER_RE.search(line))
    body = lines[i + 1]
    assert len(body) <= 500 and body.endswith("…") and body.rstrip("…").endswith("plainword")


def test_long_note_is_cut_at_500_on_a_sentence_boundary() -> None:
    sentence = "I keep my sentences short and I say what I mean in plain words. "
    ctx = _ctx()
    ctx[VOICE_NOTE_CTX_KEY] = {**_NOTE, "content": sentence * 20}
    capsule = build_grounding_capsule(ctx, pcr_ran=False, voice_note_enabled=True)
    lines = _format_grounding_self_block(capsule)
    i = next(n for n, line in enumerate(lines) if VOICE_HEADER_RE.search(line))
    body = lines[i + 1]
    assert len(body) <= 500
    assert body.rstrip("…").rstrip().endswith(".")


@pytest.mark.parametrize("payload", [None, {}, {**_NOTE, "content": "  "}, {**_NOTE, "version": 0},
                                     {**_NOTE, "concept_id": "self:lived:lived.alive"}])
def test_unusable_payload_renders_nothing(payload) -> None:
    ctx = _ctx()
    ctx[VOICE_NOTE_CTX_KEY] = payload
    assert core_pages_for_ctx(ctx, enabled=False, voice_note_enabled=True) == []


def test_lived_answer_lines_drops_voice_at_its_own_level() -> None:
    lines = _lived_answer_lines([dict(r) for r in _LIVED])
    assert not any("/ voice" in line for line in lines)
    assert sum(1 for line in lines if line.startswith(LIVED_MARKER_PREFIX)) == 2


def test_hydrate_core_pages_asks_for_the_voice_lane_only_when_enabled(monkeypatch) -> None:
    """Covers hydrate_core_pages only. The stance step, metacog, and Hub association hydrate every
    lane whatever the flag says; the flag-off provenance test covers what the prompt then claims."""
    import app.substrate_felt_state_reader as reader

    asked = []
    monkeypatch.setattr(reader, "hydrate_felt_state_ctx", lambda ctx, lanes=None: asked.append(tuple(lanes)))
    hydrate_core_pages({}, pages=False, voice_note=True)
    hydrate_core_pages({}, pages=True, voice_note=False)
    assert asked[0] == (VOICE_NOTE_CTX_KEY,)
    assert VOICE_NOTE_CTX_KEY not in asked[1] and "orion_core_page_origin" in asked[1]


def test_voice_lane_is_bounded_to_30_days_and_to_self_inquiry_rows() -> None:
    from orion.schemas.context_provenance import CONTEXT_PROVENANCE_REGISTRY
    from orion.substrate.felt_state_reader import _LANES

    lane = next(l for l in _LANES if l.ctx_key == VOICE_NOTE_CTX_KEY)
    assert lane.max_age_sec == 30 * 86400
    assert lane.where_sql == "concept_id = 'self:lived:lived.voice' AND produced_by = 'curiosity_self_inquiry'"
    assert VOICE_NOTE_CTX_KEY in CONTEXT_PROVENANCE_REGISTRY


def test_settings_default_on() -> None:
    from app.settings import Settings

    assert Settings.model_fields["voice_note_render_enabled"].default is True


@pytest.mark.parametrize("case", ["no_row", "stale_31_days"])
def test_missing_or_stale_note_renders_no_header_and_says_why(case) -> None:
    """Orion's review of #4315, Q3 (spec rev 5): no header prints without a note behind it."""
    ctx = _ctx()
    ctx.pop(VOICE_NOTE_CTX_KEY)
    if case == "stale_31_days":
        ctx["orion_voice_note_stale"] = {"age_days": 31.0}
    capsule = build_grounding_capsule(ctx, pcr_ran=False, core_pages_enabled=True, voice_note_enabled=True)
    block = "\n".join(_format_grounding_self_block(capsule))
    assert "How I choose to sound" not in block and not VOICE_HEADER_RE.search(block)
    assert "How I came to be" in block  # the rest of WHO YOU ARE is untouched
    assert capsule.provenance["voice_note"] == ("absent" if case == "no_row" else "stale:31.0d")


def test_rendered_note_status_names_the_version() -> None:
    capsule = build_grounding_capsule(_ctx(), pcr_ran=False, voice_note_enabled=True)
    assert capsule.provenance["voice_note"] == "v11"
    off = build_grounding_capsule(_ctx(), pcr_ran=False, voice_note_enabled=False)
    assert off.provenance["voice_note"] == "off"


def test_model_replay_stance_prompt_matches_chat_on_the_voice_answer() -> None:
    """Orion's review of #4315, Q2. The voice note reaches the MOTOR prompt only (WHO YOU ARE); the
    stance prompt never carries it, in chat or in model replay. Both build lived lines with the one
    shared renderer, which drops lived.voice, so replay and chat agree: two lived lines, no voice."""
    from orion.evals.model_replay.extract import lived_answer_lines as replay_lines

    chat = _lived_answer_lines([dict(r) for r in _LIVED])
    assert replay_lines([dict(r) for r in _LIVED]) == chat
    assert not any("/ voice" in line for line in chat) and len(chat) == 2
