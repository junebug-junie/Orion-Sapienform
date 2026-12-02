"""A pasted Inner Sky "> sky:" block (several lines, inner quotes) keeps its ref when fusion rebuilds the
transcript pair. fusion flattens whitespace before the ExactUserText regex, so line breaks do not stop the match."""
from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
_RECALL_ROOT = _REPO / "services" / "orion-recall"
if str(_RECALL_ROOT) not in sys.path:
    sys.path.insert(0, str(_RECALL_ROOT))
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from app.fusion import _extract_transcript_parts  # noqa: E402

REF = "experience:body_binding:lane:chat:2026-12-01T14:43:58.010307+00:00:keepalive:2026-12-01T17:00:58.007274+00:00"
BLOCK = (f"> sky: {REF} · 10:00 AM · normal (no verdict on this row) · read 2026-12-01\n"
         '> A background reading run waited 11 min 10 s, then got it. "Granted" means it worked; nothing failed.\n'
         "> Trail: part of arc x\n"
         f"> Open further: dig sky {REF}")


def test_a_multiline_sky_block_keeps_its_ref_and_the_reply():
    user, reply = _extract_transcript_parts(f'ExactUserText: "what is this?\n{BLOCK}"\nOrionResponse: "A binding."')
    assert f"> sky: {REF} · 10:00 AM" in user
    assert user.endswith(f"dig sky {REF}")
    assert reply == "A binding."
