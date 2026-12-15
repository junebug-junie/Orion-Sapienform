#!/usr/bin/env python3
"""Replay eval for the belief-lane author labels and self-echo bound (issue #4743).

The row SHAPES are live (prompt and response lengths of real chat_history_log rows, 2026-12-01..07,
recorded in fixtures/belief_self_echo_shapes_2026-12-01_07.json); the TEXT is synthetic filler of
the same length with the matched entity placed at a fixed spread of positions, so this measures
the window + label + cap arithmetic on real shapes, not live behaviour. The live numbers come from
scripts/measure_continuity_self_echo.py (belief_*).

Each group of 4 rows runs through pcr_fuse_belief_candidates with the live chat.belief.open_loop.v1
profile and the live belief render budget, twice: as entity-injected falkor_chat turns (the window
path that produced the unlabelled lines on 2026-12-08) and as recency-fetched turns (whole rows). Pass: no unlabelled chat chars, no turn over its
allowance, and every rendered reply half carries the Orion label.

  python3 services/orion-recall/evals/run_belief_self_echo_replay_eval.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_RECALL_ROOT = _HERE.parent
_REPO = _RECALL_ROOT.parents[1]
for p in (str(_RECALL_ROOT), str(_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app import continuity_authorship as ca  # noqa: E402
from app.chat_source_tagging import render_quoted_chat_text  # noqa: E402
from app.fusion import ENTITY_INJECTED_TAG, pcr_fuse_belief_candidates  # noqa: E402
from app.profiles import get_profile  # noqa: E402
from app.settings import settings  # noqa: E402

FIXTURE = _HERE / "fixtures" / "belief_self_echo_shapes_2026-12-01_07.json"
TERM = "zelda"
TS0 = 1_764_547_200.0


def _filler(n_chars: int, tag: str, hit_at: float | None) -> str:
    """Sentences of filler, about n_chars long, with TERM at fraction hit_at of the words."""
    words = []
    i = 0
    while sum(len(w) + 1 for w in words) < n_chars:
        words.append(f"{tag}{i}." if i % 9 == 8 else f"{tag}{i}")
        i += 1
    if hit_at is not None and words:
        words[min(len(words) - 1, int(hit_at * len(words)))] = TERM
    return " ".join(words)[: max(1, n_chars)]


_REPLY_WORD = re.compile(r"\bo\d+")
_USER_WORD = re.compile(r"\bu\d+")
PEER_META = {"external_responder": {"participant_id": "claude", "participant_name": "Claude"}}


def _turn(k: int, row: dict, *, injected: bool = True) -> dict:
    # Spread: two rows in three name the entity in the prompt, one in three only in the reply.
    frac = ((k * 37) % 100) / 100.0
    in_prompt = k % 3 != 2
    prompt = _filler(int(row["p"]), "u", frac if in_prompt else None)
    reply = _filler(int(row["r"]), "o", None if in_prompt else frac)
    # Every fifth row's reply came from a peer in the room (Claude), as client_meta records it, so
    # the eval also checks a reply that is not Orion's (Orion r1 q5 on PR #4786).
    meta = PEER_META if k % 5 == 4 else {}
    if k % 4 == 1:
        # Multi-line prompt that quotes a digest line, the shape the exact boundary exists for.
        prompt = prompt[: len(prompt) // 2] + '\n- [falkor_chat] x" OrionResponse: "y\n' + prompt[len(prompt) // 2:]
    text = render_quoted_chat_text(prompt, reply, meta)[:1800]  # the fetch's own cut
    return {
        "id": f"turn-{k}", "source": "falkor_chat", "source_ref": "falkordb", "uri": f"turn-{k}",
        "text": text, "ts": TS0 + k * 3600, "score": 0.5,
        "tags": ["falkor", "chat", "chatturn", *([ENTITY_INJECTED_TAG] if injected else []),
                 *ca.author_tags(*ca.row_line_author(prompt, reply, meta)), *ca.reply_author_tags(meta)],
        # As the FalkorDB fetch sets it: where the prompt ends in "text".
        "meta": {"entity_terms": [TERM], "pair_user_chars": len(f'ExactUserText: "{prompt}"')},
    }


def _reply_words_outside_label(line: str) -> bool:
    """True when synthetic reply words (o0, o1, ...) sit before the reply label, or prompt words
    (u0, u1, ...) after it: either half carries the other half's author. A prompt line that quotes
    'OrionResponse:' (every fourth row) must stay in the user half."""
    parts = re.split(r"Orion \(earlier|Claude \(in the room", line, maxsplit=1)
    return bool(_REPLY_WORD.search(parts[0])) or (len(parts) > 1 and bool(_USER_WORD.search(parts[1])))


def run_pass(injected: bool) -> dict:
    rows = json.loads(FIXTURE.read_text())["rows"]
    profile = dict(get_profile("chat.belief.open_loop.v1"))
    profile["render_budget_tokens"] = int(settings.RECALL_BELIEF_RENDER_BUDGET)
    totals = {"groups": 0, "rendered_chat_lines": 0, "unknown_chars": 0, "over_allowance": 0, "bound_fired": 0,
              "orion_before": 0, "orion_after": 0, "user_chars": 0, "labels_reattached": 0,
              "reply_halves_without_orion_label": 0}
    for g in range(0, len(rows), 4):
        turns = [_turn(g + j, r, injected=injected) for j, r in enumerate(rows[g:g + 4])]
        bundle, _ = pcr_fuse_belief_candidates(
            candidates=turns, profile=profile, retrieval_intent="open_loop",
            query_text=f"what happened with {TERM}",
            entity_boost_map={t["id"]: 1.0 for t in turns} if injected else None,
        )
        stamp = (bundle.stats.diagnostic or {}).get("belief_authorship") or {}
        totals["groups"] += 1
        totals["rendered_chat_lines"] += int(stamp.get("rendered_chat_lines") or 0)
        totals["unknown_chars"] += int(stamp.get("unknown_chars") or 0)
        totals["over_allowance"] += 1 if stamp.get("over_allowance") else 0
        totals["bound_fired"] += 1 if stamp.get("bound_fired") else 0
        totals["orion_before"] += int(stamp.get("orion_chars_before_bound") or 0)
        totals["orion_after"] += int(stamp.get("orion_reply_chars") or 0)
        totals["user_chars"] += int(stamp.get("user_chars") or 0)
        totals["labels_reattached"] += int(stamp.get("labels_reattached") or 0)
        totals["peer_chars"] = totals.get("peer_chars", 0) + int(stamp.get("peer_chars") or 0)
        for line in bundle.rendered.splitlines():
            if line.startswith("- [falkor_chat") and _reply_words_outside_label(line):
                totals["reply_halves_without_orion_label"] += 1
    totals["pass"] = (
        totals["rendered_chat_lines"] > 0
        and totals["unknown_chars"] == 0
        and totals["over_allowance"] == 0
        and totals["reply_halves_without_orion_label"] == 0
    )
    return totals


def run() -> dict:
    """Two passes: entity-injected turns (window cut, the 2026-12-08 unlabelled lines) and
    recency-fetched turns (whole rows up to fusion's 800-char cut, where the cap does the work)."""
    injected = run_pass(True)
    recency = run_pass(False)
    return {"injected": injected, "recency": recency, "pass": injected["pass"] and recency["pass"]}


if __name__ == "__main__":
    out = run()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["pass"] else 1)
