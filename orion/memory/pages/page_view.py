"""Core-page view (issue #3588): every version of a page, with sentence diffs, cites and guard flags.

Pure. The Hub's page view (``services/orion-hub/scripts/memory_page_routes.py``) reads the rows and
calls ``page_view``; ``static/js/memory-pages.js`` draws the result. Read-only: nothing here changes a
page. The one write the view makes is the review marker (``memory_page_review``), which becomes the
flattening guard's fixed anchor (``guard.py``, issue #3553).

Diffs are by sentence, matched on their words (cites ignored), so a re-cite shows as the same
sentence with its old and new cites, not as a removal plus an addition.
"""
from __future__ import annotations

import difflib
import json
from datetime import datetime
from typing import Any, Iterable, Mapping, Sequence

from orion.memory.pages.fold import _norm, render_text
from orion.memory.pages.guard import PageSentence, page_refs, page_sentences, pinned_quotes

PAGE_SLUGS: dict[str, str] = {
    "juniper": "page:juniper", "origin": "page:origin", "lately": "page:lately", "anchor": "page:anchor",
}
# Pages the nightly fold writes: the only ones a review marker means something for.
REVIEWABLE = ("juniper", "origin", "lately")
MAX_VERSIONS = 60

OP_SAME = "same"
OP_RECITED = "recited"    # same words, different cites
OP_ADDED = "added"
OP_REMOVED = "removed"


def _sentence(s: PageSentence, index: int | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"text": s.text, "refs": list(dict.fromkeys(s.refs))}
    if index is not None:
        out["index"] = index
    return out


def sentence_diff(before: str | None, after: str) -> list[dict[str, Any]]:
    """``after`` against ``before``, sentence by sentence, in reading order. Removed sentences appear
    where they used to be. ``index`` is the sentence's position in ``after`` (absent on removed ones)."""
    old = page_sentences(before or "")
    new = page_sentences(after)
    matcher = difflib.SequenceMatcher(None, [_norm(s.text) for s in old], [_norm(s.text) for s in new], autojunk=False)
    ops: list[dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for a, b in zip(range(i1, i2), range(j1, j2)):
                same = set(old[a].refs) == set(new[b].refs)
                row = {"op": OP_SAME if same else OP_RECITED, **_sentence(new[b], b)}
                if not same:
                    row["refs_before"] = list(dict.fromkeys(old[a].refs))
                ops.append(row)
            continue
        for a in range(i1, i2):
            ops.append({"op": OP_REMOVED, **_sentence(old[a])})
        for b in range(j1, j2):
            ops.append({"op": OP_ADDED, **_sentence(new[b], b)})
    return ops


def diff_counts(ops: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    out = {OP_SAME: 0, OP_RECITED: 0, OP_ADDED: 0, OP_REMOVED: 0}
    for op in ops:
        out[op["op"]] = out.get(op["op"], 0) + 1
    return out


def _iso(value: Any) -> str | None:
    return value.isoformat() if isinstance(value, datetime) else (str(value) if value else None)


def _detail(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def guard_summary(row: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """A memory_page_fold_guard row -> what the view shows next to the diff (counts, not refs)."""
    if not row:
        return None
    d = _detail(row.get("detail"))

    def _c(key: str) -> dict[str, Any] | None:
        c = d.get(key)
        if not isinstance(c, dict):
            return None
        return {"version": c.get("version"), "change_pct": c.get("change_pct"), "similarity": c.get("similarity"),
                "cites_lost": len(c.get("cites_dropped_uncorrected") or []),
                "cites_recited": len(c.get("cites_recited") or []),
                "claims_missing": len(c.get("claims_missing") or []),
                "claims_explained": len(c.get("claims_explained") or [])}
    return {"flags": list(row.get("flags") or []), "fixed_anchor_version": row.get("fixed_anchor_version"),
            "fixed_anchor_kind": row.get("fixed_anchor_kind"), "shrink_run": d.get("shrink_run"),
            "shrink_reasons": d.get("shrink_reasons") or [], "previous": _c("previous"),
            "fixed_anchor": _c("fixed_anchor"), "rolling_anchor": _c("rolling_anchor"),
            "missing_claim_refs": [m.get("refs") for m in ((d.get("fixed_anchor") or {}).get("claims_missing") or [])]}


def fixed_anchor_version(versions: Sequence[int], reviewed: Iterable[int]) -> tuple[int | None, str | None]:
    """Same rule as the guard: the newest reviewed version that still exists, else the first."""
    have = set(versions)
    for v in reviewed:
        if v in have:
            return v, "reviewed"
    return (min(have), "first_version") if have else (None, None)


def page_view(slug: str, rows: Iterable[Mapping[str, Any]], *, guard_rows: Iterable[Mapping[str, Any]] = (),
              reviews: Iterable[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Every version of one page, oldest first. ``rows``: self_concept_history (version, content,
    created_at, produced_by). ``reviews``: memory_page_review rows, newest first."""
    concept_id = PAGE_SLUGS[slug]
    versions = sorted((dict(r) for r in rows if str(r.get("content") or "").strip()), key=lambda r: int(r["version"]))
    guards = {int(g["version"]): g for g in guard_rows}
    review_list = [dict(r) for r in reviews]
    reviewed_versions = [int(r["version"]) for r in review_list]
    anchor_v, anchor_kind = fixed_anchor_version([int(r["version"]) for r in versions], reviewed_versions)
    by_version = {int(r["version"]): r for r in versions}
    anchor_content = by_version[anchor_v]["content"] if anchor_v in by_version else None
    out_versions = []
    prev_content: str | None = None
    for r in versions:
        v = int(r["version"])
        content = str(r["content"])
        diff_prev = sentence_diff(prev_content, content) if prev_content is not None else None
        diff_anchor = sentence_diff(anchor_content, content) if anchor_content is not None and v != anchor_v else None
        out_versions.append({
            "version": v, "created_at": _iso(r.get("created_at")), "produced_by": r.get("produced_by"),
            "chars": len(render_text(content)), "cites": len(page_refs(content)),
            "sentences": [_sentence(s, i) for i, s in enumerate(page_sentences(content))],
            "quotes": pinned_quotes(content),
            "guard": guard_summary(guards.get(v)),
            "reviewed": v in reviewed_versions,
            "diff_prev": diff_prev, "diff_prev_counts": diff_counts(diff_prev) if diff_prev is not None else None,
            "diff_anchor": diff_anchor,
            "diff_anchor_counts": diff_counts(diff_anchor) if diff_anchor is not None else None,
        })
        prev_content = content
    return {
        "slug": slug, "concept_id": concept_id, "reviewable": slug in REVIEWABLE,
        "fixed_anchor_version": anchor_v, "fixed_anchor_kind": anchor_kind,
        "last_reviewed_at": _iso(review_list[0].get("reviewed_at")) if review_list else None,
        "versions": out_versions,
    }
