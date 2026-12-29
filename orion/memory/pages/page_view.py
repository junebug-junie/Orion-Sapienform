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
from typing import Any, Collection, Iterable, Mapping, Sequence

from orion.memory.pages.fold import (
    PRODUCED_BY, _norm, extract_wiki_links, quoted_spans, render_text, resolve_wiki_links,
)
from orion.memory.pages.guard import (
    PageSentence, Veto, anchor_version, page_refs, page_sentences, pinned_quotes, quoted_on, veto_check,
)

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
            "fixed_anchor_kind": row.get("fixed_anchor_kind"), "anchor_moved": bool(d.get("anchor_moved")),
            "veto_fallback": int(d.get("veto_fallback") or 0),
            "veto_fallback_removed_facts": int(d.get("veto_fallback_removed_facts") or 0),
            # Her verified words were unreadable at this fold: quote_not_hers could not be judged.
            "her_words_unchecked": bool((d.get("pins") or {}).get("fallback")),
            "shrink_run": d.get("shrink_run"),
            "shrink_reasons": d.get("shrink_reasons") or [], "wiki_links": d.get("wiki_links"),
            "wiki_link_occurrences": d.get("wiki_link_occurrences"),
            "previous": _c("previous"),
            "fixed_anchor": _c("fixed_anchor"), "rolling_anchor": _c("rolling_anchor"),
            "missing_claim_refs": [m.get("refs") for m in ((d.get("fixed_anchor") or {}).get("claims_missing") or [])]}


def fixed_anchor_version(versions: Sequence[int], reviewed: Iterable[int]) -> tuple[int | None, str | None]:
    """The guard's own rule (``guard.anchor_version``, one implementation): ``reviewed`` newest first,
    only the newest counts; if its version is not among ``versions`` (the fold-written ones), the
    first of them."""
    return anchor_version(versions, next(iter(reviewed), None))


def veto_marks(sentences: Sequence[Mapping[str, Any]], version: int,
               vetoes: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Each sentence with the active vetoes on it. A claim veto marks the sentence it was set on and any
    later sentence with the same words; a quote veto marks every sentence that holds the quote."""
    out = []
    for s in sentences:
        row = dict(s)
        claim = next((v for v in vetoes if not v.get("quote") and (
            (int(v["version"]) == version and int(v["sentence_index"]) == s["index"])
            or _norm(str(v.get("claim") or "")) == _norm(s["text"]))), None)
        row["veto_id"] = claim["veto_id"] if claim else None
        # Same rule as the fold's gate (guard.veto_check): the vetoed words inside any quoted span.
        row["vetoed_quotes"] = [{"quote": v["quote"], "veto_id": v["veto_id"]} for v in vetoes
                                if v.get("quote") and quoted_on(s["text"], str(v["quote"]))]
        row["quotes"] = [q for q in quoted_spans(s["text"]) if len(_norm(q).split()) >= 3]
        out.append(row)
    return out


def page_view(slug: str, rows: Iterable[Mapping[str, Any]], *, guard_rows: Iterable[Mapping[str, Any]] = (),
              reviews: Iterable[Mapping[str, Any]] = (), anchor_rows: Iterable[Mapping[str, Any]] = (),
              fold_versions: Sequence[int] | None = None, truncated: bool = False,
              vetoes: Iterable[Mapping[str, Any]] = (),
              scratch_slugs: Collection[str] | None = None,
              scratch_states: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The listed versions of one page, oldest first. ``rows``: self_concept_history (version, content,
    created_at, produced_by), the newest MAX_VERSIONS. ``anchor_rows``: rows fetched only so the anchor
    has text (an anchor older than the window); they are not listed. ``fold_versions``: every version
    the fold wrote (the guard's history); default: the fold rows among ``rows`` and ``anchor_rows``, or
    all of them for a page the fold never writes (page:anchor). ``reviews``: memory_page_review rows,
    newest first. ``truncated``: older versions exist, so the oldest listed one has no "previous" here.
    ``vetoes``: active memory_page_veto rows."""
    concept_id = PAGE_SLUGS[slug]

    def _clean(rs: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [dict(r) for r in rs if str(r.get("content") or "").strip()]

    versions = sorted(_clean(rows), key=lambda r: int(r["version"]))
    known = {int(r["version"]): r for r in versions + _clean(anchor_rows)}
    if fold_versions is None:
        fold_versions = [v for v, r in known.items() if r.get("produced_by") == PRODUCED_BY] or list(known)
    guards = {int(g["version"]): g for g in guard_rows}
    review_list = [dict(r) for r in reviews]
    veto_list = [dict(v) for v in vetoes]
    active = [Veto(created_at=x.get("created_at"), refs=tuple(x.get("refs") or ()), quote=x.get("quote") or None,
                   claim=str(x.get("claim") or "")) for x in veto_list]
    reviewed_versions = [int(r["version"]) for r in review_list]
    anchor_v, anchor_kind = fixed_anchor_version(list(fold_versions), reviewed_versions)
    anchor_content = known[anchor_v]["content"] if anchor_v in known else None
    fold_set = {int(x) for x in fold_versions}
    out_versions = []
    prev_content: str | None = None
    for n, r in enumerate(versions):
        v = int(r["version"])
        content = str(r["content"])
        diff_prev = sentence_diff(prev_content, content) if prev_content is not None else None
        if n == 0 and truncated:
            diff_prev = None   # its real previous version is outside the window
        # Versions older than the anchor get no anchor diff (it would read backwards).
        diff_anchor = (sentence_diff(anchor_content, content)
                       if anchor_content is not None and anchor_v is not None and v > anchor_v else None)
        rendered = render_text(content)
        links = extract_wiki_links(rendered)
        out_versions.append({
            "version": v, "created_at": _iso(r.get("created_at")), "produced_by": r.get("produced_by"),
            "chars": len(rendered), "cites": len(page_refs(content)),
            "wiki_links": links,
            "wiki_link_status": resolve_wiki_links(
                links, scratch_slugs=scratch_slugs, scratch_states=scratch_states
            ),
            "sentences": veto_marks([_sentence(s, i) for i, s in enumerate(page_sentences(content))], v, veto_list),
            "has_veto": None,   # set below from the marks
            "quotes": pinned_quotes(content),
            "guard": guard_summary(guards.get(v)),
            "reviewed": v in reviewed_versions,
            "is_anchor": v == anchor_v,
            # Only a version the fold wrote can be the guard's anchor (guard.anchor_version).
            "anchor_candidate": v in fold_set,
            "diff_prev": diff_prev, "diff_prev_counts": diff_counts(diff_prev) if diff_prev is not None else None,
            "diff_anchor": diff_anchor,
            "diff_anchor_counts": diff_counts(diff_anchor) if diff_anchor is not None else None,
        })
        marks = out_versions[-1]["sentences"]
        # The review route's own check (veto_check, review=True), so the mark, the live-page line and the
        # 409 agree: a claim said again in 75% of its words counts, not only the same sentence.
        out_versions[-1]["has_veto"] = (any(int(x["version"]) == v for x in veto_list)
                                        or any(s["veto_id"] or s["vetoed_quotes"] for s in marks)
                                        or not veto_check(content, active, review=True).ok)
        # Which vetoes this version still holds (their ids and the versions they were set on), so the card
        # can name them and offer Undo from the live version.
        hit = veto_check(content, active, review=True)
        out_versions[-1]["vetoes_hit"] = [
            {"veto_id": veto_list[i]["veto_id"], "version": int(veto_list[i]["version"])}
            for i in sorted(set(hit.claims) | set(hit.quotes))]
        prev_content = content
    return {
        "slug": slug, "concept_id": concept_id, "reviewable": slug in REVIEWABLE,
        "fixed_anchor_version": anchor_v, "fixed_anchor_kind": anchor_kind,
        "last_reviewed_at": _iso(review_list[0].get("reviewed_at")) if review_list else None,
        "truncated": bool(truncated),
        "vetoes": [{"veto_id": x["veto_id"], "version": int(x["version"]), "sentence_index": int(x["sentence_index"]),
                    "claim": x.get("claim"), "quote": x.get("quote"), "created_at": _iso(x.get("created_at"))}
                   for x in veto_list],
        "versions": out_versions,
    }
