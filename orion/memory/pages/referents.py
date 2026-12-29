"""One referent, one name on a core page (issue #4428, cognition-walls Epic 2 close-out).

The records say which names are one (``orion/memory/episode/name_aliases.py``: a supersede
successor that wrote ``<current> (formerly <former>)``). The fold must not write them as two.
Three pieces, used by the nightly fold (orion-durable-runs ``app/core_page_fold.py``) and
``scripts/core_page_dry_run.py`` the same way:

1. ``prompt_current``: the stored page handed back to the fold ("my current page") loses every
   sentence that names one referent as two, so a stale sentence has no carrier (live page:juniper
   v16 and v17 both copied the two-dog sentence forward).
2. ``alias_note``: one prompt line saying which names the records hold as one.
3. ``apply_referent_check``: the deterministic gate on the fold's output. A sentence that names the
   referent twice, or speaks a former name as living, fails the page; the error kinds
   (``one_referent_as_two``, ``former_name_as_living``) land in memory_page_fold_attempt.

Pure functions.
"""
from __future__ import annotations

from typing import Iterable, Mapping, Optional, Sequence

from orion.memory.episode.name_aliases import (  # noqa: F401 -- re-exported for the fold
    ALIAS_PAIRS_SQL, FORMER_NAME_AS_LIVING, ONE_REFERENT_AS_TWO, NameAlias, alias_note, aliases_from_rows,
    page_referent_errors, referent_retry_note, sentence_referent_errors,
)
import re

from orion.memory.pages.fold import _STORED_CITE, CurrentPage, PageCheck, PageSource, render_text, strip_wiki_links
from orion.memory.pages.guard import drop_sentences


# Fold notes (memory_page_fold_attempt.error_kinds). The count is on the fold result.
ALIAS_SENTENCES_DROPPED = "alias_sentences_dropped"
# Every sentence of the stored page was dropped: the fold starts from the records alone, which is a
# different run from "a few stale sentences left out" (PR #4671, Orion r1 q10).
ALIAS_PAGE_ALL_DROPPED = "alias_page_all_dropped"
_REF = re.compile(r"[A-Za-z_]+:[^\]\s,;]+")


def _stored_refs(piece: str) -> list[str]:
    return [ref for m in _STORED_CITE.finditer(piece) for ref in _REF.findall(m.group(0))]


def prompt_current(current: Optional[CurrentPage], aliases: Sequence[NameAlias],
                   sources: Iterable[PageSource] = ()) -> tuple[Optional[CurrentPage], int]:
    """The stored page as the fold prompt should see it, and how many sentences were dropped.

    A stored sentence is dropped when the output check would refuse it, read the same way: its stored
    cites are looked up among this fold's ``sources``, so a rename sentence that cites the rename
    record ("el Coco, who was named Arturo Sol, ..." citing "Arturo Sol and el Coco are the same dog")
    stays. "el Coco (formerly Arturo Sol)" is one mention and always stays. A cite whose record is not
    in this fold's sources counts as no cite."""
    if current is None or not aliases:
        return current, 0
    text_by_ref = {src.ref: src.text for src in sources}

    def refuse(piece: str) -> bool:
        cited = [text_by_ref[r] for r in _stored_refs(piece) if r in text_by_ref]
        return bool(sentence_referent_errors(strip_wiki_links(render_text(piece)), aliases, cited))

    content, dropped = drop_sentences(current.content, refuse)
    if not dropped:
        return current, 0
    if not content.strip():
        return None, dropped
    return CurrentPage(version=current.version, content=content, created_at=current.created_at), dropped


def drop_notes(current: Optional[CurrentPage], shown: Optional[CurrentPage], dropped: int) -> list[str]:
    """The fold notes for what ``prompt_current`` did."""
    if not dropped:
        return []
    return [ALIAS_SENTENCES_DROPPED] + ([ALIAS_PAGE_ALL_DROPPED] if current is not None and shown is None else [])


def apply_referent_check(check: PageCheck, aliases: Sequence[NameAlias],
                         handles: Mapping[str, PageSource]) -> PageCheck:
    """Adds the referent errors to ``check`` (in place) and fails it when there are any. Returns it.
    ``handles``: the fold's numbered sources, so a sentence's cited record texts can be read."""
    text_by_ref = {src.ref: src.text for src in handles.values()}
    errors = page_referent_errors(
        [(strip_wiki_links(sentence), [text_by_ref[r] for r in refs if r in text_by_ref])
         for sentence, refs in check.cited],
        aliases,
    )
    if errors:
        check.errors.extend(errors)
        check.ok = False
    return check
