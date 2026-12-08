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

from typing import Mapping, Optional, Sequence

from orion.memory.episode.name_aliases import (  # noqa: F401 -- re-exported for the fold
    ALIAS_PAIRS_SQL, FORMER_NAME_AS_LIVING, ONE_REFERENT_AS_TWO, NameAlias, alias_note, aliases_from_rows,
    page_referent_errors, referent_retry_note, sentence_referent_errors,
)
from orion.memory.pages.fold import CurrentPage, PageCheck, PageSource, render_text
from orion.memory.pages.guard import drop_sentences


def prompt_current(current: Optional[CurrentPage], aliases: Sequence[NameAlias]) -> tuple[Optional[CurrentPage], int]:
    """The stored page as the fold prompt should see it, and how many sentences were dropped. Strict: the
    stored page's cites are not read, so a rename sentence is dropped too; the fold rewrites it from the
    records."""
    if current is None or not aliases:
        return current, 0
    content, dropped = drop_sentences(
        current.content, lambda piece: bool(sentence_referent_errors(render_text(piece), aliases)))
    if not dropped:
        return current, 0
    if not content.strip():
        return None, dropped
    return CurrentPage(version=current.version, content=content, created_at=current.created_at), dropped


def apply_referent_check(check: PageCheck, aliases: Sequence[NameAlias],
                         handles: Mapping[str, PageSource]) -> PageCheck:
    """Adds the referent errors to ``check`` (in place) and fails it when there are any. Returns it.
    ``handles``: the fold's numbered sources, so a sentence's cited record texts can be read."""
    text_by_ref = {src.ref: src.text for src in handles.values()}
    errors = page_referent_errors(
        [(sentence, [text_by_ref[r] for r in refs if r in text_by_ref]) for sentence, refs in check.cited], aliases)
    if errors:
        check.errors.extend(errors)
        check.ok = False
    return check
