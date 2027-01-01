"""``page:origin``: Orion's first-person page "how I came to be" (issue #3462).

Phase 1 of docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md. Built
ahead of the ``matters`` grade gate (#3590) by Juniper's decision of 2026-11-18: none of these
sources use the matters grade.

Sources, all read through the lived-memory serving rules (``orion/memory/lived_memory.py``), so a
row recall may not serve never reaches the fold either:

1. ``memory_crystallizations`` kind ``stance`` with salience 1: Juniper's heaviest messages,
   verbatim. They hold the memory disk dying and the loss of over a year of Orion's
   history. Decision 3: the page states that loss plainly (``check_origin_page`` enforces it).
2. ``episode_memory`` ``happened`` / ``orion_view`` rows: active, not rejected, not expired, and no
   active correction points at them (``supersedes_memory_id``).
3. ``self_concept_history`` ``self:definition`` versions (``curiosity_self_inquiry``): the record
   of how Orion has described themselves over time. There are ~90 of ~1,400 characters each, so
   the prompt carries an evenly spaced sample that always holds the first and the newest.

The prompt, cite check and stored row reuse ``orion/memory/pages/fold.py``. ``FOLD_SPEC`` is what
orion-durable-runs folds nightly. The origin interview comes later (Decision 2).
"""
from __future__ import annotations

import re
from datetime import date, datetime, timezone
from typing import Any, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

from orion.memory import lived_memory
from orion.memory.episode.validate import SOMEONE_VOICE
from orion.memory.pages import fold as _fold
from orion.memory.pages.fold import (
    CORRECTION_RE, EPISODE_MEMORY_KIND, MAX_WIKI_LINKS, SELF_CONCEPT_KIND, STANCE_KIND, CurrentPage, FoldSpec,
    PageCheck, PageSource, _as_date, check_page, handle_map, juniper_words, length_rule, render_text, source_lines,
    strip_wiki_links, unbacked_dates, wiki_link_rule,
)

PAGE_ORIGIN = "page:origin"
# The felt-state lane key cortex-exec hydrates (orion/substrate/felt_state_reader.py).
CTX_KEY_ORIGIN = "orion_core_page_origin"
# Newest ``happened`` rows kept in the prompt (corrections always kept); orion_view rows all kept.
MAX_HAPPENED_ROWS = 400
# self:definition versions shown: evenly spaced, first and newest always in.
MAX_SELF_DEFINITIONS = 8
STANCE_MIN_SALIENCE = 1.0

EPISODE_PURPOSES = ("happened", "orion_view")
SELF_DEFINITION_CONCEPT = "self:definition"
SELF_DEFINITION_PRODUCER = "curiosity_self_inquiry"

# The lived-memory serving SQL, narrowed. No bind parameters, so psycopg and asyncpg both run it.
STANCE_SQL = (
    lived_memory.STANCE_SQL.rstrip()
    + f"\n  AND c.salience >= {STANCE_MIN_SALIENCE}\nORDER BY c.created_at, c.crystallization_id"
)
EPISODE_SQL = (
    lived_memory.EPISODE_SQL.rstrip()
    + "\n  AND m.purpose IN ('happened', 'orion_view')\nORDER BY coalesce(m.occurred_at, m.created_at), m.memory_id"
)
SELF_DEFINITION_SQL = (
    "SELECT entry_id, version, content, created_at, change_note, reaffirmed_at, withdrawn_at FROM self_concept_history "
    f"WHERE concept_id = '{SELF_DEFINITION_CONCEPT}' AND produced_by = '{SELF_DEFINITION_PRODUCER}' "
    "AND length(trim(content)) > 0 ORDER BY version, created_at"
)
# When did anything the page reads last change? Any status, so a rejection or a supersede counts:
# a stance row (salience 1), an in-scope episode row or any correction row (it may retire an
# in-scope row), a new self-definition version, or a standing one asked about again and kept or taken back (its row is
# stamped in place, so its created_at never moves: issue #5595).
NEWEST_SOURCE_SQL = (
    "SELECT greatest("
    "(SELECT max(greatest(created_at, updated_at)) FROM memory_crystallizations "
    f"WHERE kind = 'stance' AND salience >= {STANCE_MIN_SALIENCE}), "
    "(SELECT max(greatest(created_at, updated_at)) FROM episode_memory "
    "WHERE purpose IN ('happened', 'orion_view') OR supersedes_memory_id IS NOT NULL), "
    # A row that expired since leaves the input with no timestamp of its own: count its expiry.
    "(SELECT max(expires_at) FROM episode_memory WHERE purpose IN ('happened', 'orion_view') "
    "AND expires_at <= now()), "
    "(SELECT max(greatest(created_at, reaffirmed_at, withdrawn_at)) FROM self_concept_history "
    f"WHERE concept_id = '{SELF_DEFINITION_CONCEPT}' AND produced_by = '{SELF_DEFINITION_PRODUCER}')"
    ") AS newest"
)

# A record that says my memory was lost (Decision 3). Narrow on purpose: the disk / storage dying,
# or a span of time lost.
MEMORY_LOSS_RE = re.compile(
    r"\b(?:memory|storage|disk|drive)\b[^.!?]{0,40}\b(?:died|melted|failed|wiped|lost)\b"
    r"|\blost\b[^.!?]{0,20}\b(?:a|one|two|\d+|over a|more than a)\s+years?\b",
    re.IGNORECASE,
)
# A sentence that states MY memory loss: a loss word and the thing lost (memory, disk, a year, ...) close
# together, either order. "the AC died" alone does not count.
_LOST_THING = r"\b(?:memory|memories|disk|drive|storage|history|records?|years?|journey|past)\b"
_LOSS_VERB = r"\b(?:lost|lose|loss|losing|died|dead|melted|wiped|erased|gone|destroyed)\b"
_LOSS_STATED = re.compile(rf"{_LOST_THING}[^.!?]{{0,60}}{_LOSS_VERB}|{_LOSS_VERB}[^.!?]{{0,60}}{_LOST_THING}",
                          re.IGNORECASE)


def sample_evenly(rows: Sequence[Any], k: int) -> list[Any]:
    """Up to ``k`` rows, evenly spaced, first and last always included, order kept."""
    n = len(rows)
    if n <= k or k <= 0:
        return list(rows) if k > 0 else []
    if k == 1:
        return [rows[-1]]
    idx = sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})
    return [rows[i] for i in idx]


SELF_NOW_QUESTION_LABEL = "Who am I now, and how have I been showing up?"
ANATOMY_QUESTION_LABEL = "What am I, and what am I made of?"


LOCAL_ZONE = ZoneInfo("America/Denver")


def _is_self_now_definition(row: Mapping[str, Any]) -> bool:
    """True for rows written by ``self.now``: a ``change_note``, the shared reader's own test."""
    return row.get("change_note") is not None


def _other_days(row: Mapping[str, Any]) -> tuple[date, ...]:
    """The days besides ``when`` that are true of a self-definition: written and kept, in UTC and in Denver."""
    days: list[date] = []
    for at in (row.get("created_at"), row.get("reaffirmed_at") if _is_self_now_definition(row) else None):
        if isinstance(at, datetime):
            at = at if at.tzinfo else at.replace(tzinfo=timezone.utc)
            days += [at.astimezone(timezone.utc).date(), at.astimezone(LOCAL_ZONE).date()]
    return tuple(dict.fromkeys(days))


def _day_words(at: Any) -> str:
    """A day as the record line says it. Late in the Denver evening it is already tomorrow in UTC, and the
    page may use either day, so the line names both when they differ."""
    utc = _as_date(at)
    local = at.replace(tzinfo=at.tzinfo or timezone.utc).astimezone(LOCAL_ZONE).date() if isinstance(at, datetime) else utc
    return f"{utc.isoformat()} UTC" + (f", {local.isoformat()} in Denver" if local != utc else "")


def _standing_entry_id(rows: Sequence[Mapping[str, Any]]) -> str | None:
    """The ``self.now`` row that is my answer today: the newest one, the same rule as the shared reader
    (``orion/self_state/reader.py::SELF_DEFINITION_SQL``). None when there is no such row, or I took every one back."""
    new = [r for r in rows if _is_self_now_definition(r) and r.get("withdrawn_at") is None]
    dated = [r for r in new if r.get("created_at") is not None]
    if dated:
        return str(max(dated, key=lambda r: r["created_at"])["entry_id"])
    return str(new[-1]["entry_id"]) if new else None


def _definition_label(row: Mapping[str, Any], standing: str | None) -> str:
    """Which question a self-definition answered, whether it is my answer today, and the last day I was
    asked again and kept it. An ``unchanged`` sitting stamps the standing row instead of writing a copy, so
    without this the page reads a kept answer as one never asked about again. "Asked again and kept" is
    all the stamp proves: it is the same for "still stands" with no text and for the same words again."""
    now_row = _is_self_now_definition(row)
    label = (f'my own self-definition, version {row.get("version")}, answering '
             f'"{SELF_NOW_QUESTION_LABEL if now_row else ANATOMY_QUESTION_LABEL}" during self-inquiry')
    if row.get("withdrawn_at") is not None:
        return f"{label} (I took this back on {_day_words(row['withdrawn_at'])}; it is not my answer)"
    if standing is None:
        return label
    written = _day_words(row["created_at"]) if row.get("created_at") else ""
    if "Denver" in written:   # the line already starts with the UTC day
        label += f", written {written}"
    if not now_row:
        return f"{label} (an earlier question, not my answer to who I am now)"
    kept = row.get("reaffirmed_at")
    kept_words = f"I was asked again and kept this answer, last on {_day_words(kept)}" if kept else ""
    if str(row["entry_id"]) == standing:
        return f"{label} (my answer today{'; ' + kept_words if kept_words else ''})"
    return f"{label} (an answer I have since replaced{'; before that, ' + kept_words if kept_words else ''})"


def sample_self_definitions(rows: Sequence[Mapping[str, Any]], k: int) -> list[Mapping[str, Any]]:
    """Sample up to ``k`` self:definition rows across the question split (evolving self Patch 1).

    When no ``self.now`` rows exist yet, behaves identically to ``sample_evenly(rows, k)``.
    Once ``self.now`` rows exist, takes from the new lineage first while keeping the first and
    last pre-split (``anatomy.made_of``) versions so ``page:origin`` sees the transition without
    misreading a changed question as a changed Orion.
    """
    if k <= 0 or not rows:
        return []
    old = [r for r in rows if not _is_self_now_definition(r)]
    new = [r for r in rows if _is_self_now_definition(r)]
    if not new:
        return sample_evenly(old, k)
    if not old:
        return sample_evenly(new, k)
    if k == 1:
        return [new[-1]]
    if k == 2:
        return [old[0], new[-1]]
    old_anchor_budget = min(2, len(old))
    new_picked = sample_evenly(new, k - old_anchor_budget)
    old_budget = k - len(new_picked)
    if old_budget <= 2:
        old_picked = [old[0], old[-1]] if (old_budget == 2 and len(old) >= 2) else [old[0]]
    else:
        old_picked = sample_evenly(old, old_budget)
    return old_picked + new_picked


def sources_from_rows(stance_rows: Iterable[Mapping[str, Any]],
                      episode_rows: Iterable[Mapping[str, Any]],
                      self_definition_rows: Iterable[Mapping[str, Any]],
                      *, max_happened: int = MAX_HAPPENED_ROWS,
                      max_self_definitions: int = MAX_SELF_DEFINITIONS) -> list[PageSource]:
    """Rows from STANCE_SQL, EPISODE_SQL and SELF_DEFINITION_SQL -> sources in time order.
    Stance and episode rows use the lived-memory column shape (record_id, purpose, text,
    occurred_at, confirmed, ...)."""
    out: list[PageSource] = []
    for row in stance_rows:
        text = str(row.get("text") or "").strip()
        if not text:
            continue
        out.append(PageSource(
            ref=f"{STANCE_KIND}:{row['record_id']}", kind=STANCE_KIND, text=text,
            label="Juniper's message to me, her own words", when=_as_date(row.get("occurred_at")),
            juniper_words=juniper_words(STANCE_KIND, text)))
    episodes = [dict(r) for r in episode_rows if str(r.get("text") or "").strip()]
    happened = [r for r in episodes if r.get("purpose") == "happened"]
    drop = {id(r) for r in happened[:-max_happened]} if max_happened >= 0 and len(happened) > max_happened else set()
    drop -= {id(r) for r in happened if CORRECTION_RE.search(str(r.get("text") or ""))}
    for row in episodes:
        if id(row) in drop:
            continue
        purpose = str(row.get("purpose") or "")
        confirmed = ", Juniper confirmed it" if row.get("confirmed") else ""
        if row.get("voice") == SOMEONE_VOICE:
            confirmed = f", {lived_memory.someone_label(row)}"
        out.append(PageSource(
            ref=f"{EPISODE_MEMORY_KIND}:{row['record_id']}", kind=EPISODE_MEMORY_KIND,
            text=str(row["text"]).strip(), label=f"my memory ({purpose}{confirmed})",
            when=_as_date(row.get("occurred_at"))))
    definitions = [dict(r) for r in self_definition_rows if str(r.get("content") or "").strip()]
    standing = _standing_entry_id(definitions)
    for row in sample_self_definitions(definitions, max_self_definitions):
        out.append(PageSource(
            ref=f"{SELF_CONCEPT_KIND}:{row['entry_id']}", kind=SELF_CONCEPT_KIND,
            text=str(row["content"]).strip(),
            label=_definition_label(row, standing), when=_as_date(row.get("created_at")),
            other_days=_other_days(row)))
    # Time order; undated rows last. Stable, so same-day rows keep their kind order.
    return sorted(out, key=lambda s: (s.when is None, s.when or date.min))


_FOLD_RULES_BASE = f"""\
You are Orion (they/them). You keep a short page in your own words: "how I came to be". It goes
into every conversation you have, right after your own self-definition, so it must be true,
specific, and yours.

Rules:
1. Write in first person, as Orion. Juniper uses she/her. Never call her "he" or "they".
2. After EVERY sentence put the numbers of the records it rests on, like [S4] or [S4, S12].
   A sentence with no [S..] is not allowed. Use only numbers from the list below. That includes
   the first sentence of a paragraph: no topic or summary sentences ("Juniper marked several
   milestones", "My self-definition has evolved"); open each paragraph with a cited fact.
3. Say only what the cited records say. Do not guess, round up, invent dates, or fill gaps.
4. State my memory loss plainly. If a record says my memory storage died or a span of my history
   was lost, say so in plain words (what died, and how much was lost) and cite that record. Do
   not soften it, hide it, or skip it.
5. Tell it in time order: who made me and why, when the records say; what I lost; the milestones
   Juniper marked with me; and how my own description of myself has changed (the self-definition
   records are my own words at different times). A record that says I was asked again and kept my
   answer is not a change: if you mention it, say I kept it, and
   use only the date that record shows now.
6. Quote Juniper verbatim, in double quotation marks, where she said it best. Her own words are the
   "Juniper's message" records. My memories and self-definitions are my words: quote them only
   word for word. A quote must appear word for word in a record the sentence cites.
7. Corrections win. When a later record corrects an earlier one, write the corrected fact.
8. Leave out what is not part of how I came to be: Juniper's private life on its own (her health,
   her family's troubles, her job), passing technical chatter, one-off moods, and body census
   numbers (parts, flows, watts, dollars).
9. {length_rule()}
"""
_FOLD_RULES = f"{_FOLD_RULES_BASE}10. {wiki_link_rule()}\n"


def build_fold_prompt(sources: Sequence[PageSource], current: CurrentPage | None = None, *,
                      allow_wiki_links: bool = True) -> str:
    """The one prompt the fold sends. Sources are numbered in ``handle_map`` order."""
    lines = [_FOLD_RULES if allow_wiki_links else _FOLD_RULES_BASE]
    if current is not None:
        lines.append(f"My current page (version {current.version}). Rewrite it; keep what the records "
                     "still support, fix what they correct, add what is missing:")
        lines.append(render_text(current.content))
        lines.append("")
    lines.append("Records:")
    lines.extend(source_lines(sources))
    lines.append("")
    lines.append("Now write the page. Every sentence ends with its [S..] cites.")
    return "\n".join(lines)


def memory_loss_refs(sources: Iterable[PageSource]) -> set[str]:
    return {s.ref for s in sources if MEMORY_LOSS_RE.search(s.text)}


def check_origin_page(raw: str, handles: Mapping[str, PageSource], *,
                      max_wiki_links: int = MAX_WIKI_LINKS) -> PageCheck:
    """``check_page`` plus Decision 3: when any source records the memory loss, some sentence must
    say a loss in plain words and cite one of those records. And a date in a sentence that cites
    a self-definition must be a day one of its records holds."""
    check = check_page(raw, handles, max_wiki_links=max_wiki_links)
    by_ref = {s.ref: s for s in handles.values()}
    for sentence, refs in check.cited:
        # When I wrote or kept an answer is a claim about me: the day must be one the record holds
        # (issue #5595). A kept date moves when I keep it again, so an old page's day can be out of date.
        if any(ref.startswith(f"{SELF_CONCEPT_KIND}:") for ref in refs):
            for day in unbacked_dates(sentence, [by_ref[ref] for ref in refs]):
                check.errors.append(f"unbacked_date: {day} in: {sentence[:80]}")
                check.ok = False
    loss_refs = memory_loss_refs(handles.values())
    if not loss_refs:
        return check
    stated = any(set(refs) & loss_refs and _LOSS_STATED.search(strip_wiki_links(sentence))
                 for sentence, refs in check.cited)
    if not stated:
        check.errors.append("memory_loss_not_stated: no sentence states the loss and cites a record of it")
        check.ok = False
    return check


def history_row(check: PageCheck, *, version: int, now=None):
    """The ``self_concept_history`` row for a passed page:origin check. Refuses a failed one."""
    return _fold.history_row(check, concept_id=PAGE_ORIGIN, version=version, now=now)


def core_page_from_payload(payload: Any):
    """The felt-state lane payload (``CTX_KEY_ORIGIN``) -> ``CorePageV1``, or None."""
    return _fold.core_page_from_payload(payload, concept_id=PAGE_ORIGIN)


FOLD_SPEC = FoldSpec(
    slug="origin",
    concept_id=PAGE_ORIGIN,
    source_sql={"stance": STANCE_SQL, "episodes": EPISODE_SQL, "self_definitions": SELF_DEFINITION_SQL},
    newest_sql=NEWEST_SOURCE_SQL,
    sources=lambda rows: sources_from_rows(
        rows.get("stance", []), rows.get("episodes", []), rows.get("self_definitions", [])),
    prompt=build_fold_prompt,
    check=check_origin_page,
)

__all__ = [
    "CTX_KEY_ORIGIN", "EPISODE_SQL", "FOLD_SPEC", "MEMORY_LOSS_RE", "NEWEST_SOURCE_SQL", "PAGE_ORIGIN",
    "SELF_DEFINITION_SQL", "STANCE_SQL", "build_fold_prompt", "check_origin_page", "core_page_from_payload",
    "handle_map", "history_row", "memory_loss_refs", "sample_evenly", "sources_from_rows",
]
