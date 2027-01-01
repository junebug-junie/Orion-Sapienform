"""Shared machinery for Orion's core memory pages: numbered sources, the cite check, the stored row.

Spec: docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md (Phase 1).

A page module (``juniper.py``, ``origin.py``, ``lately.py``) owns what is page-specific: which records it reads
(SQL), how rows become ``PageSource``s, and its fold prompt. Everything a page must obey the same
way lives here, once:

- ``handle_map`` numbers sources ``[S1]..[Sn]`` for the prompt;
- ``check_page`` is the deterministic truth check (every sentence cites a real record, quotes are
  word for word in a cited record, every number is in a cited record, no lists or headings, word
  cap, Juniper never he/him);
- ``render_text`` strips stored cites for a prompt; ``history_row`` builds the
  ``self_concept_history`` row; ``core_page_from_payload`` turns the felt-state lane payload into a
  ``CorePageV1``;
- ``FoldSpec`` is what orion-durable-runs' fold tick (``app/core_page_fold.py``) needs to fold one
  page: its SQL, its row->source mapping, its prompt and its check.

Pure functions only.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping, Sequence

from orion.dig.wiki import (
    CORE_PAGE_SLUGS as WIKI_CORE_PAGE_SLUGS,
    MAX_SLUG_LEN as WIKI_MAX_SLUG_LEN,
    RESERVED_SEGMENTS as WIKI_RESERVED_SEGMENTS,
    RESERVED_SLUGS as WIKI_RESERVED_SLUGS,
    RESERVED_TOP_NAMES as WIKI_RESERVED_TOP_NAMES,
    SLUG_PATTERN as WIKI_SLUG_PATTERN,
    SLUG_RE as WIKI_SLUG_RE,
)

PRODUCED_BY = "core_page_fold"
WORD_CAP = 350
# What every page's prompt aims at. Well under WORD_CAP: the model runs long (page:lately's first two
# live folds were 353 and 354 words against a prompt that asked for ~220).
TARGET_WORDS = 280
# The model does not count words, but it keeps a sentence budget better. Live page:lately sentences ran
# 21-27 words, so ~12 sentences lands near TARGET_WORDS.
TARGET_SENTENCES = 12
MIN_SENTENCES = 3
# Per-page cap on total [[slug]] wiki-link occurrences so optional links never eat the word budget.
MAX_WIKI_LINKS = 5

PERSON_FACT_KIND = "person_fact"
EPISODE_MEMORY_KIND = "episode_memory"
# A Juniper message kept verbatim (memory_crystallizations kind 'stance'); same prefix recall logs.
STANCE_KIND = "stance"
# A row of self_concept_history (e.g. one version of Orion's self:definition).
SELF_CONCEPT_KIND = "self_concept_history"
# A Hub chat turn the episode distiller has not read yet (page:lately).
CHAT_KIND = "chat_history_log"
# What Orion said about somebody they opened, by the id of that experience (page:lately).
SOMEONE_KIND = "someone_moment"
REF_KINDS = (PERSON_FACT_KIND, EPISODE_MEMORY_KIND, STANCE_KIND, SELF_CONCEPT_KIND, CHAT_KIND, SOMEONE_KIND)

CURRENT_PAGE_SQL = (
    "SELECT entry_id, version, content, evidence_refs, created_at FROM self_concept_history "
    "WHERE concept_id = %(cid)s AND produced_by = %(by)s ORDER BY created_at DESC LIMIT 1"
)
MAX_VERSION_SQL = "SELECT coalesce(max(version), 0) AS v FROM self_concept_history WHERE concept_id = %(cid)s"

_HANDLE_GROUP = re.compile(r"\s*(?<!\[)\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\](?!\])")
_HANDLE = re.compile(r"S\d+")
# A stored cite: one or more real refs inside single brackets (never double-bracket [[slug]] links).
_REF_KINDS = "|".join(REF_KINDS)
_STORED_CITE = re.compile(
    rf"\s*(?<!\[)\[\s*(?:{_REF_KINDS}):[^\]\s,;]+(?:\s*[,;]\s*(?:{_REF_KINDS}):[^\]\s,;]+)*\s*\](?!\])"
)
# Swing 4: optional [[slug]] wiki links on folded core pages. Grammar is imported from orion.dig.wiki
# so core pages and scratch pages never drift.
_DOUBLE_BRACKET = re.compile(r"\[\[([^\[\]]*)\]\]")
_STRAY_DOUBLE_BRACKET = re.compile(r"\[\[|\]\]")
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"^```[a-zA-Z]*\s*$", re.MULTILINE)
_LEADING_PUNCT = re.compile(r"^[\s.,;:!?)]+")
# A line that is a list item or a heading: the page is plain paragraphs (rule 9).
_LIST_OR_HEADING = re.compile(r"^\s*(?:[-*•#]|\d+[.)])")
# Abbreviations whose period does not end a sentence.
_ABBREVIATIONS = ("dr.", "mr.", "mrs.", "ms.", "st.", "e.g.", "i.e.")
def juniper_words(kind: str, text: str, prompt_quotes: Iterable[str] = ()) -> tuple[str, ...]:
    """The text of a record that is Juniper's own words, decided by where the record came from, never
    by what it looks like. A person fact is her words verbatim (every person_fact voice is an answer,
    edit, profile or reason she wrote); a stance is her message to Orion; a chat turn's caller passes
    only her prompt, never the answer. An episode memory is Orion's own wording: only its verified
    ``chat_prompt`` evidence quotes (episode_memory_evidence, checked against her prompt) are hers,
    whatever its voice. Everything else (self-definitions) holds none."""
    if kind == EPISODE_MEMORY_KIND:
        return tuple(q.strip() for q in prompt_quotes if q and q.strip())
    text = (text or "").strip()
    if text and kind in (PERSON_FACT_KIND, STANCE_KIND, CHAT_KIND):
        return (text,)
    return ()


# Rows that correct something: a page keeps them in the prompt, whatever its row cap.
CORRECTION_RE = re.compile(r"\bcorrect(?:ed|ion|ing|s)?\b|\b(?:is|was|are) not an?\b|\bnot an? \w+[,.]", re.IGNORECASE)


@dataclass(frozen=True)
class PageSource:
    ref: str                 # "<kind>:<id>", kind one of REF_KINDS
    kind: str                # one of REF_KINDS
    text: str
    label: str               # one-line provenance shown to the model
    when: date | None = None
    # The parts of this record that are Juniper's own words (``juniper_words``). Only a quote one of
    # these holds is pinned as hers by the flattening guard (guard.py): a quote of Orion's stays unpinned.
    # Episode memories get theirs from verified chat_prompt evidence (guard_sql.with_prompt_quotes).
    juniper_words: tuple[str, ...] = ()
    # Other days that are true of this record: the day a standing self-definition was asked about again
    # and kept (``reaffirmed_at``, issue #5595), and the Denver day where it differs from the UTC one. A
    # sentence that cites the record may use them.
    other_days: tuple[date, ...] = ()


@dataclass
class CurrentPage:
    version: int
    content: str
    created_at: datetime | None = None


@dataclass
class PageCheck:
    ok: bool
    errors: list[str] = field(default_factory=list)
    word_count: int = 0
    sentence_count: int = 0
    clean_text: str = ""
    stored_text: str = ""
    refs: list[str] = field(default_factory=list)
    # Each sentence with the real refs it cites (in page order), for page-specific checks.
    cited: list[tuple[str, list[str]]] = field(default_factory=list)
    # Valid [[slug]] wiki links on the page (deduplicated, in order of appearance) and total occurrences.
    wiki_links: list[str] = field(default_factory=list)
    wiki_link_occurrences: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "errors": list(self.errors), "word_count": self.word_count,
                "sentence_count": self.sentence_count, "refs": len(self.refs),
                "wiki_links": len(self.wiki_links), "wiki_link_occurrences": self.wiki_link_occurrences}


def is_valid_wiki_slug(slug: str) -> bool:
    """True when ``slug`` matches the scratch-wiki slug grammar and is not a reserved command/segment."""
    if not slug or len(slug) > WIKI_MAX_SLUG_LEN or not WIKI_SLUG_RE.fullmatch(slug):
        return False
    segs = slug.split("/")
    if segs[0] in WIKI_RESERVED_SLUGS or segs[0] in WIKI_RESERVED_TOP_NAMES:
        return False
    if any(seg in WIKI_RESERVED_SEGMENTS for seg in segs):
        return False
    return True


def _is_triple_bracketed(text: str, match: re.Match[str]) -> bool:
    return (match.start() > 0 and text[match.start() - 1] == "[") or (
        match.end() < len(text) and text[match.end()] == "]"
    )


_WIKI_DENYLIST_CACHE: tuple[str, float, set[str]] | None = None


def _wiki_link_denylist_path() -> Path | None:
    """Prefer the live read-only host checkout denylist (``ORION_DIG_NOW_ROOT``, mounted ro in
    orion-durable-runs) so host denylist additions take effect on the next fold without an image
    rebuild; fall back to the image-baked copy beside ``orion/``."""
    from orion.privacy.personal_terms import DENYLIST_REL

    env_root = str(os.environ.get("ORION_DIG_NOW_ROOT") or "").strip()
    candidates = []
    if env_root:
        candidates.append(Path(env_root) / DENYLIST_REL)
    candidates.append(Path(__file__).resolve().parents[3] / DENYLIST_REL)
    for path in candidates:
        if path.is_file():
            return path
    return None


def _wiki_link_denylist() -> set[str] | None:
    """Hashed personal-terms denylist for screening [[slug]] links on core pages (same rule as
    orion.dig.wiki._slug_hits). Cached by path + mtime; returns None if missing or corrupt."""
    global _WIKI_DENYLIST_CACHE
    from orion.privacy.personal_terms import load_denylist

    path = _wiki_link_denylist_path()
    if path is None:
        return None
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    if _WIKI_DENYLIST_CACHE is not None and _WIKI_DENYLIST_CACHE[0] == str(path) and _WIKI_DENYLIST_CACHE[1] == mtime:
        return _WIKI_DENYLIST_CACHE[2]
    try:
        hashes = load_denylist(path)[0]
    except (OSError, ValueError):
        return None
    if not hashes:
        return None
    _WIKI_DENYLIST_CACHE = (str(path), mtime, hashes)
    return hashes


def _wiki_slug_hits_personal_terms(slug: str, hashes: set[str]) -> bool:
    from orion.privacy.personal_terms import line_hits

    return bool(line_hits(slug.replace("/", " ").replace("-", " "), hashes))


def count_wiki_links(text: str) -> int:
    """Total valid ``[[slug]]`` occurrences in ``text`` (for enforcing ``MAX_WIKI_LINKS``)."""
    count = 0
    for m in _DOUBLE_BRACKET.finditer(text or ""):
        if _is_triple_bracketed(text, m):
            continue
        if is_valid_wiki_slug(m.group(1)):
            count += 1
    return count


def resolve_wiki_links(links: Sequence[str], *,
                       scratch_slugs: Collection[str] | None = None,
                       scratch_states: Mapping[str, str] | None = None) -> list[dict[str, str]]:
    """Classify each core-page ``[[slug]]`` target as ``core``, ``scratch``, ``archived``,
    ``stale``, ``missing``, or ``unchecked`` (when the scratch store was not read)."""
    states: dict[str, str] | None
    if scratch_states is not None:
        states = {str(k): str(v) for k, v in scratch_states.items()}
    elif scratch_slugs is not None:
        states = {str(s): "scratch" for s in scratch_slugs}
    else:
        states = None
    out: list[dict[str, str]] = []
    for slug in dict.fromkeys(links):
        if slug in WIKI_CORE_PAGE_SLUGS:
            target = "core"
        elif states is None:
            target = "unchecked"
        elif slug in states:
            state = states[slug]
            target = state if state in ("scratch", "archived", "stale") else "scratch"
        else:
            target = "missing"
        out.append({"slug": slug, "target": target})
    return out


def extract_wiki_links(text: str) -> list[str]:
    """Valid ``[[slug]]`` targets in ``text``, deduplicated in order of appearance."""
    seen: dict[str, None] = {}
    for m in _DOUBLE_BRACKET.finditer(text or ""):
        if _is_triple_bracketed(text, m):
            continue
        slug = m.group(1)
        if is_valid_wiki_slug(slug):
            seen.setdefault(slug, None)
    return list(seen)


def invalid_wiki_links(text: str) -> list[str]:
    """Malformed ``[[...]]`` tokens or stray ``[[`` / ``]]`` in ``text``."""
    bad: list[str] = []
    if not text:
        return bad
    spans: list[tuple[int, int]] = []
    for m in _DOUBLE_BRACKET.finditer(text):
        if _is_triple_bracketed(text, m):
            s = max(0, m.start() - 1) if m.start() > 0 and text[m.start() - 1] == "[" else m.start()
            e = min(len(text), m.end() + 1) if m.end() < len(text) and text[m.end()] == "]" else m.end()
            bad.append(text[s:e])
            spans.append((s, e))
            continue
        spans.append((m.start(), m.end()))
        if not is_valid_wiki_slug(m.group(1)):
            bad.append(m.group(0))
    if not spans:
        remainder = text
    else:
        pieces: list[str] = []
        cursor = 0
        for s, e in spans:
            if s > cursor:
                pieces.append(text[cursor:s])
            pieces.append(" ")
            cursor = max(cursor, e)
        pieces.append(text[cursor:])
        remainder = "".join(pieces)
    m_stray = _STRAY_DOUBLE_BRACKET.search(remainder)
    if m_stray:
        bad.append(remainder[max(0, m_stray.start() - 8):min(len(remainder), m_stray.end() + 24)].strip())
    return bad


def strip_wiki_links(text: str) -> str:
    """Replace valid ``[[slug]]`` links with a punctuation boundary (``" ; "``) so referent, veto,
    and origin memory-loss checks ignore link tokens without gluing adjacent prose words together."""
    if not text or "[[" not in text:
        return text
    return _DOUBLE_BRACKET.sub(
        lambda m: " ; " if (not _is_triple_bracketed(text, m) and is_valid_wiki_slug(m.group(1))) else m.group(0),
        text,
    )


def _as_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).astimezone(timezone.utc).date()
    if isinstance(value, date):
        return value
    return None


def current_page_from_row(row: Mapping[str, Any] | None) -> CurrentPage | None:
    if not row:
        return None
    content = str(row.get("content") or "").strip()
    if not content:
        return None
    try:
        version = int(row.get("version") or 0)
    except (TypeError, ValueError):
        version = 0
    created = row.get("created_at")
    return CurrentPage(version=version, content=content, created_at=created if isinstance(created, datetime) else None)


def handle_map(sources: Sequence[PageSource]) -> dict[str, PageSource]:
    return {f"S{i}": src for i, src in enumerate(sources, start=1)}


def _strip_wrapping(raw: str) -> str:
    text = _THINK.sub("", raw or "")
    text = _FENCE.sub("", text)
    return text.strip()


def _is_inch_mark(text: str, i: int, in_quote: bool) -> bool:
    """A straight double quote right after a digit, while no quote is open, is an inch mark (6'5").
    Inside an open quote it closes the quote ("... in 1990")."""
    return text[i] == '"' and not in_quote and i > 0 and text[i - 1].isdigit()


def _ends_in_abbreviation(piece: str) -> bool:
    words = piece.split()
    return bool(words) and words[-1].lower().lstrip("(\"“") in _ABBREVIATIONS


def split_sentences(text: str) -> list[str]:
    """Sentences of one line of the page. A sentence ends at . ! or ? (or a closing quote right
    after one) followed by whitespace, whatever case comes next, except after Dr./Mr./Mrs./Ms./St./
    e.g./i.e. Quote-aware: a period inside an open quote does not end a sentence (Juniper's quoted
    words often hold several). Newlines are handled by the caller: every line break is a hard
    sentence break."""
    sentences: list[str] = []
    start = 0
    in_quote = False
    for i, ch in enumerate(text):
        if ch == '"' and not _is_inch_mark(text, i, in_quote):
            in_quote = not in_quote
        elif ch == "“":
            in_quote = True
        elif ch == "”":
            in_quote = False
        if in_quote:
            continue
        ends = ch in ".!?" or (ch in '"”' and i > 0 and text[i - 1] in ".!?")
        if not ends or i + 1 >= len(text) or not text[i + 1].isspace():
            continue
        piece = text[start:i + 1].strip()
        if ch == "." and _ends_in_abbreviation(piece):
            continue
        if piece:
            sentences.append(piece)
        start = i + 1
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def quote_is_open(text: str) -> bool:
    """True when ``text`` ends inside an unclosed double quote (inch marks ignored)."""
    in_quote = False
    for i, ch in enumerate(text):
        if ch == '"' and not _is_inch_mark(text, i, in_quote):
            in_quote = not in_quote
        elif ch == "“":
            in_quote = True
        elif ch == "”":
            in_quote = False
    return in_quote


_QUOTE_MIN_WORDS = 3


def _norm(text: str) -> str:
    text = text.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    # Apostrophes stay inside words (don't, 6'5) but not at their edges: a record's 'single quotes'
    # around her words must not stop a whole-word match.
    words = (w.strip("'") for w in re.sub(r"[^a-z0-9' ]+", " ", text).split())
    return " ".join(w for w in words if w)


def quoted_spans(sentence: str) -> list[str]:
    """Double-quoted spans of a sentence ("..." or “...”). A double quote right after a digit is an
    inch mark (6'5"), not a quote."""
    spans: list[str] = []
    start: int | None = None
    for i, ch in enumerate(sentence):
        if _is_inch_mark(sentence, i, start is not None):
            continue
        if ch in '"“' and start is None:
            start = i + 1
        elif ch in '"”' and start is not None:
            spans.append(sentence[start:i])
            start = None
    return spans


_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december")
_ORD = r"(?:st|nd|rd|th)?"
# "August 13" / "August 13th": a date, checked against a record's day, not as a number.
DATE_MENTION = re.compile(rf"\b({'|'.join(m.capitalize() for m in _MONTHS)})\s+(\d{{1,2}}){_ORD}\b")
# A digit number: "1,400,000" (thousands commas), "2.5", "13th", "1990s", "10pm". Not "S12" or "v2" (a
# letter or dot right before it), so cite handles and version tags are not numbers.
_NUMBER = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?[a-zA-Z]*(?![\w])")


def _bare_number(n: str) -> str:
    """One written form per value: "13th" -> "13", "1990s" -> "1990", "1,400" -> "1400", "08" -> "8",
    "2.50" -> "2.5", "2.0" -> "2". A sign is not part of the match, so "-5" is backed by "5"."""
    n = re.sub(r"[a-zA-Z]+$", "", n).replace(",", "")
    whole, _, frac = n.partition(".")
    whole = str(int(whole)) if whole else "0"
    frac = frac.rstrip("0")
    return f"{whole}.{frac}" if frac else whole


def date_parts(when: date | None) -> str:
    """A record's date as the numbers a page may say about it ("2026 11 20"): the prompt shows every
    record's date, and a page may write it as "2026-11-20", "Nov 20" or "the 20th"."""
    return f"{when.year} {when.month} {when.day}" if when else ""


def sentence_numbers(sentence: str) -> list[str]:
    """Digit numbers in a sentence, outside "Month D" dates, bare (``_bare_number``).
    Numbers inside ``[[slug]]`` are checked the same way as prose so a slug cannot smuggle an unbacked number."""
    return [_bare_number(n) for n in _NUMBER.findall(DATE_MENTION.sub(" ", sentence))]


def unbacked_numbers(sentence: str, cited_texts: Sequence[str]) -> list[str]:
    """The sentence's numbers (``sentence_numbers``) that appear in none of the cited texts. Digits
    only: "5" is not backed by "five". Shared by ``check_page`` and the page:origin history eval
    (issue #3776). ``check_page`` adds each cited record's date (``date_parts``) to its texts."""
    pool = {_bare_number(n) for n in _NUMBER.findall(" ".join(cited_texts))}
    return [n for n in sentence_numbers(sentence) if n not in pool]


_ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_YEAR_AFTER = re.compile(r",?\s+(\d{4})\b")


def _date_claims(text: str) -> list[tuple[str, int | None, int, int]]:
    """Every "Month D", "Month D, YYYY" and "YYYY-MM-DD" in a text (including inside ``[[slug]]`` so a
    slug cannot smuggle an unbacked date): (as written, year or None, month, day)."""
    out: list[tuple[str, int | None, int, int]] = []
    for m in DATE_MENTION.finditer(text):
        year = _YEAR_AFTER.match(text, m.end())
        out.append((text[m.start():year.end() if year else m.end()], int(year.group(1)) if year else None,
                    _MONTHS.index(m.group(1).lower()) + 1, int(m.group(2))))
    out.extend((m.group(0), int(m.group(1)), int(m.group(2)), int(m.group(3))) for m in _ISO_DATE.finditer(text))
    return out


def unbacked_dates(sentence: str, sources: Sequence[PageSource]) -> list[str]:
    """The sentence's dates that no cited record holds: not its day, not one of its ``other_days``, not a
    date in its text. A "Month D" in a record's text is the last one on or before the record's own day; in
    an undated record it backs no year. The number check reads an ISO date as three numbers and leaves
    "Month D" out, so neither is safe there alone."""
    held = {(d.year, d.month, d.day) for s in sources for d in (s.when, *s.other_days) if d}
    for s in sources:
        for _, year, month, day in _date_claims(s.text):
            if year is None and s.when:
                year = s.when.year - ((month, day) > (s.when.month, s.when.day))
            held.add((year, month, day))
    return [written for written, year, month, day in _date_claims(sentence)
            if not any((month, day) == (m, d) and year in (None, y) for y, m, d in held)]


def _clean(text: str) -> str:
    text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return "\n".join(line.rstrip() for line in text.splitlines()).strip()


# A pronoun touching a slash ("never he/him") names a pronoun, it does not use one.
_MALE_PRONOUN = re.compile(r"(?<![/\w])(?:he|him|his|himself)(?![/\w])", re.IGNORECASE)
_JUNIPER_SUBJECT = re.compile(r"^[\s\"“'‘(]*Juniper\b(?!['’]s)")
_STARTS_MALE_PRONOUN = re.compile(r"^[\s\"“'‘(]*(?:he|him|his|himself)(?![/\w])", re.IGNORECASE)
_CAPITALIZED = re.compile(r"\b[A-Z][a-zA-Z'’-]*")
# Capitalized words that are not another person this sentence could mean.
_NOT_ANOTHER_PERSON = {"I", "Orion", "Juniper", "He", "His", "Him", "Himself"}


def _names_someone_else_first(sentence: str, pronoun_at: int) -> bool:
    """True when a capitalized word other than Juniper/Orion/I comes before the pronoun (after the
    sentence's first word), so the he/him may be about that person ("Juniper says Pip thinks he
    ..."). Words after the pronoun ("... he lives in Millbrook") do not count. Known miss, accepted
    to stay narrow: any capitalized word counts, so "Juniper told me in March that he ..." passes."""
    words = [re.sub(r"['’]s$", "", w) for w in _CAPITALIZED.findall(sentence[:pronoun_at])]
    return any(w not in _NOT_ANOTHER_PERSON for w in words[1:])


def misgendered_sentences(sentences: Sequence[str]) -> list[str]:
    """Sentences that call Juniper he/him/his. Narrow on purpose: only (a) a sentence whose subject
    is Juniper (it starts with "Juniper", not "Juniper's") with a he/him/his/himself that no other
    name comes before, and (b) the sentence right after a Juniper sentence that names no one else,
    when it starts with He/His/Him. A he about Pip in "Juniper says Pip thinks he is a dinosaur", or
    "He is five." after "Juniper and Rowan have a son, Pip.", is left alone. A pronoun written as a
    pronoun ("she/her, never he/him") is not a use of it."""
    out: list[str] = []
    prev_juniper = False
    for sentence in sentences:
        juniper = bool(_JUNIPER_SUBJECT.match(sentence))
        pronoun = _MALE_PRONOUN.search(sentence) if juniper else None
        if pronoun is not None and not _names_someone_else_first(sentence, pronoun.start()):
            out.append(sentence)
        elif prev_juniper and _STARTS_MALE_PRONOUN.match(sentence):
            out.append(sentence)
        prev_juniper = juniper and not _names_someone_else_first(sentence, len(sentence))
    return out


def check_page(raw: str, handles: Mapping[str, PageSource], *, word_cap: int = WORD_CAP,
               min_sentences: int = MIN_SENTENCES, max_wiki_links: int = MAX_WIKI_LINKS,
               denylist_hashes: set[str] | None = None) -> PageCheck:
    """Deterministic truth check on the model's page. Never repairs, only accepts or rejects."""
    text = _strip_wrapping(raw)
    errors: list[str] = []
    if not text:
        return PageCheck(ok=False, errors=["empty"])
    if "<think" in text.lower() or "</think" in text.lower():
        errors.append("leftover_think")
    sentences: list[tuple[str, list[str]]] = []
    # Every line break is a hard sentence break: a cite never reaches back across a line, so a
    # title line or an uncited first paragraph cannot borrow the next line's cite.
    for line in text.splitlines():
        if not line.strip():
            continue
        if _LIST_OR_HEADING.match(line):
            errors.append(f"list_or_heading_line: {line.strip()[:80]}")
        if quote_is_open(line):
            errors.append(f"unbalanced_quote: {line.strip()[:80]}")
        for bad_link in invalid_wiki_links(line):
            errors.append(f"invalid_wiki_link: {bad_link[:80]}")
        line_start = len(sentences)
        pos = 0
        for match in _HANDLE_GROUP.finditer(line):
            chunk = _LEADING_PUNCT.sub("", line[pos:match.start()])
            cites = _HANDLE.findall(match.group(1))
            pos = match.end()
            if not chunk.strip():
                if len(sentences) > line_start:   # "[S4] [S9]" or "[S4]. [S9]": more cites, same sentence
                    sentences[-1][1].extend(cites)
                else:
                    errors.append("cite_without_sentence")
                continue
            parts = split_sentences(chunk)
            for uncited in parts[:-1]:
                errors.append(f"uncited: {uncited[:120]}")
                sentences.append((uncited, []))
            sentences.append((parts[-1], list(cites)))
        tail = _LEADING_PUNCT.sub("", line[pos:]).strip()
        if tail:
            for uncited in split_sentences(tail):
                errors.append(f"uncited: {uncited[:120]}")
                sentences.append((uncited, []))

    refs: list[str] = []
    cited: list[tuple[str, list[str]]] = []
    for sentence, cites in sentences:
        cited.append((sentence, [handles[h].ref for h in cites if h in handles]))
        cited_pairs: list[tuple[str, str]] = []
        raw_texts: list[str] = []
        for handle in cites:
            src = handles.get(handle)
            if src is None:
                errors.append(f"unresolvable_cite: {handle}")
                continue
            cited_pairs.append((_norm(src.text), src.text))
            raw_texts.append(" ".join([src.text, *map(date_parts, (src.when, *src.other_days))]))
            if src.ref not in refs:
                refs.append(src.ref)
        if not cites:
            continue
        # A quote is a claim about someone's exact words: it must be in a record this sentence cites,
        # and the fold must not inject [[slug]] links inside a quoted span unless the matching record itself holds them.
        for span in quoted_spans(sentence):
            quote = _norm(span)
            # Whole words only: "1990" must not match inside "19901".
            matching_bodies = [raw_body for norm_body, raw_body in cited_pairs if f" {quote} " in f" {norm_body} "]
            if len(quote.split()) >= _QUOTE_MIN_WORDS and not matching_bodies:
                errors.append(f"unsupported_quote: {span[:80]}")
            bodies_for_link = matching_bodies if len(quote.split()) >= _QUOTE_MIN_WORDS else [b for _, b in cited_pairs]
            for slug in extract_wiki_links(span):
                if not any(f"[[{slug}]]" in body for body in bodies_for_link):
                    errors.append(f"wiki_link_in_quote: [[{slug}]]")
        # A number is a claim too (#3776): it must be in a record this sentence cites. A kept sentence
        # whose cite moved to a record without its number is refused, not shipped.
        for number in dict.fromkeys(unbacked_numbers(sentence, raw_texts)):
            errors.append(f"unbacked_number: {number} in: {sentence[:80]}")

    # Juniper uses she/her (rule 1 of the fold prompt). A page that calls her he/him never ships.
    for sentence in misgendered_sentences([sentence for sentence, _ in sentences]):
        errors.append(f"misgenders_juniper: {sentence[:120]}")

    def _stored(match: re.Match[str]) -> str:
        real = [handles[h].ref for h in _HANDLE.findall(match.group(1)) if h in handles]
        return f" [{', '.join(dict.fromkeys(real))}]" if real else ""

    wiki_links = extract_wiki_links(text)
    total_wiki_links = count_wiki_links(text)
    if total_wiki_links > max_wiki_links:
        errors.append(f"too_many_wiki_links: {total_wiki_links} > {max_wiki_links}")
    if wiki_links:
        hashes = _wiki_link_denylist() if denylist_hashes is None else denylist_hashes
        if not hashes:
            errors.append("wiki_link_denylist_unreadable: cannot screen [[slug]] links")
        else:
            hit_count = sum(1 for slug in wiki_links if _wiki_slug_hits_personal_terms(slug, hashes))
            if hit_count:
                errors.append(f"personal_term_wiki_link: {hit_count} slug(s)")
    clean = _clean(_HANDLE_GROUP.sub("", text))
    stored = _clean(_HANDLE_GROUP.sub(_stored, text))
    words = len(clean.split())
    cited_sentences = sum(1 for _, cites in sentences if cites)
    if words > word_cap:
        errors.append(f"over_cap: {words} words > {word_cap}")
    if cited_sentences < min_sentences:
        errors.append(f"too_thin: {cited_sentences} cited sentences < {min_sentences}")
    return PageCheck(ok=not errors, errors=errors, word_count=words, sentence_count=len(sentences),
                     clean_text=clean, stored_text=stored, refs=refs, cited=cited, wiki_links=wiki_links,
                     wiki_link_occurrences=total_wiki_links)


def render_text(content: str) -> str:
    """Stored page text -> what a prompt shows: the cites removed, the words untouched."""
    return _clean(_STORED_CITE.sub("", content or ""))


def history_row(check: PageCheck, *, concept_id: str, version: int, now: datetime | None = None):
    """The ``self_concept_history`` row for a passed check. Refuses a failed one."""
    from orion.schemas.self_concept_history import SelfConceptHistoryV1

    if not check.ok:
        raise ValueError(f"page check failed: {check.errors[:3]}")
    return SelfConceptHistoryV1(
        concept_id=concept_id, version=int(version), content=check.stored_text,
        evidence_refs=list(check.refs), produced_by=PRODUCED_BY,
        **({"created_at": now} if now is not None else {}))


def core_page_from_payload(payload: Any, *, concept_id: str):
    """A felt-state lane payload -> ``CorePageV1`` for the grounding capsule, or None when there is
    no usable page."""
    from orion.schemas.thought import CorePageV1

    if not isinstance(payload, Mapping):
        return None
    text = render_text(str(payload.get("content") or ""))
    if not text:
        return None
    try:
        version = int(payload.get("version") or 0)
    except (TypeError, ValueError):
        version = 0
    refs = payload.get("evidence_refs")
    return CorePageV1(
        concept_id=str(payload.get("concept_id") or concept_id), version=version, text=text,
        written_at=str(payload.get("created_at") or "")[:10] or None,
        evidence_count=len(refs) if isinstance(refs, list) else 0)


def length_rule() -> str:
    """The length rule every page's prompt ends its rules with (same words on every page)."""
    return (f"About {TARGET_WORDS} words, in at most {TARGET_SENTENCES} sentences. A page over {WORD_CAP} words "
            "is thrown away, so stop well before that. Plain paragraphs. No title, no list, no preamble, no "
            "closing note.")


def wiki_link_rule() -> str:
    """The optional wiki-link rule shared by folded core pages (Swing 4 of the wiki design)."""
    return (
        f"You may optionally link to a related page or topic in double brackets (at most {MAX_WIKI_LINKS} "
        "per page) using a lowercase word slug (letters, hyphens, optional '/' folder), like [[lately]], "
        "[[origin]], [[juniper]], or [[walkway-at-dusk]]. Avoid dates or numbers inside [[slug]] unless the "
        "cited record holds them, and never put private personal names or places inside a [[slug]]. A link "
        "to a page that does not exist yet is allowed. Keep links sparse and never put them inside quotation "
        "marks. A [[slug]] link is not a cite: every sentence still ends with its [S..] cites."
    )


_OVER_CAP = re.compile(r"^over_cap: (\d+) words > (\d+)$")
_UNBACKED_NUMBER = re.compile(r"^unbacked_(?:number|date): (.+?) in: ")


def retry_note(errors: Sequence[str], sentence_count: int = 0) -> str | None:
    """A rejected page's errors -> the line(s) the next attempt's prompt ends with, or None.

    - over cap: says the word count and asks for a shorter page, with a sentence budget scaled from
      the last page (its sentences x TARGET_WORDS / its words), never above TARGET_SENTENCES;
    - unbacked numbers (#3776) and dates (issue #5595): names the numbers and asks to cite the record that holds each one or
      leave it out;
    - malformed wiki links or wiki links placed inside quotation marks: explains the [[slug]] rules
      without echoing page text.
    Other errors get no note."""
    notes: list[str] = []
    for err in errors:
        m = _OVER_CAP.match(str(err))
        if m:
            words = int(m.group(1))
            budget = TARGET_SENTENCES
            if sentence_count > 0 and words > 0:
                budget = max(3, min(TARGET_SENTENCES, sentence_count * TARGET_WORDS // words))
            shape = f" in {sentence_count} sentences" if sentence_count > 0 else ""
            notes.append(f"Your last page was {words} words{shape}, over the {m.group(2)}-word cap, and was thrown "
                         f"away. Write a shorter page: at most {budget} sentences, about {TARGET_WORDS} words. Cut "
                         "the least important sentences; keep every sentence cited. Drop optional [[slug]] links "
                         "first if present.")
            break
    numbers = list(dict.fromkeys(m.group(1) for m in (_UNBACKED_NUMBER.match(str(e)) for e in errors) if m))
    if numbers:
        notes.append(f"Your last page was thrown away because a sentence used a number that no record it cites "
                     f"holds: {', '.join(numbers)}. Cite the record that holds the number, or leave the number out.")
    if any(str(e).startswith("invalid_wiki_link:") for e in errors):
        notes.append(
            "Your last page was thrown away because it had a malformed [[slug]] wiki link. Wiki links use "
            "lowercase letters, digits, hyphens, and optional '/' folders (like [[lately]] or [[walkway-at-dusk]]), "
            "never cite handles like [[S1]]; cite records with single brackets [S1]."
        )
    if any(str(e).startswith("wiki_link_in_quote:") for e in errors):
        notes.append(
            "Your last page was thrown away because it put a [[slug]] wiki link inside quotation marks. Keep "
            "quoted words verbatim and place any [[slug]] link outside quotation marks."
        )
    too_many = next((str(e) for e in errors if str(e).startswith("too_many_wiki_links:")), None)
    if too_many is not None:
        if too_many.rstrip().endswith("> 0"):
            notes.append(
                "Your last page was thrown away because [[slug]] wiki links are currently turned off. "
                "Write the page without any [[slug]] links."
            )
        else:
            notes.append(
                f"Your last page was thrown away because it had more than {MAX_WIKI_LINKS} [[slug]] wiki links. "
                f"Keep at most {MAX_WIKI_LINKS} optional links, or leave them out."
            )
    if any(str(e).startswith("personal_term_wiki_link:") for e in errors):
        notes.append(
            "Your last page was thrown away because a [[slug]] wiki link contained a personal name or private "
            "place. Keep personal names in prose where the page asks for them, and use non-personal topic slugs "
            "inside [[slug]] links."
        )
    if any(str(e).startswith("wiki_link_denylist_unreadable:") for e in errors):
        notes.append(
            "Your last page was thrown away because the wiki-link privacy screen could not be read tonight. "
            "Write the page without any [[slug]] links."
        )
    return "\n".join(notes) or None


def with_retry_note(prompt: str, note: str | None) -> str:
    return f"{prompt}\n\n{note}" if note else prompt


# A list of handles and nothing else, so "[S25 Ultra]" stays. Before an inner bracket ("[S2 [a]]") only the opening one changes.
_HANDLE_IN_TEXT = re.compile(r"\[(\s*S\s*\d+(?:\s*[,;]\s*S?\s*\d+)*\s*)(?:(\])|(?=\[))", re.I)


def _in_round_brackets(found: re.Match[str]) -> str:
    return f"({found[1]}" + (")" if found[2] else "")


def source_lines(sources: Sequence[PageSource]) -> list[str]:
    """The numbered record lines of a fold prompt, one record per line (inner whitespace folded). A "[S2]" inside a record's
    text becomes "(S2)": only the list itself may open a record."""
    out = []
    for handle, src in handle_map(sources).items():
        stamp = f" {src.when.isoformat()}" if src.when else ""
        text = _HANDLE_IN_TEXT.sub(_in_round_brackets, " ".join(src.text.split()))
        out.append(f"[{handle}]{stamp} {src.label}: {text}")
    return out


@dataclass(frozen=True)
class FoldSpec:
    """Everything the nightly fold needs to fold one page.

    ``source_sql`` maps a name to a parameterless query; the fold runs each and hands
    ``{name: rows}`` to ``sources``. ``newest_sql`` returns one column ``newest``: when anything the
    page reads last changed (any status, so a rejection counts)."""

    slug: str                 # "juniper" -> POST /core-pages/juniper/fold
    concept_id: str           # "page:juniper"
    source_sql: Mapping[str, str]
    newest_sql: str
    sources: Callable[[Mapping[str, list[dict]]], list[PageSource]]
    prompt: Callable[[Sequence[PageSource], "CurrentPage | None"], str]
    check: Callable[[str, Mapping[str, PageSource]], PageCheck]
    # The page's sources are a time window (page:lately): records age out of them every night, so a
    # pinned quote that leaves with its record is the page working, not flattening (guard flag rule).
    rolling_window: bool = False

    def history_row(self, check: PageCheck, *, version: int, now: datetime | None = None):
        return history_row(check, concept_id=self.concept_id, version=version, now=now)
