"""Flattening guard for Orion's core pages (issue #3553).

Spec: docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md, Recall rev 2,
"Flattening guard", "Corrections, not approval", "Vetoes attach to the claim".

The nightly fold rewrites each page from scratch. Each night's change can look small while the page
slowly loses what it held. This module compares a new fold against three earlier versions:

- the **previous** version (what changed tonight);
- the **fixed anchor**: the last version Juniper reviewed (``memory_page_review``), or v1 until she
  has reviewed one. Cumulative drift is measured here, so total loss stays bounded;
- the **rolling anchor**: the oldest version in the last 7 days (recent movement).

It raises flags. Flags never stop a fold (Decision 1: no approval gate). The one gate is the pin: a
fold that drops a pinned verbatim quote of Juniper's is rejected (``pin_check``).

Flags (``GuardReport.flags``):

- ``steady_shrink``: the page got shorter on 3+ folds in a row, or is 10%+ shorter than the fixed
  anchor, with no correction or veto in that window.
- ``uncorrected_cite_loss``: a cite dropped (tonight, or since the fixed anchor) while its record is
  still servable, the fold could still cite it, no veto names it, and the sentence that carried it
  changed or left. A re-cite (the same sentence, word for word, now resting on another record) is
  counted in the detail but does not raise the flag: no words left the page. Live 2026-12-01, 23 of
  26 dropped cites on page:juniper and 33 of 38 on page:origin were re-cites. Nor does a cite whose
  sentences left because they also cited a removed person fact (``drop_removed``, issue #5328).
- ``anchor_claims_missing``: a sentence of the fixed anchor that no sentence of the new version
  carries (same cite, or most of its words), and no correction, supersede, removed record or veto
  explains it. One removed person fact explains the whole sentence, whatever else it cites: the fold
  leaves such a sentence out on purpose (``drop_removed``). Not when a later version said the claim
  again without a removed fact: losing that one is a loss.
- ``large_rewrite``: more than ``LARGE_REWRITE_SHARE`` of the text changed since the previous version.
- ``pinned_quote_released``: a quote of Juniper's left the page because no record the fold can cite
  holds it any more (its record left the page's sources), or because the pinned quotes together passed
  PIN_MAX_WORDS. It fires on the fold where the quote actually left the page, not on every fold where
  the quote is merely unpinned: an over-cap quote the model keeps raises nothing, so the flag cannot
  stay on night after night (it fires once per quote that leaves). Not a rejection: the cite check would refuse the first kind anyway, and the second
  would let pins crowd the page past its word cap, so pinning either would block every fold. On a page
  whose sources are a time window (``FoldSpec.rolling_window``, page:lately) records age out every
  night, so only the over-cap kind raises the flag there; the count stays in the detail.
- ``quote_not_hers``: the new page still shows, inside quotation marks, a quote the speaker check
  says is not Juniper's (only Orion's wording holds it). Every chat surface reads page quotes as her
  voice, so this asks for review. Flag only: the guard never rewrites a page. It clears when the quote
  leaves the page or its marks, or when a quote veto names it (#4112).

Whose words: a quote is pinned only when a record the fold can cite holds it as Juniper's own words
(``PageSource.juniper_words``: a person fact, a stance, her chat prompt, or an episode memory's
verified chat_prompt evidence quote; never the page's quotation marks, never the memory's wording). A
quote only Orion's wording holds is counted (``not_hers``) and never pinned.

Kept means quoted and cited: a pinned quote is kept only when the new page has it inside quotation
marks, in a sentence that cites a record holding it as her words. Her words written as plain prose,
or quoted under a cite that does not hold them, are a dropped pin.

Pure functions only. SQL lives in ``guard_sql.py``.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Collection, Iterable, Mapping, Protocol, Sequence

from orion.memory.pages.fold import (
    _STORED_CITE, PERSON_FACT_KIND, CurrentPage, _clean, _norm, count_wiki_links, extract_wiki_links,
    quoted_spans, render_text, split_sentences, strip_wiki_links,
)

GUARD_VERSION = 1
# A fold this much shorter than the fixed anchor, with no correction or veto since, is a shrink.
SHRINK_VS_ANCHOR = 0.10
# This many shorter folds in a row, with no correction or veto in the run, is a shrink.
SHRINK_RUN = 3
ROLLING_DAYS = 7
# Share of the previous version's text that changed (1 - difflib ratio on the text without cites).
LARGE_REWRITE_SHARE = 0.5
# An anchor sentence is carried by a new sentence that holds this share of its content words, or that
# shares a cite and at least SAME_CITE_MIN_SHARE of its words (a full reword under the same cite is
# the smoothing the guard exists to catch).
SAME_CLAIM_SHARE = 0.6
SAME_CITE_MIN_SHARE = 0.3
# Quoted spans shorter than this are not pinned (same floor as the cite check's quote rule).
PIN_MIN_WORDS = 3
# Pinned quotes, together, stay under this many words (about a quarter of TARGET_WORDS), so pins can
# never crowd a page past its word cap and block every fold. Quotes past it, in page order, are
# released and flagged.
PIN_MAX_WORDS = 70
# A cited record whose text says it corrects something. Narrower than fold.CORRECTION_RE (which only
# decides what a prompt keeps): the noun or verb with its ending, never bare "correct" ("she is
# correct") and never "correctly", and no "is not a" phrasing. A guard excuse that is too wide hides a
# real loss; one too narrow only raises a flag. A record that supersedes another
# (``RecordState.corrects``) is a correction whatever its words.
GUARD_CORRECTION_RE = re.compile(r"\bcorrect(?:ed|ion|ions|ing|s)\b", re.IGNORECASE)

FLAG_STEADY_SHRINK = "steady_shrink"
FLAG_CITE_LOSS = "uncorrected_cite_loss"
FLAG_CLAIMS_MISSING = "anchor_claims_missing"
FLAG_LARGE_REWRITE = "large_rewrite"
FLAG_QUOTE_RELEASED = "pinned_quote_released"
FLAG_QUOTE_NOT_HERS = "quote_not_hers"
FLAGS = (FLAG_STEADY_SHRINK, FLAG_CITE_LOSS, FLAG_CLAIMS_MISSING, FLAG_LARGE_REWRITE, FLAG_QUOTE_RELEASED,
         FLAG_QUOTE_NOT_HERS)

ANCHOR_REVIEWED = "reviewed"
ANCHOR_FIRST = "first_version"

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_STOP = frozenset(
    "a an the and or but of to in on at for with by from as is are was were be been being it its this that "
    "these those i me my we our you your she her hers he him his they them their what which who whom when "
    "where why how not no so than then there here also very just about into over after before".split())


def _aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


@dataclass(frozen=True)
class PageVersion:
    version: int
    content: str            # stored text, cites in place ("... [episode_memory:<id>].")
    created_at: datetime

    @property
    def chars(self) -> int:
        return len(render_text(self.content))


@dataclass(frozen=True)
class RecordState:
    """One cited record as the guard needs it. ``gone_at``: when it stopped being servable (removed,
    superseded, rejected); None while it is servable.

    Who builds these decides what "no entry" means. ``guard_sql.records_from_rows`` gives every ref of
    a kind it can look up an entry: a looked-up ref with no row (hard-deleted) gets ``gone_at=EPOCH``,
    so it explains a loss (``record_gone``) but is not a correction inside any window. Only kinds with
    no lookup (self_concept_history, chat_history_log) have no entry, and ``compare`` reads those as
    servable: the guard cannot see them change.

    ``corrects``: this record supersedes another (episode_memory.supersedes_memory_id)."""

    ref: str
    text: str = ""
    created_at: datetime | None = None
    gone_at: datetime | None = None
    corrects: bool = False
    #: Juniper took the record back. A sentence that cites it leaves the page whole, like one that cites a removed fact.
    taken_back: bool = False

    def servable_at(self, at: datetime) -> bool:
        gone = _aware(self.gone_at)
        return gone is None or gone > _aware(at)


@dataclass(frozen=True)
class Veto:
    """A veto Juniper set on a page sentence (``memory_page_veto``, Hub page view). ``refs``: the cites
    of the vetoed claim. ``quote``: set only on a quote veto, the quoted span it names."""

    created_at: datetime
    refs: tuple[str, ...] = ()
    quote: str | None = None
    claim: str = ""


@dataclass
class PageSentence:
    text: str
    refs: list[str] = field(default_factory=list)


_LEADING_CITES = re.compile(rf"(?:{_STORED_CITE.pattern})+")


def _cite_refs(text: str) -> list[str]:
    refs: list[str] = []
    for m in _STORED_CITE.finditer(text):
        inner = m.group(0).strip()[1:-1]
        refs.extend(r.strip() for r in re.split(r"[,;]", inner) if r.strip())
    return refs


def page_sentences(content: str) -> list[PageSentence]:
    """A stored page -> its sentences (cites removed) with the refs each one cites."""
    out: list[PageSentence] = []
    for line in (content or "").splitlines():
        if not line.strip():
            continue
        line_start = len(out)   # a cite never reaches back across a line (as in fold.check_page)
        for piece in split_sentences(line):
            # "... sentence. [refs] Next sentence [refs2]." splits after the period, so the piece starts
            # with the cite of the sentence before: it belongs there, not to this one (live page:origin
            # v7, 2026-11-24: her quote read as cited to the next sentence's record).
            lead = _LEADING_CITES.match(piece)
            if lead and len(out) > line_start:
                out[-1].refs.extend(_cite_refs(lead.group(0)))
                piece = piece[lead.end():]
            refs = _cite_refs(piece)
            text = _clean(_STORED_CITE.sub("", piece)).strip()
            if not _norm(text):
                if len(out) > line_start:   # "... sentence. [refs]": the cite belongs to the sentence before
                    out[-1].refs.extend(refs)
                continue
            out.append(PageSentence(text=text, refs=refs))
    return out


def page_refs(content: str) -> list[str]:
    seen: dict[str, None] = {}
    for s in page_sentences(content):
        for r in s.refs:
            seen.setdefault(r, None)
    return list(seen)


def _content_words(text: str) -> set[str]:
    return {w for w in _norm(text).split() if len(w) > 2 and w not in _STOP}


def _word_share(sentence: PageSentence, other: PageSentence) -> float:
    """How much of ``sentence``'s content words ``other`` holds."""
    words = _content_words(sentence.text)
    return len(words & _content_words(other.text)) / len(words) if words else 1.0


def carried(sentence: PageSentence, new: Sequence[PageSentence]) -> bool:
    """Does any new sentence carry this claim: SAME_CLAIM_SHARE of its content words, or a shared
    cite with SAME_CITE_MIN_SHARE of them. Word overlap stands in for meaning: a full rewording under
    a new cite reads as missing (a false flag, never a silent loss)."""
    refs = set(sentence.refs)
    for other in new:
        share = _word_share(sentence, other)
        if share >= SAME_CLAIM_SHARE or (refs & set(other.refs) and share >= SAME_CITE_MIN_SHARE):
            return True
    return False


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, render_text(a), render_text(b), autojunk=False).ratio()


# --------------------------------------------------------------------------- pin (the one gate)


def pinned_quotes(content: str) -> list[str]:
    """Double-quoted spans of PIN_MIN_WORDS+ words on a page, in order, once each: the candidates.
    Whose words they are is decided by the sources (``pins_for``), not by the quotation marks."""
    seen: dict[str, str] = {}
    for s in page_sentences(content):
        for span in quoted_spans(s.text):
            key = _norm(span)
            if len(key.split()) >= PIN_MIN_WORDS:
                seen.setdefault(key, span)
    return list(seen.values())


def _holds(text: str, quote: str) -> bool:
    return f" {_norm(quote)} " in f" {_norm(text)} "


def quoted_on(content: str, quote: str) -> bool:
    """Is ``quote`` on the page ``content`` inside quotation marks (under any cite)?"""
    return any(_holds(span, quote) for s in page_sentences(content) for span in quoted_spans(s.text))


class PinSource(Protocol):
    """What the pin needs of a source: ``fold.PageSource`` fits."""

    ref: str
    text: str
    juniper_words: tuple[str, ...]


@dataclass
class PinCheck:
    pinned: list[str] = field(default_factory=list)    # quotes the new fold must keep
    dropped: list[str] = field(default_factory=list)   # pinned and not kept quoted and cited: reject the fold
    released: list[str] = field(default_factory=list)  # no source holds it any more: let it go, flag it
    over_cap: list[str] = field(default_factory=list)  # past PIN_MAX_WORDS: let it go, flag it
    vetoed: list[str] = field(default_factory=list)    # a quote veto names it: let it go
    not_hers: list[str] = field(default_factory=list)  # only records of Orion's hold it: never pinned
    fallback: bool = False  # her verified words were unreadable tonight: every held quote counted as hers

    @property
    def ok(self) -> bool:
        return not self.dropped


def _hers(src: PinSource, quote: str) -> bool:
    return any(_holds(w, quote) for w in getattr(src, "juniper_words", ()) or ())


def pins_for(previous: str | None, sources: Iterable[PinSource], vetoes: Sequence[Veto] = ()) -> PinCheck:
    """Which quotes of the previous version are pinned for the next fold. A quote is pinned while a
    record the fold can cite still holds it as Juniper's own words, unless a quote veto names that
    span. A veto of the surrounding claim does not unpin it (spec amendment 2026-11-18). A correction
    unpins it the way it removes any claim: the corrected record is superseded, leaves the sources, and
    the quote is released."""
    out = PinCheck()
    srcs = [s for s in sources if s.text]
    quote_vetoes = [v.quote for v in vetoes if v.quote]
    words = 0
    for quote in pinned_quotes(previous or ""):
        size = len(_norm(quote).split())
        # A pinned quote that holds a vetoed quote is released too: keeping it would keep the vetoed words.
        if any(_holds(quote, q) for q in quote_vetoes):
            out.vetoed.append(quote)
        elif not any(_holds(s.text, quote) for s in srcs):
            # Her verified words are always inside their record's text, and check_page refuses a quote its
            # cited record does not hold (unsupported_quote), so "no text holds it" is "no record can back it".
            out.released.append(quote)
        elif not any(_hers(s, quote) for s in srcs):
            out.not_hers.append(quote)
        elif words + size > PIN_MAX_WORDS:
            out.over_cap.append(quote)
        else:
            out.pinned.append(quote)
            words += size
    return out


def kept_quoted(quote: str, new: str, sources: Iterable[PinSource]) -> bool:
    """Is ``quote`` on the new page inside quotation marks, in a sentence that cites a record holding
    it as Juniper's words? (``new``: the stored page, real refs in its cites.)"""
    hers = {s.ref for s in sources if _hers(s, quote)}
    for sentence in page_sentences(new):
        if not hers & set(sentence.refs):
            continue
        if any(_holds(span, quote) for span in quoted_spans(sentence.text)):
            return True
    return False


def pin_check(previous: str | None, new: str, sources: Iterable[PinSource], vetoes: Sequence[Veto] = ()) -> PinCheck:
    """``pins_for`` plus the verdict: a pinned quote the new page does not keep quoted and cited
    (``kept_quoted``) is dropped (reject)."""
    srcs = list(sources)
    out = pins_for(previous, srcs, vetoes)
    out.dropped = [q for q in out.pinned if not kept_quoted(q, new, srcs)]
    return out


def pin_retry_note(dropped: int) -> str:
    """The retry line after a pin rejection. The quotes themselves are already in the prompt
    (``pin_note``), so this names only the count: no quote text in errors, logs or health."""
    return (f"Your last page was thrown away because it dropped {dropped} of Juniper's pinned quotes. Keep "
            "every pinned quote listed above word for word.")


def pin_note(pins: PinCheck, *, fallback: bool = False) -> str | None:
    """The prompt line that tells the model which quotes it must keep. ``fallback``: tonight's read of
    her verified words failed, so the pin holds every quote a source holds; the line then does not
    claim the quotes are hers (some may be my own wording)."""
    if not pins.pinned:
        return None
    quoted = "; ".join(f'"{q}"' for q in pins.pinned)
    head = ("These quotes on my current page are pinned tonight. Whose words they are could not be checked "
            "tonight, so do not say who said them unless the cited record does. "
            if fallback else "Juniper's own words on my current page are pinned. ")
    return (f"{head}Keep each of these word for word, inside "
            f"double quotation marks, cited to the record that holds it: {quoted}. A page that drops one, or "
            "writes it without the quotation marks, is thrown away.")


# --------------------------------------------------------------------------- vetoes (the second gate)


# Names every sentence of a page is about: they say nothing about which claim it is.
_SUBJECT_NAMES = frozenset({"juniper", "orion"})
# A vetoed claim counts as said again when one new sentence holds this share of its words (outside
# quotes, names left out), and at least VETO_MIN_WORDS of them. Strict enough that a corrected fact
# ("lives in <new town>") is not the vetoed one; rewording past it is possible, and the prompt asks too.
VETO_SHARE = 0.75
VETO_MIN_WORDS = 2


def _outside_quotes(text: str) -> str:
    for span in quoted_spans(text):
        text = text.replace(span, " ")
    return text


def _claim_words(text: str) -> set[str]:
    """Content words of a sentence outside its quotes, names (and "Juniper's") left out: a claim veto
    is about Orion's framing, and Juniper's quoted words stay pinned through it (spec amendment
    2026-11-18)."""
    words = {w[:-2] if w.endswith("'s") else w for w in _content_words(_outside_quotes(text))}
    return words - _SUBJECT_NAMES


def _veto_claim_words(claim: str) -> set[str]:
    """Claim words for a stored veto: strip valid ``[[slug]]`` tokens so dropping a trailing wiki link
    on the next fold cannot dilute the denominator and bypass a claim veto (fall back to unstripped
    when stripping leaves fewer than ``VETO_MIN_WORDS``)."""
    stripped = _claim_words(strip_wiki_links(claim))
    return stripped if len(stripped) >= VETO_MIN_WORDS else _claim_words(claim)


def veto_gates(v: Veto) -> bool:
    """Can the fold check this veto? A claim veto on a sentence that is almost only Juniper's quote
    (fewer than VETO_MIN_WORDS words of framing) cannot: her quote stays pinned, so a gate on it would
    reject every fold. It is still in the prompt; removing her words is what a quote veto is for."""
    if v.quote:
        # Only a pinnable quote gates (the Hub refuses shorter ones); a 1-2 word "quote" would be ordinary words.
        return len(_norm(v.quote).split()) >= PIN_MIN_WORDS
    if not _norm(v.claim):
        return False   # an empty claim would match every quote-only sentence
    pinnable = [q for q in quoted_spans(v.claim) if len(_norm(q).split()) >= PIN_MIN_WORDS]
    return not (pinnable and len(_veto_claim_words(v.claim)) < VETO_MIN_WORDS)


@dataclass
class VetoCheck:
    claims: list[int] = field(default_factory=list)   # indexes into vetoes: a vetoed claim came back
    quotes: list[int] = field(default_factory=list)   # a vetoed quote came back

    @property
    def ok(self) -> bool:
        return not self.claims and not self.quotes


def veto_check(new: str, vetoes: Sequence[Veto], *, review: bool = False) -> VetoCheck:
    """Does the new page say a vetoed claim again, or hold a vetoed quote? A veto attaches to the
    claim, not to one record, so a claim cannot come back through another record that says the same.

    The rule: one sentence holds VETO_SHARE of the claim's words outside quotes (names left out) and at
    least VETO_MIN_WORDS of them, whatever it cites; a claim with fewer words matches only the same
    sentence. ``review`` (the Hub's review check, never the fold): a claim veto that does not gate the
    fold (``veto_gates``) still matches the same whole sentence, word for word."""
    out = VetoCheck()
    parsed = page_sentences(new)
    sentences = [_claim_words(s.text) for s in parsed]
    bare = [_norm(_outside_quotes(s.text)) for s in parsed]
    bare_stripped = [_norm(_outside_quotes(strip_wiki_links(s.text))) for s in parsed]
    whole = {_norm(s.text) for s in parsed}
    for i, v in enumerate(vetoes):
        if v.quote:
            # Only her words shown as a quote: the same words in Orion's own unquoted prose are not her quote
            # (Orion's #4112 review, round 2: a 3-word quote veto refused ordinary sentences).
            if veto_gates(v) and quoted_on(new, v.quote):
                out.quotes.append(i)
            continue
        if not veto_gates(v):
            if review and _norm(v.claim) and _norm(v.claim) in whole:
                out.claims.append(i)
            continue
        words = _veto_claim_words(v.claim)
        if len(words) < VETO_MIN_WORDS:
            # Too short to match by words ("She is kind."): only the same sentence counts.
            target = _norm(_outside_quotes(v.claim))
            target_stripped = _norm(_outside_quotes(strip_wiki_links(v.claim)))
            if target in bare or (target_stripped and target_stripped in bare_stripped):
                out.claims.append(i)
            continue
        if any(len(words & s) >= VETO_MIN_WORDS and len(words & s) / len(words) >= VETO_SHARE for s in sentences):
            out.claims.append(i)
    return out


def drop_vetoed(content: str, vetoes: Sequence[Veto]) -> tuple[str, int]:
    """The veto fallback (#4157): ``content`` (a stored page) without the sentences that say a vetoed
    claim or hold a vetoed quote, by the same rule as the gate (``veto_check``). Every other sentence
    stays word for word with its cites. Deterministic, no model. Returns (new content, sentences dropped).
    A cite written after a dropped sentence's period ("... . [ref] Next") goes with it."""
    return drop_sentences(content, lambda piece: not veto_check(piece, vetoes).ok)


def drop_removed(current: CurrentPage | None, gone: Collection[str]) -> tuple[CurrentPage | None, int]:
    """The stored page as the fold prompt should see it once records it cites were removed (issue #5328),
    and how many sentences were left out. A sentence citing any ref in ``gone`` goes, whole: handed back
    as "my current page", the model copies the claim and cites live records that do not say it. What the
    live records still support is written again from them. None when no sentence is left.

    Cites are read as ``page_sentences`` reads them, so one written after the period counts for the
    sentence before it."""
    if current is None or not gone:
        return current, 0
    refused = {_norm(s.text) for s in page_sentences(current.content) if set(s.refs) & set(gone)}
    content, dropped = drop_sentences(
        current.content, lambda piece: _norm(_clean(_STORED_CITE.sub("", piece))) in refused)
    if not dropped:
        return current, 0
    return (replace(current, content=content) if content.strip() else None), dropped


def drop_sentences(content: str, refuse: Callable[[str], bool]) -> tuple[str, int]:
    """``content`` (a stored page) without the sentences ``refuse`` says yes to. ``refuse`` sees one
    sentence with its stored cites. Every other sentence stays word for word with its cites.
    Returns (new content, sentences dropped). Shared by the veto fallback, the removed-fact drop
    (``drop_removed``) and the name-alias drop (issue #4428: a stored sentence that names one referent
    as two is not handed back to the fold)."""
    out_lines: list[str] = []
    dropped = 0
    for line in (content or "").splitlines():
        if not line.strip():
            out_lines.append(line)
            continue
        kept: list[str] = []
        last_dropped = False
        for piece in split_sentences(line):
            lead = _LEADING_CITES.match(piece)
            # A cite at the start of a piece belongs to the sentence before it on this line, as in
            # page_sentences; one that opens the line stays with its own sentence.
            if lead and (kept or last_dropped):
                if not last_dropped:
                    kept[-1] = kept[-1] + " " + lead.group(0).strip()
                piece = piece[lead.end():].strip()
            if not _norm(_clean(_STORED_CITE.sub("", piece))):
                if piece and kept and not last_dropped:   # a bare trailing cite: it belongs to the sentence before
                    kept[-1] = kept[-1] + " " + piece
                continue
            if refuse(piece):
                dropped += 1
                last_dropped = True
                continue
            kept.append(piece)
            last_dropped = False
        if kept:
            out_lines.append(" ".join(kept))
    return "\n".join(out_lines).strip(), dropped


def veto_note(vetoes: Sequence[Veto]) -> str | None:
    """The prompt lines that tell the model what Juniper vetoed. The same claim or quote vetoed on several
    versions is one line: vetoes stack per version, the prompt must not."""
    claims = list({_norm(v.claim): v.claim for v in vetoes if v.claim and not v.quote}.values())
    quotes = list({_norm(v.quote): v.quote for v in vetoes if v.quote}.values())
    lines: list[str] = []
    if claims:
        lines.append("Juniper vetoed these claims on my page. Do not say them again, in any words, even if a "
                     'record says them. Her own quoted words (shown as "...") may stay, said another way:')
        for c in claims:
            for span in quoted_spans(c):
                c = c.replace(span, "...")
            lines.append(f"- {c}")
    if quotes:
        lines.append("Juniper vetoed these quotes of her words. Leave them out: " + "; ".join(f'"{q}"' for q in quotes))
    return "\n".join(lines) or None


def veto_retry_note(returned: int) -> str:
    return (f"Your last page was thrown away because it said {returned} thing(s) Juniper vetoed. Leave out every "
            "vetoed claim and quote listed above.")


# --------------------------------------------------------------------------- flags


@dataclass
class Comparison:
    """The new version measured against one earlier version."""

    role: str                  # previous | fixed_anchor | rolling_anchor
    version: int
    chars_before: int
    chars_after: int
    similarity: float
    cites_dropped: list[str] = field(default_factory=list)
    cites_dropped_uncorrected: list[str] = field(default_factory=list)
    cites_recited: list[str] = field(default_factory=list)       # dropped, but its sentence stayed word for word
    cites_left_sources: list[str] = field(default_factory=list)  # dropped, record no longer offered to the fold
    claims_missing: list[dict[str, Any]] = field(default_factory=list)      # unexplained
    claims_explained: list[dict[str, Any]] = field(default_factory=list)

    @property
    def change_pct(self) -> float:
        if not self.chars_before:
            return 0.0
        return round(100.0 * (self.chars_after - self.chars_before) / self.chars_before, 1)

    def as_dict(self) -> dict[str, Any]:
        return {"role": self.role, "version": self.version, "chars_before": self.chars_before,
                "chars_after": self.chars_after, "change_pct": self.change_pct,
                "similarity": round(self.similarity, 3), "cites_dropped": list(self.cites_dropped),
                "cites_dropped_uncorrected": list(self.cites_dropped_uncorrected),
                "cites_recited": list(self.cites_recited), "cites_left_sources": list(self.cites_left_sources),
                "claims_missing": list(self.claims_missing), "claims_explained": list(self.claims_explained)}


@dataclass
class GuardReport:
    concept_id: str
    version: int
    flags: list[str] = field(default_factory=list)
    previous: Comparison | None = None
    fixed_anchor: Comparison | None = None
    fixed_anchor_kind: str | None = None
    rolling_anchor: Comparison | None = None
    shrink_run: int = 0
    shrink_reasons: list[str] = field(default_factory=list)
    corrections: list[dict[str, Any]] = field(default_factory=list)
    pins: PinCheck | None = None
    # Juniper set the anchor (a review) after the previous version was folded: this is the first fold
    # measured against it, so its anchor comparisons can include changes older than tonight.
    anchor_moved: bool = False
    # The version was not folded by the model: the veto fallback dropped this many vetoed sentences from
    # the live page after every try on the veto's night was refused (``drop_vetoed``).
    veto_fallback: int = 0
    # The same fallback also left out this many sentences citing a removed person fact (``drop_removed``).
    veto_fallback_removed_facts: int = 0
    # Valid [[slug]] wiki links on this version (distinct slugs + total occurrences; counts only,
    # persisted in memory_page_fold_guard.detail).
    wiki_links: int = 0
    wiki_link_occurrences: int = 0

    def detail(self) -> dict[str, Any]:
        """What the guard row stores (refs and sentence indexes, never page text)."""
        return {
            "guard_version": GUARD_VERSION,
            "wiki_links": self.wiki_links,
            "wiki_link_occurrences": self.wiki_link_occurrences,
            "previous": self.previous.as_dict() if self.previous else None,
            "fixed_anchor": self.fixed_anchor.as_dict() if self.fixed_anchor else None,
            "fixed_anchor_kind": self.fixed_anchor_kind,
            "anchor_moved": self.anchor_moved,
            "veto_fallback": self.veto_fallback,
            "veto_fallback_removed_facts": self.veto_fallback_removed_facts,
            "rolling_anchor": self.rolling_anchor.as_dict() if self.rolling_anchor else None,
            "shrink_run": self.shrink_run,
            "shrink_reasons": list(self.shrink_reasons),
            "corrections": list(self.corrections),
            "pins": ({"pinned": len(self.pins.pinned), "released": len(self.pins.released),
                      "over_cap": len(self.pins.over_cap), "vetoed": len(self.pins.vetoed),
                      "not_hers": len(self.pins.not_hers), "fallback": bool(self.pins.fallback)}
                     if self.pins else None),
        }

    def summary(self) -> dict[str, Any]:
        """Counts only: what logs and health show."""
        def _c(c: Comparison | None) -> dict[str, Any] | None:
            return None if c is None else {
                "version": c.version, "change_pct": c.change_pct, "similarity": round(c.similarity, 3),
                "cites_lost": len(c.cites_dropped_uncorrected), "cites_recited": len(c.cites_recited),
                "claims_missing": len(c.claims_missing)}
        return {"version": self.version, "flags": list(self.flags), "wiki_links": self.wiki_links,
                "wiki_link_occurrences": self.wiki_link_occurrences,
                "previous": _c(self.previous),
                "fixed_anchor": _c(self.fixed_anchor), "fixed_anchor_kind": self.fixed_anchor_kind,
                "anchor_moved": self.anchor_moved, "rolling_anchor": _c(self.rolling_anchor), "shrink_run": self.shrink_run}


def _vetoes_by(vetoes: Sequence[Veto], at: datetime) -> list[Veto]:
    return [v for v in vetoes if _aware(v.created_at) <= _aware(at)]


def corrections_between(refs: Iterable[str], records: Mapping[str, RecordState], vetoes: Sequence[Veto],
                        start: datetime, end: datetime) -> list[dict[str, Any]]:
    """What corrected the page in (start, end]: a cited record that stopped being servable, a cited
    record that is itself a correction (it supersedes another record, or its text says "corrected" /
    "correction": GUARD_CORRECTION_RE), or a veto."""
    start, end = _aware(start), _aware(end)
    out: list[dict[str, Any]] = []
    for ref in dict.fromkeys(refs):
        rec = records.get(ref)
        if rec is None:
            continue
        gone = _aware(rec.gone_at)
        if gone is not None and start < gone <= end:
            out.append({"kind": "record_gone", "ref": ref})
        made = _aware(rec.created_at)
        if made is not None and start < made <= end and (rec.corrects or GUARD_CORRECTION_RE.search(rec.text or "")):
            out.append({"kind": "correction", "ref": ref})
    for v in vetoes:
        if start < _aware(v.created_at) <= end:
            out.append({"kind": "veto", "refs": list(v.refs), "quote": bool(v.quote)})
    return out


def compare(role: str, before: PageVersion, after: PageVersion, records: Mapping[str, RecordState],
            vetoes: Sequence[Veto] = (), source_refs: Collection[str] | None = None,
            between: Sequence[PageVersion] = (), judged_at: datetime | None = None) -> Comparison:
    """``source_refs``: the refs the fold was offered (live fold only). A dropped record outside them
    left the page's sources (a rolling window, a cap): the fold could not have kept it.
    ``between``: the versions after ``before`` and before ``after``, oldest first. A removed person fact
    excuses a lost sentence only if the last version that said the claim still cited one.
    ``judged_at``: when the records were read, if later than ``after`` (``guard_report``)."""
    at = _aware(judged_at or after.created_at)
    active = _vetoes_by(vetoes, at)
    vetoed_refs = {r for v in active for r in v.refs}
    vetoed_claims = {_norm(v.claim) for v in active if v.claim}
    new_refs = set(page_refs(after.content))
    dropped = [r for r in page_refs(before.content) if r not in new_refs]

    def servable(ref: str) -> bool:
        # No entry = a kind the guard cannot look up (see RecordState); a deleted row of a looked-up
        # kind has an entry, gone since EPOCH.
        rec = records.get(ref)
        return True if rec is None else rec.servable_at(at)

    def offered(ref: str) -> bool:
        return source_refs is None or ref in source_refs

    def cites_removed_fact(sentence: PageSentence) -> bool:
        return any((r.startswith(f"{PERSON_FACT_KIND}:") and not servable(r)) or (r in records and records[r].taken_back)
                   for r in sentence.refs)

    later = [page_sentences(v.content) for v in reversed(between)]   # newest first

    def left_with_removed_fact(sentence: PageSentence) -> bool:
        # The fold drops such a sentence whole, live co-cites and all (``drop_removed``). If the last later
        # version that said the claim did so on a live record and no removed fact, losing it is a loss.
        if not cites_removed_fact(sentence):
            return False
        for sentences in later:
            holders = [s for s in sentences if carried(sentence, [s])]
            if holders:
                # Only the closest match says the claim: a neighbour on the same cite passes ``carried`` too.
                def closeness(s: PageSentence) -> tuple[bool, float]:
                    return _norm(s.text) == _norm(sentence.text), _word_share(sentence, s)

                best = max(closeness(s) for s in holders)
                return all(cites_removed_fact(s) or (s.refs and not any(servable(r) for r in s.refs))
                           for s in holders if closeness(s) == best)
        return True

    new_sentences = page_sentences(after.content)
    kept_words = {_norm(s.text) for s in new_sentences if s.refs}
    old_sentences = page_sentences(before.content)
    uncorrected, recited, left = [], [], []
    for ref in dropped:
        if not servable(ref) or ref in vetoed_refs:
            continue
        reworded = [s for s in old_sentences if ref in s.refs and _norm(s.text) not in kept_words]
        if not offered(ref):
            left.append(ref)
        elif not reworded:
            recited.append(ref)
        elif not all(left_with_removed_fact(s) for s in reworded):
            uncorrected.append(ref)
    missing: list[dict[str, Any]] = []
    explained: list[dict[str, Any]] = []
    for i, sentence in enumerate(old_sentences):
        if not sentence.refs or carried(sentence, new_sentences):
            continue
        entry = {"index": i, "refs": list(sentence.refs)}
        reasons = set()
        if any(r in vetoed_refs for r in sentence.refs) or _norm(sentence.text) in vetoed_claims:
            reasons.add("veto")
        if left_with_removed_fact(sentence) or all(not servable(r) for r in sentence.refs):
            reasons.add("record_gone")
        elif all(not servable(r) or not offered(r) for r in sentence.refs):
            reasons.add("left_sources")
        if reasons:
            explained.append({**entry, "why": sorted(reasons)})
        else:
            missing.append(entry)
    return Comparison(role=role, version=before.version, chars_before=before.chars, chars_after=after.chars,
                      similarity=similarity(before.content, after.content), cites_dropped=dropped,
                      cites_dropped_uncorrected=uncorrected, cites_recited=recited, cites_left_sources=left,
                      claims_missing=missing, claims_explained=explained)


def anchor_version(versions: Iterable[int], reviewed_version: int | None) -> tuple[int | None, str | None]:
    """THE fixed-anchor rule, shared by the guard (``fixed_anchor``) and the Hub page view
    (``page_view.fixed_anchor_version``): the newest review's version if the fold wrote it, else the
    first version the fold wrote. Only the newest review counts (guard_sql.REVIEWED_SQL)."""
    have = sorted(set(versions))
    if not have:
        return None, None
    if reviewed_version is not None and reviewed_version in have:
        return reviewed_version, ANCHOR_REVIEWED
    return have[0], ANCHOR_FIRST


def fixed_anchor(history: Sequence[PageVersion], reviewed_version: int | None) -> tuple[PageVersion | None, str | None]:
    """The last version Juniper reviewed, else the first version (``anchor_version``)."""
    version, kind = anchor_version((v.version for v in history), reviewed_version)
    if version is None:
        return None, None
    return next(v for v in history if v.version == version), kind


def rolling_anchor(history: Sequence[PageVersion], at: datetime, days: int = ROLLING_DAYS) -> PageVersion | None:
    """The oldest earlier version written in the last ``days`` days; the previous one if none is."""
    if not history:
        return None
    since = _aware(at) - timedelta(days=days)
    inside = [v for v in history if _aware(v.created_at) >= since]
    return inside[0] if inside else history[-1]


def guard_report(concept_id: str, new: PageVersion, history: Sequence[PageVersion], *,
                 reviewed_version: int | None = None, records: Mapping[str, RecordState] | None = None,
                 vetoes: Sequence[Veto] = (), pins: PinCheck | None = None,
                 source_refs: Collection[str] | None = None, rolling_window: bool = False,
                 reviewed_at: datetime | None = None,
                 previous_reviewed_version: int | None = None,
                 judged_at: datetime | None = None) -> GuardReport:
    """Flags for ``new`` against the earlier versions ``history`` (any order; only versions below
    ``new.version`` count). ``rolling_window``: the page's sources are a time window, so a quote
    released with its aged-out record does not raise FLAG_QUOTE_RELEASED (over-cap still does).
    ``reviewed_at``: when the newest review was written. A review after the previous version means the
    anchor moved since the last fold (``anchor_moved``): the flags still fire, and the row says so.
    ``previous_reviewed_version``: the newest review written before the previous version (the review
    the previous fold used); the anchor moved only if it named another anchor.
    ``judged_at``: when ``records`` were read (live fold). A record removed while the fold ran is gone,
    though ``new.created_at`` (the start of the tick) is earlier. Default: ``new.created_at``."""
    records = records or {}
    judged_at = judged_at or new.created_at
    past = sorted((v for v in history if v.version < new.version), key=lambda v: v.version)
    rendered_new = render_text(new.content)
    report = GuardReport(
        concept_id=concept_id,
        version=new.version,
        pins=pins,
        wiki_links=len(extract_wiki_links(rendered_new)),
        wiki_link_occurrences=count_wiki_links(rendered_new),
    )
    if pins:
        # Only a quote that actually left the page raises the flag (once, on that fold): an unpinned
        # quote the model kept is still on the page, and next night it is a candidate again.
        left = [q for q in pins.over_cap + ([] if rolling_window else pins.released)
                if not quoted_on(new.content, q)]
        if left:
            report.flags.append(FLAG_QUOTE_RELEASED)
        if any(quoted_on(new.content, q) for q in pins.not_hers):
            report.flags.append(FLAG_QUOTE_NOT_HERS)
    if not past:
        return report
    prev = past[-1]
    anchor, kind = fixed_anchor(past, reviewed_version)
    rolling = rolling_anchor(past, new.created_at)
    report.previous = compare("previous", prev, new, records, vetoes, source_refs, judged_at=judged_at)
    report.fixed_anchor = compare("fixed_anchor", anchor, new, records, vetoes, source_refs,
                                  between=[v for v in past if v.version > anchor.version], judged_at=judged_at)
    report.fixed_anchor_kind = kind
    # The anchor the previous fold measured against (the review in effect then, over the versions before
    # it): a re-review of the same version is not a move.
    was, _ = fixed_anchor(past[:-1], previous_reviewed_version)
    report.anchor_moved = bool(kind == ANCHOR_REVIEWED and reviewed_at is not None
                               and _aware(reviewed_at) > _aware(prev.created_at)
                               and was is not None and was.version != anchor.version)
    report.rolling_anchor = compare("rolling_anchor", rolling, new, records, vetoes, source_refs,
                                    between=[v for v in past if v.version > rolling.version], judged_at=judged_at)

    chain = past + [new]
    run = 0
    for older, newer in zip(reversed(chain[:-1]), reversed(chain[1:])):
        if newer.chars < older.chars:
            run += 1
        else:
            break
    report.shrink_run = run

    def refs_since(start: PageVersion) -> list[str]:
        return [r for v in chain if v.version >= start.version for r in page_refs(v.content)]

    def note(fixes: list[dict[str, Any]]) -> None:
        for f in fixes:
            if f not in report.corrections:
                report.corrections.append(f)

    if run >= SHRINK_RUN:
        start = chain[-1 - run]
        fixes = corrections_between(refs_since(start), records, vetoes, start.created_at, judged_at)
        note(fixes)
        if not fixes:
            report.shrink_reasons.append(f"{run}_folds_shorter")
    if anchor.chars and (anchor.chars - new.chars) / anchor.chars >= SHRINK_VS_ANCHOR:
        fixes = corrections_between(refs_since(anchor), records, vetoes, anchor.created_at, judged_at)
        note(fixes)
        if not fixes:
            report.shrink_reasons.append("shorter_than_anchor")
    if report.shrink_reasons:
        report.flags.append(FLAG_STEADY_SHRINK)
    if report.previous.cites_dropped_uncorrected or report.fixed_anchor.cites_dropped_uncorrected:
        report.flags.append(FLAG_CITE_LOSS)
    if report.fixed_anchor.claims_missing:
        report.flags.append(FLAG_CLAIMS_MISSING)
    if 1.0 - report.previous.similarity > LARGE_REWRITE_SHARE:
        report.flags.append(FLAG_LARGE_REWRITE)
    report.flags = [f for f in FLAGS if f in report.flags]
    return report
