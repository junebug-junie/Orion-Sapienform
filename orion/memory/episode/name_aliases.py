"""Former name -> current name, read from the memory records (cognition-walls Epic 2 close-out + Epic 1b).

One referent, two names. The records say so in one shape: a supersede successor (relation
``update``) restates the old row with the old name replaced by ``<current> (formerly <former>)``
(``orion/memory/episode/rename_alias.py`` writes it; any later rename pass that keeps that format
is read the same way). Nothing here names a dog or a person: every pair comes from a row.

What this module does, in order:

1. ``ALIAS_PAIRS_SQL`` reads each active successor next to the row it retired, with who minted it: the
   operator rename pass, or a rename Juniper stated in chat (issue #4705, see ``MINTED_BY_*`` and
   ``minted_pairs``: her cited message must say both names).
2. ``aliases_from_rows`` diffs the two statements. The old row said ``<former>`` where the new
   row says ``<current> (formerly <former>)``, so the words that replaced ``<former>`` are the
   current name. A pair that does not diff that way gives nothing (no guess).
3. ``page_referent_errors`` is the fold-output check (issue #4428). In one page sentence it
   counts how many times the referent is named: each current name is one mention (a former name
   attached to it, "[dog] (formerly [old name])" or "[dog], formerly [old name]", is the same
   mention), and each former name standing on its own is another. Two mentions in one sentence is
   one referent written as two (``one_referent_as_two``), with one exception: a sentence that
   relates a marked former name to the current name ("the dog formerly named X has been renamed
   Y") passes when it cites a record that itself relates the two (the rename record). A former
   name with no marker at all is a dead name spoken as living (``former_name_as_living``),
   always refused: the page writes "Y (formerly X)" instead.
4. ``drop_split_referent_sentences`` removes those sentences from the stored page before it is
   handed back to the fold as "my current page", so the stale sentence is not copied again.
5. ``rewrite_living_former_names`` is the generation-side rewrite (Epic 1b): a former name that
   a reply speaks as a living name becomes the current name. A former name with a former / past
   marker right before it ("was named", "formerly"), inside a double-quoted span, or in a sentence
   that also says the current name (the reply is relating the two names) is left alone.

The marker words are English grammar (tense and "formerly"), not a list of topics or feelings.
Pure functions plus one cached read (``load_aliases``).
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence

from orion.schemas.said import words_are_junipers_sql

logger = logging.getLogger(__name__)

# Who may mint a pair (issue #4705, Juniper delegated the choice; PR #4671 Orion r1 q2 before it). Two ways:
#
# 1. "operator": a reviewed operator rename pass. Its successors carry prompt_version 'rename_alias.<n>'
#    (orion/memory/episode/rename_alias.py CHECK_VERSION).
# 2. "juniper_chat": a rename Juniper states herself in chat. The successor cites her chat message
#    (episode_memory_evidence source_kind 'chat_prompt', verified: the quote was found in her prompt), and
#    that message, read whole from chat_history_log, says BOTH the former name and the current name. The
#    turn id (chat_history_log.correlation_id, what evidence source_id holds) is kept with the pair as the
#    evidence (minted_pairs).
#
# A "(formerly X)" that Orion or the distiller writes on its own is not a rule: no cited message of hers
# says both names. No rename phrase list: the check is her own words holding the two names the records
# already diff out of the successor.
#
# Revoking a pair: retire its successor row (status leaves 'active', or undo the supersede link). Every
# reader loads pairs fresh (the governor caches CACHE_TTL_SEC), so the pair is gone on the next read.
MINTED_BY_PREFIX = "rename_alias."
MINTED_BY_OPERATOR = "operator"
MINTED_BY_JUNIPER_CHAT = "juniper_chat"
# Her messages a successor cites: a verified chat_prompt quote (supersede.py LIVE_ROWS_SQL juniper_quoted),
# on a turn she typed in Hub. Same source list as the Hub's "Juniper spoke" read
# (services/orion-hub/scripts/endogenous_outreach.py _JUNIPER_CHAT_SOURCES): a NULL source is dream-cycle or
# Collapse Mirror automation, and collapse_mirror_reply carries a mirror document, not her talking now.
# The governor reads this as orion_readonly, which needs
# scripts/sql/2026-12-09_grant_orion_readonly_episode_memory_evidence.sql.
# A row with client_meta.room_claude is her side exchange with Claude, never memory (orion-sql-writer
# worker.py _memory_turn_initiator); excluded too, though every such row is NULL-source today.
JUNIPER_CHAT_SOURCES = ("hub_orion", "hub_ws", "hub_http")
# The successor speaks for her or for both of them. An orion_thought successor is Orion's own words.
JUNIPER_VOICES = ("juniper_said", "worked_out_together")
_CITED_JUNIPER_TURNS = (
    "FROM episode_memory_evidence e JOIN chat_history_log c ON c.correlation_id = e.source_id "
    "WHERE e.memory_id = n.memory_id AND e.source_kind = 'chat_prompt' AND e.verified "
    f"AND c.source IN ({', '.join(repr(s) for s in JUNIPER_CHAT_SOURCES)}) "
    "AND coalesce(c.client_meta->>'room_claude', '') = '' "
    f"AND {words_are_junipers_sql('c')}"
)
_JUNIPER_TURNS_SQL = (
    "(SELECT coalesce(json_agg(json_build_object('turn_id', c.correlation_id, 'text', c.prompt) "
    f"ORDER BY c.created_at, c.id), '[]'::json) {_CITED_JUNIPER_TURNS})"
)
# Active successors next to the row they retired by an update, plus every active person's name (a
# former name that is also a person's name is never a rule: "[old name]" the dog must not rewrite a man
# named [old name] at the door). An animal's own card (role 'animal') is not a person's name: it must not
# switch off the rule about its own former name. '%%' is a literal wildcard pair: safe whether or not the driver formats.
# Somebody Orion opened (status 'met') has the name they told in said_name, read through jsonb so a database without that column still
# answers. They picked it, so it is a column of its own and counts only whole: one word of it must not switch off a rule.
_PERSON_NAMES_SQL = (
    "(SELECT array_agg(p.display_name) FROM person p "
    "WHERE p.status = 'active' AND p.merged_into IS NULL AND p.role <> 'animal') "
    "AS person_names, "
    "(SELECT array_agg(to_jsonb(p) ->> 'said_name') FROM person p "
    "WHERE p.status = 'met' AND btrim(coalesce(to_jsonb(p) ->> 'said_name', '')) <> '') "
    "AS told_names "
)
_SUCCESSOR_FROM_SQL = (
    "FROM episode_memory n JOIN episode_memory o ON o.memory_id = n.supersedes_memory_id "
    "WHERE n.status = 'active' AND o.invalid_reason = 'update' "
    "AND n.statement ILIKE '%%(formerly %%' "
)
ALIAS_PAIRS_SQL = (
    "SELECT n.memory_id::text AS successor_id, n.statement AS new_statement, o.statement AS old_statement, "
    f"CASE WHEN n.prompt_version LIKE '{MINTED_BY_PREFIX}%%' THEN '{MINTED_BY_OPERATOR}' "
    f"ELSE '{MINTED_BY_JUNIPER_CHAT}' END AS minted_by, "
    f"{_JUNIPER_TURNS_SQL} AS juniper_turns, "
    f"{_PERSON_NAMES_SQL}{_SUCCESSOR_FROM_SQL}"
    f"AND (n.prompt_version LIKE '{MINTED_BY_PREFIX}%%' "
    f"OR (n.voice IN ({', '.join(repr(v) for v in JUNIPER_VOICES)}) AND EXISTS (SELECT 1 {_CITED_JUNIPER_TURNS})))"
)
# The operator pairs alone. The governor falls back to this when its role cannot read
# episode_memory_evidence (the grant not applied yet), so a missing grant costs the chat pairs only.
OPERATOR_ALIAS_PAIRS_SQL = (
    "SELECT n.memory_id::text AS successor_id, n.statement AS new_statement, o.statement AS old_statement, "
    f"'{MINTED_BY_OPERATOR}' AS minted_by, '[]'::json AS juniper_turns, "
    f"{_PERSON_NAMES_SQL}{_SUCCESSOR_FROM_SQL}"
    f"AND n.prompt_version LIKE '{MINTED_BY_PREFIX}%%'"
)

# A name is at most this many words. Longer diffs are an edit of the event, not a rename.
MAX_NAME_WORDS = 5

_FORMERLY_PAREN = re.compile(r"\s*\(formerly ([^)]+)\)", re.IGNORECASE)
# Grammar that marks a name as former or past: "(formerly X)", "formerly named X", "was named X",
# "originally X", "the name X". Checked on the words right before the name.
_PAST_MARKER = re.compile(
    r"(?:\b(?:formerly|originally|previously|once|was|were|used to be|renamed(?: from)?)"
    r"(?:\s+(?:named|called|known as))?|\bthe name)\s*[\"“']?\s*$",
    re.IGNORECASE,
)
# How far back a marker is looked for: a marker sits right before the name. Bounded so a long reply
# stays linear (a whole-prefix rescan per mention was quadratic).
_MARKER_WINDOW = 40


def _marked(text: str, at: int) -> bool:
    return _PAST_MARKER.search(text[max(0, at - _MARKER_WINDOW):at]) is not None


# A former name attached to the current name right before it: "[dog] (formerly X)", "[dog], formerly X".
_ATTACH_GAP = re.compile(r"^\s*(?:\(|,)?\s*formerly(?:\s+(?:named|called|known as))?\s*$", re.IGNORECASE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class NameAlias:
    current: str
    former: str

    def as_dict(self) -> dict[str, str]:
        return {"current": self.current, "former": self.former}


def _norm_ws(text: Any) -> str:
    return " ".join(str(text or "").split())


def alias_from_pair(new_statement: str, old_statement: str) -> list[NameAlias]:
    """The renames one successor records against the row it retired. [] when it does not diff as a rename."""
    new, old = _norm_ws(new_statement), _norm_ws(old_statement)
    out: list[NameAlias] = []
    for match in _FORMERLY_PAREN.finditer(new):
        former = _norm_ws(match.group(1))
        stripped = new[:match.start()] + new[match.end():]
        # Longest common prefix / suffix, snapped to word edges, so "Pip" vs "Pippa" does not split a word.
        p = 0
        while p < min(len(stripped), len(old)) and stripped[p] == old[p]:
            p += 1
        while p > 0 and not (stripped[p - 1].isspace() or not stripped[p - 1].isalnum()):
            p -= 1
        s = 0
        while (s < min(len(stripped), len(old)) - p and stripped[len(stripped) - 1 - s] == old[len(old) - 1 - s]):
            s += 1
        while s > 0 and not (stripped[len(stripped) - s].isspace() or not stripped[len(stripped) - s].isalnum()):
            s -= 1
        end = len(stripped) - s
        # The diff must end where the "(formerly ...)" paren stood: anything after it is an edit of the
        # event, not the name ("took X (formerly Y) and Bob out" must not make "X and Bob" a name).
        if end < match.start() or stripped[match.start():end].strip(" ,;"):
            continue
        current = stripped[p:end].strip(" ,;")
        replaced = old[p:len(old) - s].strip(" ,;")
        if not current or replaced.lower() != former.lower():
            continue
        # A name has a capitalized word ("el Rex"); "the dog (formerly Pip)" names nothing.
        if not any(w[:1].isupper() for w in current.split()):
            continue
        if len(current.split()) > MAX_NAME_WORDS or len(former.split()) > MAX_NAME_WORDS:
            continue
        if current.lower() == former.lower():
            continue
        alias = NameAlias(current=current, former=former)
        if alias not in out:
            out.append(alias)
    return out


def _person_words(rows: Sequence[Mapping[str, Any]]) -> set[str]:
    words: set[str] = set()
    for row in rows:
        for name in row.get("person_names") or ():
            words.update(w.lower() for w in re.findall(r"[^\W\d_]+", str(name or "")))
    return words


def _told_names(rows: Sequence[Mapping[str, Any]]) -> set[str]:
    return {_norm_ws(name).lower() for row in rows for name in row.get("told_names") or () if name}


def _is_a_persons(former: str, words: set[str], told: set[str]) -> bool:
    """It shares a word with the name of somebody on record, or it is the whole name somebody told Orion."""
    return _norm_ws(former).lower() in told or any(w.lower() in words for w in re.findall(r"[^\W\d_]+", former))


def _turns(value: Any) -> list[dict[str, str]]:
    """juniper_turns as a list of {"turn_id", "text"}. Drivers hand json back parsed or as a string."""
    if isinstance(value, (str, bytes)):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    out = []
    for t in value or ():
        if isinstance(t, Mapping) and t.get("turn_id") and t.get("text"):
            out.append({"turn_id": str(t["turn_id"]), "text": str(t["text"])})
    return out


def _plain_quotes(text: str) -> str:
    """Curly apostrophes as straight ones, so a phone-typed "O'Neil" with a curly mark matches the record's."""
    return str(text or "").replace(chr(0x2019), "'").replace(chr(0x2018), "'")


def juniper_turn_naming(alias: NameAlias, turns: Sequence[Mapping[str, str]]) -> Optional[str]:
    """The first cited turn of hers with one sentence that says both the former and the current name, or None.

    Names match the way the rest of this module matches them: the former name case-sensitively and as whole
    words (_former_re: a proper name, so "pip" the word is not "Pip"), the current name by _current_re. One
    sentence, so "Pip chewed a shoe. I bought Biscuit treats." does not back "Biscuit (formerly Pip)".

    Direction (PR #4784, Orion r1 q5): in that sentence she says the former name first ("[old name] =
    [dog]", "we renamed [old name] to [dog]"). The pair's direction comes from which row was retired; her word
    order is a second, independent reading of it, so a successor with the names swapped ("[old name] (formerly
    [dog])") is refused. Word order, not a phrase list. A rename she says current-name-first ("Biscuit,
    who used to be Pip") is refused too: the check fails closed."""
    former_re = _former_re([_plain_quotes(alias.former)])
    current_re = _current_re(_plain_quotes(alias.current))
    for t in turns:
        for sentence in _sentences(_plain_quotes(t["text"])):
            first_former = former_re.search(sentence)
            if first_former and any(c.start() > first_former.start() for c in current_re.finditer(sentence)):
                return t["turn_id"]
    return None


def minted_pairs(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Rows of ALIAS_PAIRS_SQL -> one entry per (successor, pair) it diffs, with who minted it and why it is
    refused, if it is: {"current", "former", "minted_by", "successor_id", "turn_id", "refused"}.

    refused is None for a rule, else one of: "no_juniper_turn_names_both" (a chat successor none of whose
    cited messages from Juniper says both names in one sentence: Orion's or the distiller's own
    "(formerly X)"), "unknown_minter", "person_name" (the former name shares a word with an active
    person's name; aliases_from_rows still uses such a pair to resolve a chain, then drops it).
    A row with no minted_by is an operator row (fixtures and replay files written before issue #4705)."""
    rows = [dict(r) for r in rows]
    people, told = _person_words(rows), _told_names(rows)
    out: list[dict[str, Any]] = []
    for row in rows:
        new, old = row.get("new_statement"), row.get("old_statement")
        if not new or not old:
            continue
        minted_by = str(row.get("minted_by") or MINTED_BY_OPERATOR)
        turns = _turns(row.get("juniper_turns"))
        for alias in alias_from_pair(str(new), str(old)):
            turn_id, refused = None, None
            if minted_by == MINTED_BY_JUNIPER_CHAT:
                turn_id = juniper_turn_naming(alias, turns)
                if turn_id is None:
                    refused = "no_juniper_turn_names_both"
            elif minted_by != MINTED_BY_OPERATOR:
                refused = "unknown_minter"
            if refused is None and _is_a_persons(alias.former, people, told):
                refused = "person_name"
            out.append({"current": alias.current, "former": alias.former, "minted_by": minted_by,
                        "successor_id": str(row.get("successor_id") or ""), "turn_id": turn_id,
                        "refused": refused})
    return out


def aliases_from_rows(rows: Iterable[Mapping[str, Any]]) -> list[NameAlias]:
    """Rows of ALIAS_PAIRS_SQL -> every distinct (current, former) pair. Rows without both statements give none.
    Only entries minted_pairs does not refuse count: an operator pass, or a rename Juniper's own cited
    message states. A pair whose former name shares a word with an active person's name is dropped: the
    rewrite and the page check must never act on a person's name."""
    rows = [dict(r) for r in rows]
    people, told = _person_words(rows), _told_names(rows)
    out: list[NameAlias] = []
    for m in minted_pairs(rows):
        # Who minted it is checked here. The person rule runs after the chain below: a pair whose former
        # name is a person's still links a chain (A -> B, B -> C: A points at C), then is dropped itself.
        if m["refused"] not in (None, "person_name"):
            continue
        alias = NameAlias(current=m["current"], former=m["former"])
        if alias not in out:
            out.append(alias)
    # A chain (A renamed B, later B renamed C): every former points at the last current name, once.
    final = {a.former: a.current for a in out}
    resolved: list[NameAlias] = []
    for a in out:
        current, seen = a.current, {a.former}
        while current in final and current not in seen:
            seen.add(current)
            current = final[current]
        alias = NameAlias(current=current, former=a.former)
        if _is_a_persons(alias.former, people, told):
            logger.warning("name_alias_dropped_person_name current=%s", alias.current)
            continue
        if alias not in resolved and alias.current.lower() != alias.former.lower():
            resolved.append(alias)
    return sorted(resolved, key=lambda a: (a.current.lower(), -len(a.former), a.former))


def _current_re(current: str) -> re.Pattern[str]:
    """The current name, or a capitalized word of it said alone ("Rex" for "el Rex"): both are the
    current name, so "Rex and Pip" is not rewritten into "Rex and el Rex"."""
    heads = [w for w in current.split() if w[:1].isupper() and len(w) >= 3 and w != current]
    # The full name ignores case ("El Rex" at a sentence start). A head word alone is case-sensitive,
    # like a former name: the lowercase word is not the dog.
    full = "".join(f"[{c.lower()}{c.upper()}]" if c.isalpha() else re.escape(c) for c in current)
    alts = "|".join([full, *(re.escape(h) for h in heads)])
    return re.compile(rf"(?<![\w])(?:{alts})(?![\w])")


def _former_re(formers: Sequence[str]) -> re.Pattern[str]:
    # Longest first, so "Pip Starling" is one mention, not "Pip" plus a stray "Starling". Case-sensitive:
    # a former name is a proper name, and an ordinary word that happens to match must not count.
    alts = "|".join(re.escape(f) for f in sorted(set(formers), key=len, reverse=True))
    return re.compile(rf"(?<![\w])(?:{alts})(?![\w])")


def _by_current(aliases: Iterable[NameAlias]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    keys: dict[str, str] = {}
    for a in aliases:
        key = keys.setdefault(a.current.lower(), a.current)
        groups.setdefault(key, [])
        if a.former not in groups[key]:
            groups[key].append(a.former)
    return groups


_PROTECTED = re.compile(
    r"```.*?(?:```|$)"            # code fence (to its end, or the end of the text)
    r"|`[^`\n]*`"                 # inline code
    r"|\S+://\S+"                 # URL
    r"|\"[^\"]*\"|“[^”]*”|‘[^’]*’"  # double and curly quotes: someone's words
    r"|(?<![\w'])'[^'\n]+'(?![\w'])"  # single quotes bounded by non-word characters (not "Pip's")
    r"|\*[^*\n]+\*",               # *...*: the live rename turn quoted her as *[old name] is no more.*
    re.DOTALL,
)


def _quoted_ranges(text: str) -> list[tuple[int, int]]:
    """Spans that hold someone's words, code, or a link: a mention there is not a use, and a rewrite
    there would change her words or break the code."""
    return [(m.start(), m.end()) for m in _PROTECTED.finditer(text)]


def _inside(pos: int, ranges: Sequence[tuple[int, int]]) -> bool:
    return any(a <= pos < b for a, b in ranges)


@dataclass(frozen=True)
class Mentions:
    current: int           # times the current name is said
    attached: int          # former names attached to a current name ("X (formerly Y)")
    marked: int            # former names with a past marker of their own ("was named Y")
    living: int            # former names said as a living name

    @property
    def referents(self) -> int:
        """How many separate mentions the sentence makes. An attached former is the same mention."""
        return self.current + self.marked + self.living


def sentence_mentions(sentence: str, current: str, formers: Sequence[str]) -> Mentions:
    cur_spans = [(m.start(), m.end()) for m in _current_re(current).finditer(sentence)]
    attached = marked = living = 0
    for m in _former_re(formers).finditer(sentence):
        # Attached: the nearest current name ends right before this former, with only a former marker between.
        if any(_ATTACH_GAP.match(sentence[end:m.start()]) for _, end in cur_spans if end <= m.start()):
            attached += 1
        elif _marked(sentence, m.start()):
            marked += 1
        else:
            living += 1
    return Mentions(current=len(cur_spans), attached=attached, marked=marked, living=living)


ONE_REFERENT_AS_TWO = "one_referent_as_two"
FORMER_NAME_AS_LIVING = "former_name_as_living"


def relates_names(text: str, current: str, formers: Sequence[str]) -> bool:
    """True when a record itself says the former and the current name in one breath, as two
    mentions (the rename record: "X and Y are the same dog", "formerly named X has been renamed Y").
    A successor that only writes "Y (formerly X)" is one mention, not a rename record."""
    return sentence_mentions(text, current, formers).referents >= 2


def sentence_referent_errors(sentence: str, aliases: Sequence[NameAlias],
                             cited_texts: Sequence[str] = ()) -> list[str]:
    """Kind-first errors for one page sentence (the kind before the colon; the rest may quote text).
    ``cited_texts``: the records the sentence cites. Empty means no rename record is cited."""
    errors: list[str] = []
    for current, formers in _by_current(aliases).items():
        m = sentence_mentions(sentence, current, formers)
        if m.living:
            errors.append(f"{FORMER_NAME_AS_LIVING}: {current} in: {sentence[:120]}")
        sameness = (m.current == 1 and m.living == 0 and m.marked >= 1
                    and any(relates_names(t, current, formers) for t in cited_texts))
        if m.referents >= 2 and not sameness:
            errors.append(f"{ONE_REFERENT_AS_TWO}: {current} in: {sentence[:120]}")
    return errors


def page_referent_errors(sentences: Iterable[Any], aliases: Sequence[NameAlias]) -> list[str]:
    """The fold-output check: errors for every page sentence that names one referent as two.
    Each item is a sentence, or (sentence, cited record texts)."""
    if not aliases:
        return []
    out: list[str] = []
    for item in sentences:
        sentence, cited = (item, ()) if isinstance(item, str) else (item[0], tuple(item[1]))
        out.extend(sentence_referent_errors(sentence, aliases, cited))
    return out


_ERROR_NAME = re.compile(rf"^(?:{ONE_REFERENT_AS_TWO}|{FORMER_NAME_AS_LIVING}): (.+?) in: ")


def referent_retry_note(errors: Sequence[str], aliases: Sequence[NameAlias]) -> Optional[str]:
    """The line the next fold attempt ends with after this check refused a page, or None."""
    names = sorted({m.group(1) for m in (_ERROR_NAME.match(str(e)) for e in errors) if m})
    if not names:
        return None
    groups = _by_current(aliases)
    forms = []
    for name in names:
        formers = groups.get(name) or next((v for k, v in groups.items() if k.lower() == name.lower()), [])
        if formers:
            forms.append(f"{name} (formerly {max(formers, key=len)})")
    if not forms:
        return None
    return ("Your last page was thrown away because one sentence named the same one as two. "
            f"These are one, by the records: {'; '.join(forms)}. Name each once per sentence, by the "
            "current name; the former name may follow it only as \"(formerly ...)\". Never say there is another one.")


def alias_note(aliases: Sequence[NameAlias]) -> Optional[str]:
    """The fold prompt line that says which names the records hold as one."""
    groups = _by_current(aliases)
    if not groups:
        return None
    forms = [f"{cur} (formerly {', '.join(sorted(formers, key=len, reverse=True))})" for cur, formers in groups.items()]
    return ("These names are one each, by the records (a rename, not a second one): " + "; ".join(forms)
            + ". Use the current name; add \"(formerly ...)\" at most once.")


# A former name right before an auxiliary or being verb is the subject of its sentence ("[old name] is no
# more", "[old name] was the old name"). The predicate may be about the name, not the dog: any change
# ties it to the living dog (PR #4671, Orion r1 q3, r2 b). So that sentence is left as written and counted
# (left["name_subject"]). Closed grammatical class, not a topic list.
_SUBJECT = re.compile(r"^\s+(?:is|was|are|were|has|had|have|will|would|can|could|isn['’]t|wasn['’]t|hasn['’]t)\b",
                      re.IGNORECASE)
_POSSESSIVE = re.compile(r"^['’]s\b")
MAX_SPANS = 10
SPAN_CHARS = 300


@dataclass
class Rewrite:
    text: str
    # {"current", "former", "count", "annotated"}: count is every changed mention; annotated is the part of
    # it that kept the former name and added "(now <current>)".
    hits: list[dict[str, Any]]
    # Sentences as they were and as they became (at most MAX_SPANS, each cut to SPAN_CHARS): the
    # pre-rewrite words stay readable on the run artifact (PR #4671 Orion r1 q6/q7).
    spans: list[dict[str, str]]
    # Former-name mentions left as written, by reason: marked, quoted, beside_current.
    left: dict[str, int]


def rewrite_detail(text: str, aliases: Sequence[NameAlias]) -> Rewrite:
    """A reply's former names spoken as living, given the current name, with what changed and what was left.

    Left as written (counted in ``left`` by reason): a mention inside quotes, code or a link ("quoted"); one
    with a past/former marker right before it ("marked"); any mention in a sentence that also says the
    current name ("beside_current"); and a former name that is the subject of an auxiliary or being verb
    ("name_subject", see ``_SUBJECT``). Otherwise:

    - replaced by the current name: only a multi-word former name used as a possessive ("[old name]'s
      [a private matter]" -> "[dog]'s [a private matter]"). That is the slip the 2026-12-03 replies made (2 of 3).
    - annotated, "<former> (now <current>)": every other use ("I miss [old name]" -> "I miss [old name] (now
      [dog])"). The former name stays, so a sentence about the old name keeps it (Orion r2 a), and a
      one-word given name that may be a person's stays readable (Orion r1 q1). Pairs whose former name is an
      active person's name are never loaded at all (``aliases_from_rows``)."""
    left: dict[str, int] = {}
    if not text or not aliases:
        return Rewrite(text, [], [], left)
    protected = _quoted_ranges(text)
    counts: dict[tuple[str, str], list[int]] = {}
    edits: list[tuple[int, int, str]] = []
    touched: list[tuple[int, int]] = []
    bounds = [0] + [m.end() for m in _SENTENCE_SPLIT.finditer(text)] + [len(text)]
    for start, end in zip(bounds, bounds[1:]):
        sentence = text[start:end]
        changed = False
        for current, formers in _by_current(aliases).items():
            beside = bool(_current_re(current).search(sentence))
            for m in _former_re(formers).finditer(sentence):
                at = start + m.start()
                reason = ("quoted" if _inside(at, protected) else "marked" if _marked(sentence, m.start())
                          else "beside_current" if beside
                          else "name_subject" if _SUBJECT.match(sentence[m.end():]) else None)
                if reason:
                    left[reason] = left.get(reason, 0) + 1
                    continue
                poss = _POSSESSIVE.match(sentence[m.end():])
                annotate = len(m.group(0).split()) < 2 or not poss
                stop = start + m.end() + (len(poss.group(0)) if poss and annotate else 0)
                new = (f"{m.group(0)}{poss.group(0)} (now {current}{poss.group(0)})" if poss
                       else f"{m.group(0)} (now {current})") if annotate else current
                edits.append((at, stop, new))
                c = counts.setdefault((current, m.group(0)), [0, 0])
                c[0] += 1
                c[1] += int(annotate)
                changed = True
        if changed:
            touched.append((start, end))
    if not edits:
        return Rewrite(text, [], [], left)

    def apply(lo: int, hi: int) -> str:
        out, cursor = [], lo
        for a, b, new in sorted(edits):
            if a < cursor or a >= hi:
                continue
            out.append(text[cursor:a])
            out.append(new)
            cursor = b
        out.append(text[cursor:hi])
        return "".join(out)

    spans = [{"before": text[a:b].strip()[:SPAN_CHARS], "after": apply(a, b).strip()[:SPAN_CHARS]}
             for a, b in touched[:MAX_SPANS]]
    hits = [{"current": c, "former": f, "count": n[0], "annotated": n[1]} for (c, f), n in sorted(counts.items())]
    return Rewrite(apply(0, len(text)), hits, spans, left)


def rewrite_living_former_names(text: str, aliases: Sequence[NameAlias]) -> tuple[str, list[dict[str, Any]]]:
    """``rewrite_detail`` as (text, hits). A hit is {"current", "former", "count"}."""
    r = rewrite_detail(text, aliases)
    return r.text, r.hits


def _sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_SPLIT.split(text or "") if s.strip()]


def names_a_former(text: str, aliases: Sequence[NameAlias]) -> bool:
    """True when ``text`` says any former name at all (marked or not). Used on the user's message:
    a turn where Juniper herself says the old name is a turn about the name, and the reply's
    mentions of it ("did he ever turn around for [old name]?") are not to be rewritten."""
    groups = _by_current(aliases)
    return any(_former_re(formers).search(text or "") for formers in groups.values())


def two_name_sentences(text: str, aliases: Sequence[NameAlias]) -> int:
    """Reply sentences that say the current name and a former name as living, side by side ("X and
    Y are real dogs"). The rewrite leaves them (it cannot tell that from "X and Y are the same dog");
    the trace counts them, so the slip stays visible."""
    n = 0
    for sentence in _sentences(text):
        quotes = _quoted_ranges(sentence)
        for current, formers in _by_current(aliases).items():
            if not _current_re(current).search(sentence):
                continue
            m = sentence_mentions(sentence, current, formers)
            living_unquoted = any(
                not _inside(f.start(), quotes) and not _marked(sentence, f.start())
                and not any(_ATTACH_GAP.match(sentence[c.end():f.start()])
                            for c in _current_re(current).finditer(sentence) if c.end() <= f.start())
                for f in _former_re(formers).finditer(sentence))
            if m.living and living_unquoted:
                n += 1
                break
    return n


# ---- one cached read for the harness (orion-harness-governor reads as orion_readonly) ----

CACHE_TTL_SEC = 600.0
# After a failed read, wait this long before trying again, so an unreachable database costs one
# connect timeout a minute, not one per turn.
FAIL_TTL_SEC = 60.0
_cache_lock = threading.Lock()
_cache: dict[str, tuple[float, list[NameAlias]]] = {}
_failed: dict[str, tuple[float, str]] = {}


class AliasesUnavailable(RuntimeError):
    """The alias rows could not be read. The caller records the check as not run; it never guesses."""


def _load_sync(dsn: str) -> list[NameAlias]:
    import psycopg2  # type: ignore
    import psycopg2.errors  # type: ignore
    import psycopg2.extras  # type: ignore

    conn = psycopg2.connect(dsn, connect_timeout=3)
    try:
        conn.set_session(readonly=True, autocommit=True)
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            try:
                cur.execute(ALIAS_PAIRS_SQL)
            except psycopg2.errors.InsufficientPrivilege:
                # The episode_memory_evidence grant is not applied yet: keep the operator pairs, lose only
                # the chat ones, and say so (scripts/sql/2026-12-09_grant_orion_readonly_episode_memory_evidence.sql).
                logger.warning("name_aliases_chat_path_unreadable: operator pairs only")
                cur.execute(OPERATOR_ALIAS_PAIRS_SQL)
            return aliases_from_rows([dict(r) for r in cur.fetchall()])
    finally:
        conn.close()


def load_aliases(dsn: Optional[str] = None, *, ttl_sec: float = CACHE_TTL_SEC) -> list[NameAlias]:
    """The alias pairs, cached for ``ttl_sec`` per DSN (same DSN keys as the mesh-edge check)."""
    if dsn is None:
        from orion.memory.mesh_edge import resolve_dsn

        dsn = resolve_dsn()
    if not dsn:
        raise AliasesUnavailable("no database DSN")
    with _cache_lock:
        hit = _cache.get(dsn)
        if hit is not None and time.monotonic() - hit[0] < ttl_sec:
            return list(hit[1])
        failed = _failed.get(dsn)
        if failed is not None and time.monotonic() - failed[0] < FAIL_TTL_SEC:
            raise AliasesUnavailable(failed[1])
    try:
        aliases = _load_sync(dsn)
    except Exception as exc:  # noqa: BLE001
        logger.warning("name_aliases_load_failed err=%s", type(exc).__name__)
        with _cache_lock:
            _failed[dsn] = (time.monotonic(), type(exc).__name__)
        raise AliasesUnavailable(type(exc).__name__) from exc
    with _cache_lock:
        before = _cache.get(dsn)
        _cache[dsn] = (time.monotonic(), aliases)
        _failed.pop(dsn, None)
    # A pair appearing or going away is rare and worth one line (PR #4784, Orion r1 q3): 0 -> 1 is visible
    # in the governor log, not only to someone who runs scripts/check_lived_name_check.py.
    if before is None or set(before[1]) != set(aliases):
        old = set(before[1]) if before else set()
        logger.warning("name_alias_pairs_loaded count=%d added=%s removed=%s", len(aliases),
                       sorted(f"{a.former}->{a.current}" for a in set(aliases) - old),
                       sorted(f"{a.former}->{a.current}" for a in old - set(aliases)))
    return list(aliases)
