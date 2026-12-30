"""Mesh-edge leak check (issue #3409).

Core pages and lived memories are free inside Orion's mesh (chat, Prime, curiosity, ...). They
must not be pasted into public output: GitHub writes made with Orion's account (issues, PRs,
comments) and email to anyone other than Juniper. This module is the one deterministic check
every such writer calls before it sends.

GitHub writes are also checked for Juniper's chat (``public_hits``): a sentence or a run of words copied from one of her
messages, and any topic of three words or more that was read out of one. A shorter topic, and her news told in other
words, pass. The words a conversation thread keeps of a chat (its title, its quotes, and what the keeper answered) count there too.

What is guarded (loaded from Postgres, read-only):

- every sentence of every ``page:juniper``, ``page:origin``, ``page:lately`` and ``page:anchor`` version in
  ``self_concept_history`` (the core pages, old versions included);
- every sentence of every lived memory recall can inject into the chat prompt, and of the ones it
  no longer may (superseded, rejected, expired, removed): episode_memory, stance crystallizations,
  person facts. Retired text is still private.
- every version of every telling of a conversation thread, and Orion's reason for each correction of one
  (``chat_thread_telling``, ``chat_thread_move``).
- every scratch-wiki page and every saved version under ``$ORION_DIG_HOME/wiki/``, metadata line
  stripped. Source ids are ``wiki:<slug>`` and ``wiki:<slug>:vN``.

A sentence counts only when it has at least ``MIN_WORDS`` words: "she/her" or "7" in a public PR
is not a leak of anything. Two matches run on the same text (issue #3554):

- **Verbatim.** A whole guarded sentence, after normalization (case, quotes, punctuation and
  whitespace folded), so shell quoting or a Markdown wrap does not hide a quoted sentence.
- **Shingle.** Any run of ``SHINGLE_WORDS`` (default 8) consecutive normalized words shared with
  one guarded sentence. This catches near-verbatim edits: a word swapped at one end, a clause
  cut, a sentence spliced into a longer one. Articles (a/an/the) and which/that are folded to one
  word each first; nothing is stemmed. It does not catch real rewording (follow-up #3699;
  the embedding idea from #3554). ``ORION_MESH_EDGE_SHINGLE_WORDS`` sets the run length; 0 turns it
  off. The threshold was tuned on made-up paraphrases and on real public PR and issue bodies
  (``orion/memory/evals/run_mesh_edge_shingle_eval.py``).

``MeshEdgeGuard.redact`` blanks each sentence holding a match instead of refusing, for a writer with no
author in the loop to rewrite (the Claude consult send, issue #3541).

Failure mode is closed: a writer that cannot load the guarded text must refuse, not send
(``load_guard`` raises ``MeshEdgeUnavailable``).
"""
from __future__ import annotations

import html
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, List, Optional, Sequence

logger = logging.getLogger(__name__)

MIN_WORDS = 6
CACHE_TTL_SEC = 300.0
# Shingle run length (issue #3554), tuned by orion/memory/evals/run_mesh_edge_shingle_eval.py on
# 2026-11-18: on 866 real public PR/issue bodies and comments, runs of 7-12 words add no refusal
# beyond the verbatim check, 6 adds 5 and 5 adds 28. 8 keeps one word of margin over 7. Shipped ON
# (0 = off; a value below 4 is raised to 4).
SHINGLE_WORDS = 8
SHINGLE_WORDS_ENV_KEY = "ORION_MESH_EDGE_SHINGLE_WORDS"
SHINGLE_WORDS_FLOOR = 4
REDACTION_MARKER = "[withheld: private memory]"
# Light function-word folding: interchangeable articles and relative pronouns count as one word.
# No stemming, no stop-word removal: every word still holds its place in the run.
_FUNCTION_FOLD = {"an": "a", "the": "a", "which": "that"}

# Every version of every core page: an older version is still private once replaced.
CORE_PAGES_SQL = (
    "SELECT concept_id, content FROM self_concept_history "
    "WHERE concept_id IN ('page:juniper', 'page:origin', 'page:lately', 'page:anchor')"
)
# Privacy, not serving: retired, superseded, rejected and removed rows stay guarded too.
# Bare table names on purpose (issue #3567): the governor reads as orion_readonly, whose search_path
# is (orion_scope, public), so memory_crystallizations resolves to the AI-Town-filtered view
# (scripts/sql/scope_orion_readonly_off_aitown.sql). AI Town stances are therefore not guarded there.
GUARD_MEMORY_SQL = (
    "SELECT 'episode_memory:' || memory_id::text AS source, statement AS text FROM episode_memory "
    "UNION ALL SELECT 'stance:' || crystallization_id::text, summary FROM memory_crystallizations "
    "WHERE kind = 'stance' "
    "UNION ALL SELECT 'person_fact:' || f.fact_id, coalesce(p.display_name, 'someone') || ', ' || "
    "replace(f.category, '_', ' ') || ': ' || f.value_text "
    "FROM person_fact f LEFT JOIN person p ON p.person_id = f.person_id"
)
# The tables of the conversation threads come from one migration. While none of them exists there are no thread words, so nothing can leak
# and nothing is refused. Asked of the catalog, in every schema: it lists a table also for a role that may not read it, or may not use its
# schema. ``to_regclass`` would call that last one missing. One that is there and can not be read refuses, and so does a set with a hole in it.
#
# Who is held: **each writer, exactly when something it must not say can not be read.** Tellings and reasons are memories (THREAD_MEMORY_SQL),
# which nobody outside may be told, so without them the email and the consult are held as well as GitHub. Titles, quotes and raw answers are
# chat words (THREAD_WORDS_SQL). An email may say what she asked for, and only GitHub is checked for them, so without them only GitHub is held.
THREAD_TABLES = ("chat_thread", "chat_thread_move", "chat_thread_telling", "chat_thread_keep", "chat_thread_night")
THREAD_TABLES_SQL = ("SELECT DISTINCT relname::text AS text FROM pg_catalog.pg_class WHERE relkind IN ('r', 'p', 'v', 'm', 'f') AND relname IN ("
                     + ", ".join(f"'{t}'" for t in THREAD_TABLES) + ")")
THREAD_MEMORY_SQL = (
    # A telling is a memory like the ones above. A cut or let-go thread keeps its rows, so it stays guarded.
    "SELECT 'thread_telling:' || t.thread_id::text || ':v' || t.version::text AS source, t.title || E'\\n' || t.gist || E'\\n' || "
    "coalesce((SELECT string_agg(s->>'text', E'\\n') FROM jsonb_array_elements(t.story) s), '') AS text FROM chat_thread_telling t "
    "UNION ALL SELECT 'thread_fix:' || move_id::text, because FROM chat_thread_move WHERE because IS NOT NULL"
)

# Everyone Orion knows, except pets and cards Juniper marked "not a person". Juniper's and Orion's own rows are read too:
# ``PUBLIC_NAMES`` (orion/privacy/public_text.py) is the one place that says which names are public, so a second row with
# their role is still protected. A role or status in any other spelling keeps its row protected.
PERSON_NAMES_SQL = ("SELECT display_name AS text FROM person WHERE role IS DISTINCT FROM 'animal' "
                    "AND status IS DISTINCT FROM 'not_a_person'")

# Juniper's own chat (2026-12-24): read by the GitHub writers only (``public_hits``), never by email or the consult.
# A "review PR ..." she types in Hub starts no chat turn, so her words are only in the thread's note.
# A rest note is Hub's own fixed text, sent when she presses a button. Rows without a source stay in: some are hers.
CHAT_MESSAGES_SQL = ("SELECT prompt AS text FROM chat_history_log WHERE prompt IS NOT NULL "
                     "AND source IS DISTINCT FROM 'hub_rest_note'")
REVIEW_ASKS_SQL = ("SELECT substring(body from 'Her words: \"(.*)\"') AS text FROM orion_session_turn "
                   "WHERE strpos(body, 'Juniper asked in Hub chat at ') = 1 AND strpos(body, 'Her words: \"') > 0")
# The short topics the turn read out of her messages ("a trip to X"), which Orion's timeline shows by name. Same rule as
# ``attention_loop_raised`` (orion/temporal_self/sources.py), so a sensor of Orion's own is not taken for her words.
# The chat row is saved minutes after its topics, when the turn is over, so the last hours' topics count without one.
_TYPED = "t.target_type IN ('activity', 'belief', 'other', 'person', 'place', 'plan')"
_CHAT_TOPIC = ("SELECT t.description AS text FROM attention_salience_trace t JOIN chat_history_log c ON c.{key} = t.correlation_id "
               "WHERE t.scope = 'chat' AND (" + _TYPED + " OR position(lower(t.description) in lower(c.prompt)) > 0) UNION ")
CHAT_TOPICS_SQL = (_CHAT_TOPIC.format(key="correlation_id") + _CHAT_TOPIC.format(key="reply_turn_id")
                   + "SELECT t.description FROM attention_salience_trace t WHERE t.scope = 'chat' AND " + _TYPED
                   + " AND t.created_at > now() - interval '6 hours'")
# What a conversation thread keeps of a chat, both halves: read by the GitHub writers only, like the chat it came from. An email
# or the consult may say what was asked for. ``raw_answer``, ``dropped`` and ``refused`` are JSON: ``spoken_parts`` takes the words out.
THREAD_WORDS_SQL = (
    "SELECT title AS text FROM chat_thread "
    "UNION SELECT quote FROM chat_thread_move WHERE quote IS NOT NULL "
    "UNION SELECT raw_answer FROM chat_thread_keep WHERE raw_answer IS NOT NULL "
    "UNION SELECT dropped::text FROM chat_thread_keep WHERE dropped IS NOT NULL "
    # The reasons on a night that did not run are the clock's own words, not a chat's.
    "UNION SELECT refused::text FROM chat_thread_night WHERE refused IS NOT NULL AND outcome <> 'not_run' "
    # The words a cause rests on, copied out of a message into the telling.
    "UNION SELECT s->'cause'->>'quote' FROM chat_thread_telling t, jsonb_array_elements(t.story) s WHERE s->'cause'->>'quote' IS NOT NULL"
)
# A topic counts whole, from three words up. On 1,293 real comments by Orion's two GitHub accounts (2026-12-24), three words
# up held none; two words held dozens ("curiosity run", "the ledger"), nearly all about the code.
TOPIC_WORDS = 3
# A message this long is mostly a pasted document. It is guarded like the rest; a refusal says so, since the words may not be hers.
PASTE_CHARS = 3000
CHAT_SOURCES = {"chat_message": "one of Juniper's chat messages", "chat_paste": "a long text pasted into chat",
                "chat_topic": "a topic read out of Juniper's chat", "chat_thread": "the words of a conversation thread from Juniper's chat"}
WRITES_FILE = "public_writes.jsonl"

# DSN env keys tried in order. All already exist in the services that write at the mesh edge
# (orion-hub: POSTGRES_URI; orion-harness-governor: SUBSTRATE_FELT_STATE_DATABASE_URL; orion-notify:
# POSTGRES_URI). ORION_MESH_EDGE_PG_DSN overrides them.
DSN_ENV_KEYS = ("ORION_MESH_EDGE_PG_DSN", "POSTGRES_URI", "DATABASE_URL", "SUBSTRATE_FELT_STATE_DATABASE_URL",
                "RECALL_PG_DSN")

_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "—": " ", "–": " "})
_NON_WORD = re.compile(r"[^a-z0-9]+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_CITE = re.compile(r"\s*(?<!\[)\[[^\]]*(?<![\w-])(?:person_fact|episode_memory|stance|self_concept_history|chat_history_log):[^\]]*\](?!\])")


class MeshEdgeLeak(RuntimeError):
    """Raised by ``check_outbound`` when text quotes a guarded sentence verbatim."""

    def __init__(self, surface: str, hits: Sequence["LeakHit"]) -> None:
        self.surface = surface
        self.hits = list(hits)
        super().__init__(
            f"mesh_edge_refused surface={surface} guarded_sentences={len(self.hits)} "
            f"sources={sorted({h.source for h in self.hits})}"
        )


class MeshEdgeUnavailable(RuntimeError):
    """The guarded text could not be loaded; an edge writer must refuse rather than send."""


# In the text of a refusal when the thread tables are there and can not be read, so tables without their grants are not one more "unchecked".
THREADS_UNREAD = "threads_unread"


class ThreadsUnread(MeshEdgeUnavailable):
    """The tables of the conversation threads are there, and this login can not read them all. Mostly: the grants have not landed."""

    def __init__(self, exc: BaseException) -> None:
        super().__init__(f"{THREADS_UNREAD}: the tables of the conversation threads are there and could not be read, {type(exc).__name__}. "
                         "When the grants are missing: scripts/threads_open_reads.py")


_UNICODE_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")
# Invisible characters that would otherwise split one word in two ("qu<ZWSP>iet").
_INVISIBLE = re.compile("[\u200b-\u200d\u2060\ufeff\u00ad]")
_CONTROL_ESCAPE = re.compile(r"\\[nrt]")


def normalize(text: str) -> str:
    """Lowercase, fold quotes/punctuation/whitespace: 'She’s  "here".' -> 'shes here'.

    Undoes the encodings a body passes through on its way out: HTML entities (``&#39;``), JSON
    escapes (``\\u2019``, ``\\n``) and shell quoting (``'doesn'\\''t'``), so an apostrophe
    inside quoting still folds to the same word."""
    raw = html.unescape(str(text or ""))
    raw = _UNICODE_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), raw)
    raw = _CONTROL_ESCAPE.sub(" ", raw)
    raw = raw.replace("'\\''", "'").replace("\\", "")
    raw = _INVISIBLE.sub("", raw)
    folded = raw.translate(_QUOTES).lower().replace("'", "")
    return " ".join(_NON_WORD.sub(" ", folded).split())


def sentences(text: str) -> List[str]:
    cleaned = _CITE.sub("", str(text or ""))
    return [s.strip() for s in _SENTENCE_SPLIT.split(cleaned) if s and s.strip()]


def fold_words(norm: str) -> List[str]:
    """Words of an already-normalized string, with the light function-word folding applied."""
    return [_FUNCTION_FOLD.get(w, w) for w in norm.split()]


def shingle_words(env: Optional[dict] = None) -> int:
    """The configured run length: ``SHINGLE_WORDS`` unless the env key overrides it. 0 = off.
    An unreadable value keeps the default (the stricter side), never turns the check off."""
    env = os.environ if env is None else env
    raw = str(env.get(SHINGLE_WORDS_ENV_KEY) or "").strip()
    if not raw:
        return SHINGLE_WORDS
    try:
        n = int(raw)
    except ValueError:
        return SHINGLE_WORDS
    return 0 if n <= 0 else max(n, SHINGLE_WORDS_FLOOR)


@dataclass(frozen=True)
class LeakHit:
    source: str   # "page:juniper" | "page:origin" | "page:lately" | "page:anchor" | lived-memory doc id
    words: int    # verbatim: length of the matched sentence; shingle: outgoing words covered
    kind: str = "verbatim"  # "verbatim" | "shingle" (the text itself is never logged)


_TOKEN = re.compile(r"\S+")
_SENTENCE_END = re.compile(r"[.!?][\"')\]*_`’”]*$")
# A URL, file path, code identifier or module name inside a guarded sentence is a public pointer,
# not private prose: "https://github.com/<owner>/<repo>/pull/12" alone normalizes to 8+ words.
# Such tokens split a guarded sentence into separate runs for shingling (verbatim matching still
# uses the whole sentence). Outgoing text is never stripped, so nothing can hide inside a URL.
# Ordinary prose like "she/her", "and/or" or "24/7" is NOT a pointer (one slash, no extension).
_POINTER_TOKEN = re.compile(r"://|^www\.|/[^/\s]*/|\\|`|\w_\w|[A-Za-z0-9]\.[A-Za-z]{2,}")


def prose_segments(sentence: str) -> List[List[str]]:
    """Folded word runs of one guarded sentence, split at pointer tokens (URLs, paths, code)."""
    if not _POINTER_TOKEN.search(sentence):
        return [fold_words(normalize(sentence))]
    segments: List[List[str]] = [[]]
    for tok in _TOKEN.findall(sentence):
        if _POINTER_TOKEN.search(tok):
            if segments[-1]:
                segments.append([])
            continue
        segments[-1].extend(fold_words(normalize(tok)))
    return [seg for seg in segments if seg]


@dataclass
class MeshEdgeGuard:
    """Normalized guarded sentences -> where each came from, plus their word shingles."""

    phrases: dict[str, str] = field(default_factory=dict)
    loaded_at: float = 0.0
    shingle_n: int = 0
    shingles: dict[str, str] = field(default_factory=dict)
    source_rows: int = 0      # rows read (every page version, every retired memory): grows with time
    source_sentences: int = 0  # guarded-length sentences before dedup; ``phrases`` is after
    # Hashed words of the names of people Orion knows. Not read by ``find``: an email to a friend may name them.
    # Only the GitHub writers use it (orion/privacy/public_text.py).
    names: frozenset[str] = frozenset()
    # Juniper's chat messages and the topics read out of them. Not read by ``find`` either: an email may say what she asked
    # for. ``chat_unread`` says why they could not be loaded; only the GitHub writers are held then.
    chat: Optional["MeshEdgeGuard"] = None
    chat_unread: str = ""

    @classmethod
    def from_texts(cls, items: Iterable[tuple[str, str]], *, min_words: int = MIN_WORDS,
                   shingle_n: Optional[int] = None) -> "MeshEdgeGuard":
        n = shingle_words() if shingle_n is None else max(0, int(shingle_n))
        phrases: dict[str, str] = {}
        shingles: dict[str, str] = {}
        rows = raw = 0
        for source, text in items:
            rows += 1
            for sent in sentences(text):
                norm = normalize(sent)
                words = norm.split()
                if len(words) >= min_words:
                    raw += 1
                    # Keyed by the normalized sentence: a sentence repeated across page versions or
                    # rows is stored once, so the guard grows with new sentences, not new versions.
                    phrases.setdefault(" ".join(fold_words(norm)), source)
                if n and len(words) >= n:
                    for segment in prose_segments(sent):
                        for i in range(len(segment) - n + 1):
                            shingles.setdefault(" ".join(segment[i:i + n]), source)
        return cls(phrases=phrases, loaded_at=time.monotonic(), shingle_n=n, shingles=shingles,
                   source_rows=rows, source_sentences=raw)

    def _shingle_positions(self, folded: Sequence[str]) -> List[tuple[int, str]]:
        n = self.shingle_n
        if not n or not self.shingles or len(folded) < n:
            return []
        out: List[tuple[int, str]] = []
        for i in range(len(folded) - n + 1):
            src = self.shingles.get(" ".join(folded[i:i + n]))
            if src is not None:
                out.append((i, src))
        return out

    def find(self, text: str) -> List[LeakHit]:
        folded = fold_words(normalize(text))
        hay = " " + " ".join(folded) + " "
        hits = [LeakHit(source=src, words=len(p.split())) for p, src in self.phrases.items() if f" {p} " in hay]
        seen = {h.source for h in hits}
        covered: dict[str, set] = {}
        for i, src in self._shingle_positions(folded):
            if src not in seen:
                covered.setdefault(src, set()).update(range(i, i + self.shingle_n))
        hits.extend(LeakHit(source=src, words=len(idx), kind="shingle") for src, idx in covered.items())
        return hits

    def quoted(self, text: str, limit: int = 3) -> List[str]:
        """The runs of words in ``text`` that matched, cut to twelve words, as they are compared ("the" reads as "a"). For the writer of ``text`` only, so they can
        find the place: never for a log or anything public."""
        folded = fold_words(normalize(text))
        hay = " " + " ".join(folded) + " "
        spans = [(hay[:hay.index(f" {p} ") + 1].count(" ") - 1, len(p.split())) for p in self.phrases if f" {p} " in hay]
        spans += [(i, self.shingle_n) for i, _ in self._shingle_positions(folded)]
        out: List[str] = []
        end = -1
        for start, n in sorted(spans, key=lambda s: (s[0], -s[1])):
            if start >= end:
                out.append(" ".join(folded[start:start + min(n, 12)]))
            end = max(end, start + n)
        return out[:limit]

    def public_hits(self, text: str) -> List[LeakHit]:
        """``find``, and Juniper's chat words as well: for text about to be public on GitHub."""
        if self.chat_unread:
            raise MeshEdgeUnavailable(self.chat_unread)
        return self.find(text) + (self.chat.find(text) if self.chat else [])

    def redact_public(self, text: str, *, marker: str = REDACTION_MARKER) -> tuple[str, List[LeakHit]]:
        """``redact`` for GitHub: Juniper's chat words go too. Check ``public_hits`` on the result."""
        hits = self.public_hits(text)
        out, _ = self.redact(text, marker=marker)
        return (self.chat.redact(out, marker=marker)[0] if self.chat else out), hits

    def check(self, text: str, *, surface: str) -> None:
        hits = self.find(text)
        if hits:
            raise MeshEdgeLeak(surface, hits)

    def redact(self, text: str, *, marker: str = REDACTION_MARKER) -> tuple[str, List[LeakHit]]:
        """``text`` with every outgoing sentence that holds a verbatim or shingle match replaced by
        ``marker`` (one marker per run of withheld sentences), and the hits found in the original.

        The whole sentence goes, not just the matched words: a near-miss leaves neighbouring
        guarded words in clear, and the writers that redact have no author waiting to rewrite, so
        over-redaction is cheap. The caller must ``find`` again on the result and refuse if
        anything is left: normalization across token boundaries can, rarely, match where the
        per-token mapping cannot place the span."""
        hits = self.find(text)
        if not hits:
            return text, []
        tokens = list(_TOKEN.finditer(text))
        owner: List[int] = []   # normalized word index -> token index
        norm_words: List[str] = []
        sentence_of: List[int] = []  # token index -> outgoing sentence number
        sid = 0
        for t_idx, m in enumerate(tokens):
            gap = text[tokens[t_idx - 1].end():m.start()] if t_idx else ""
            if t_idx and ("\n" in gap or _SENTENCE_END.search(tokens[t_idx - 1].group(0))):
                sid += 1
            sentence_of.append(sid)
            for w in fold_words(normalize(m.group(0))):
                norm_words.append(w)
                owner.append(t_idx)
        withheld: set = set()
        n = self.shingle_n
        for i, _src in self._shingle_positions(norm_words):
            withheld.update(owner[j] for j in range(i, i + n))
        joined = " ".join(norm_words)
        hay = " " + joined + " "
        # Char offset in ``joined`` -> word index, for placing verbatim sentences.
        starts = {}
        pos = 0
        for idx, w in enumerate(norm_words):
            starts[pos] = idx
            pos += len(w) + 1
        for phrase in self.phrases:
            needle = f" {phrase} "
            at = hay.find(needle)
            while at != -1:
                first = starts.get(at)  # hay has one leading space, so ``at`` is the offset in joined
                if first is not None:
                    withheld.update(owner[j] for j in range(first, first + len(phrase.split())))
                at = hay.find(needle, at + 1)
        if not withheld:
            return text, hits
        hit_sentences = {sentence_of[t] for t in withheld}
        withheld = {t for t in range(len(tokens)) if sentence_of[t] in hit_sentences}
        out: List[str] = []
        cursor = 0
        in_run = False
        for t_idx, m in enumerate(tokens):
            if t_idx in withheld:
                if not in_run:
                    out.append(text[cursor:m.start()])
                    out.append(marker)
                    in_run = True
                cursor = m.end()
            else:
                out.append(text[cursor:m.start()])
                out.append(m.group(0))
                in_run = False
                cursor = m.end()
        out.append(text[cursor:])
        return "".join(out), hits


def resolve_dsn(env: Optional[dict] = None) -> str:
    env = os.environ if env is None else env
    for key in DSN_ENV_KEYS:
        value = str(env.get(key) or "").strip()
        if value:
            return value
    return ""


def guard_texts_from_rows(page_rows: Iterable[Any], lived_records: Iterable[Any]) -> List[tuple[str, str]]:
    items: List[tuple[str, str]] = []
    for row in page_rows:
        items.append((str(row["concept_id"]), str(row["content"] or "")))
    for rec in lived_records:
        items.append((rec.doc_id, rec.text))
    return items


_JSON_STRING = re.compile(r'"((?:[^"\\]|\\.)*)(?:"|$)', re.S)


# Fields of a saved model answer that hold a name made by code. "models/some-model-9b.gguf" folds to six words, and Orion writes such names on
# GitHub: 19 of 3,843 of their comments were refused for that alone (orion/memory/evals/thread_words_refusal_eval.py).
# ``reason``: why code refused something ("a_cause_in_the_gist_after_a_cut"). It is the field that is left out, never a word for its looks: a
# handle or a message of one word looks the same.
_CODE_FIELD = re.compile(r"^(?:(?:\w+_)?model|route|prompt_version|reason|(?:\w+_)?ids?)$")


def spoken_parts(text: str) -> List[str]:
    """The pieces of a saved model answer that can hold chat words, each on its own. Compared as one string, the field names
    between them would break up a short quote. An answer that is not whole JSON gives its quoted strings and itself. A name made by code
    is left out: a field of ``_CODE_FIELD`` whose text has no space. Any other text counts, also a link that she pasted."""
    out: List[str] = []

    def walk(value: Any, field: str = "") -> None:
        if isinstance(value, str):
            if len(value.split()) > 1 or not _CODE_FIELD.match(field):
                out.append(value)
        elif isinstance(value, tuple):      # an object as pairs, so that a field given twice is read twice, and its name is read too
            for k, v in value:
                walk(k)
                walk(v, k)
        elif isinstance(value, list):
            for v in value:
                walk(v, field)

    try:
        walk(json.loads(text, object_pairs_hook=tuple))
    except ValueError:
        out = [*_JSON_STRING.findall(text), text]
    return out


def chat_guard(messages: Iterable[str], topics: Iterable[str], threads: Iterable[str] = ()) -> MeshEdgeGuard:
    """Juniper's messages by whole sentence or run of words, like a memory, and each topic whole. What a thread kept of a chat
    counts from ``MIN_WORDS`` words: a quote is one clause, picked out because it matters."""
    guard = MeshEdgeGuard.from_texts((("chat_paste" if len(m) > PASTE_CHARS else "chat_message", m) for m in messages),
                                     min_words=SHINGLE_WORDS)
    for topic in topics:
        words = fold_words(normalize(topic))
        if len(words) >= TOPIC_WORDS:
            guard.phrases.setdefault(" ".join(words), "chat_topic")
    kept = MeshEdgeGuard.from_texts(("chat_thread", part) for text in threads for part in spoken_parts(text))
    guard.phrases = {**kept.phrases, **guard.phrases}
    guard.shingles = {**kept.shingles, **guard.shingles}
    return guard


def _load_chat(cur: Any, *, threads: bool) -> MeshEdgeGuard:
    # The email and the consult wait for this too, and do not need it: a locked table must not stop them.
    cur.execute("SET lock_timeout = '2s'")
    cur.execute("SET statement_timeout = '8s'")
    cur.execute(CHAT_MESSAGES_SQL)
    messages = [str(r["text"] or "") for r in cur.fetchall()]
    if not messages:   # a view or a grant that hides rows, as for the names below
        raise MeshEdgeUnavailable("the chat log gave no messages")
    cur.execute(REVIEW_ASKS_SQL)
    messages += [str(r["text"] or "") for r in cur.fetchall()]
    cur.execute(CHAT_TOPICS_SQL)
    topics = [str(r["text"] or "") for r in cur.fetchall()]
    kept: List[str] = []
    if threads:
        try:
            cur.execute(THREAD_WORDS_SQL)     # no rows is a fair answer: no thread was kept yet
        except Exception as exc:  # noqa: BLE001 -- named, and held by the caller
            raise ThreadsUnread(exc) from exc
        kept = [str(r["text"] or "") for r in cur.fetchall()]
    return chat_guard(messages, topics, kept)


def _load_sync(dsn: str) -> MeshEdgeGuard:
    import psycopg2  # type: ignore
    import psycopg2.extras  # type: ignore

    from orion.privacy.public_text import name_hashes

    conn = psycopg2.connect(dsn, connect_timeout=5)
    try:
        conn.set_session(readonly=True, autocommit=True)
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(CORE_PAGES_SQL)
            items = [(str(r["concept_id"]), str(r["content"] or "")) for r in cur.fetchall()]
            cur.execute(GUARD_MEMORY_SQL)
            items.extend((str(r["source"]), str(r["text"] or "")) for r in cur.fetchall())
            cur.execute(THREAD_TABLES_SQL)
            threads = bool(cur.fetchall())
            if threads:
                try:
                    cur.execute(THREAD_MEMORY_SQL)
                except Exception as exc:  # noqa: BLE001 -- named, and every writer is held
                    raise ThreadsUnread(exc) from exc
                items.extend((str(r["source"]), str(r["text"] or "")) for r in cur.fetchall())
            else:
                logger.info("mesh_edge_threads tables=0: no conversation thread exists here yet")
            cur.execute(PERSON_NAMES_SQL)
            labels = [str(r["text"] or "") for r in cur.fetchall()]
            chat, chat_unread = None, ""
            try:
                chat = _load_chat(cur, threads=threads)
            except Exception as exc:  # noqa: BLE001 -- email and the consult do not need it; GitHub writes are held
                chat_unread = str(exc) if isinstance(exc, MeshEdgeUnavailable) else f"chat words not read: {type(exc).__name__}"
                logger.warning("mesh_edge_chat_unread why=%s", chat_unread)
    finally:
        conn.close()
    guard = MeshEdgeGuard.from_texts(items)
    guard.names = name_hashes(labels)
    guard.chat, guard.chat_unread = chat, chat_unread
    if chat:
        logger.info("mesh_edge_chat_loaded phrases=%d shingles=%d", len(chat.phrases), len(chat.shingles))
    # A label that gives no name ("Mail carrier") protects nobody: how many, never which.
    logger.info("mesh_edge_people labels=%d without_a_name=%d", len(labels), sum(not name_hashes([x]) for x in labels))
    if not guard.names:   # like an empty hashed list: a check that knows nobody checks nothing (a view or grant that hides rows)
        raise MeshEdgeUnavailable(f"the person table gave no names ({len(labels)} rows)")
    return guard


_cache_lock = threading.Lock()
_cache: dict[str, MeshEdgeGuard] = {}
_WIKI_HOLD_SERVICES = frozenset({
    "hub", "orion-hub", "orion-athena-hub",
    "hub-retro-gateway", "orion-hub-retro-gateway", "orion-athena-hub-retro-gateway",
    "notify", "orion-notify", "orion-athena-notify",
    "orion-harness-governor", "orion-athena-harness-governor",
})


def _wiki_must_hold() -> bool:
    return (os.environ.get("SERVICE_NAME") or "").strip() in _WIKI_HOLD_SERVICES


# The last wiki index, and the file signatures it was built from. One entry: a process has one wiki folder.
_wiki_lock = threading.Lock()
_wiki_index: Optional[tuple[Any, MeshEdgeGuard]] = None
# The last merged (base_guard, wiki_key, merged_guard), so warm checks skip re-copying the merged dicts.
_wiki_merged: Optional[tuple[MeshEdgeGuard, Any, MeshEdgeGuard]] = None
# A file written this recently is read again: a second write in the same clock tick leaves the same times on it.
WIKI_SETTLED_SEC = 2.0
# Hard safety ceiling on total wiki files/bytes loaded into the guard (200 live pages x 51 files = 10,200,
# ~82 MB, plus headroom for stale pages that remain on disk for privacy). Exceeding it holds on hold services
# rather than silently dropping pages or growing process memory without bound.
MAX_WIKI_GUARD_FILES = 12_000
MAX_WIKI_GUARD_BYTES = 100_000_000


def wiki_read_probe() -> str:
    """Counts and scan timing. Hub and governor log this at start to prove mount and nested walk without a send."""
    try:
        from orion.dig.wiki import WikiError, _denylist, _moves_with_errors, _slug_hits, dig_home, guard_files
    except ImportError as exc:
        return f"mesh_edge_wiki_probe readable=0 wiki_dir=unknown files=0 err={type(exc).__name__}"
    home = dig_home()
    wiki = home / "wiki"
    started = time.monotonic()
    try:
        files = guard_files(home, hold_unreadable=True)
        state = "present" if wiki.is_dir() else "absent"
    except WikiError:
        try:
            state = "present" if wiki.exists() else "absent"
        except OSError:
            state = "unknown"
        return f"mesh_edge_wiki_probe readable=0 wiki_dir={state} files=0 err=WikiError"
    except OSError as exc:
        return f"mesh_edge_wiki_probe readable=0 wiki_dir=unknown files=0 err={type(exc).__name__}"
    if state == "absent":
        return "mesh_edge_wiki_probe readable=1 wiki_dir=absent files=0"
    scan_ms = int((time.monotonic() - started) * 1000)
    total_bytes = sum(sig[1] for _src, _p, sig in files)
    nested_sources = [src for src, _p, _sig in files if "/" in src]
    extra = f" nested={len(nested_sources)} bytes={total_bytes} scan_ms={scan_ms}"
    if nested_sources:
        hashes = _denylist()
        first = nested_sources[0]
        slug_part = first.removeprefix("wiki:").split(":v", 1)[0]
        if hashes is not None and not _slug_hits(slug_part, hashes):
            extra += f" sample_nested={first}"
    _moves_list, bad_moves = _moves_with_errors(wiki)
    if bad_moves:
        extra += f" moves_corrupt={bad_moves}"
    return f"mesh_edge_wiki_probe readable=1 wiki_dir={state} files={len(files)}{extra}"


def with_wiki_texts(guard: MeshEdgeGuard) -> MeshEdgeGuard:
    """Overlay scratch-wiki bodies. The files are looked at on every outbound check, so a write is caught at once.
    They are read again only when one was added, removed or changed."""
    global _wiki_index, _wiki_merged
    try:
        from orion.dig.wiki import WikiError, dig_home, guard_files, read_guard_files
    except ImportError as exc:   # the callers hold on MeshEdgeUnavailable only
        raise MeshEdgeUnavailable(f"the wiki check could not be loaded: {type(exc).__name__}") from exc

    home, hold = dig_home(), _wiki_must_hold()
    started, looked_at = time.monotonic(), time.time()
    with _wiki_lock:
        try:
            files = guard_files(home, hold_unreadable=hold)
            scan_ms = int((time.monotonic() - started) * 1000)
            total_bytes = sum(sig[1] for _source, _path, sig in files)
            nested_count = sum(1 for source, _path, _sig in files if "/" in source)
            if len(files) > MAX_WIKI_GUARD_FILES or total_bytes > MAX_WIKI_GUARD_BYTES:
                _wiki_index = None
                _wiki_merged = None
                logger.warning(
                    "mesh_edge_wiki_cap_exceeded files=%d nested=%d bytes=%d max_files=%d max_bytes=%d scan_ms=%d",
                    len(files), nested_count, total_bytes, MAX_WIKI_GUARD_FILES, MAX_WIKI_GUARD_BYTES, scan_ms,
                )
                if hold:
                    raise MeshEdgeUnavailable("wiki guard cap exceeded")
                return guard
            key = (guard.shingle_n, tuple((source, str(path), sig) for source, path, sig in files))
            if files and _wiki_index is not None and _wiki_index[0] == key:
                logger.info(
                    "mesh_edge_wiki_scan files=%d nested=%d bytes=%d scan_ms=%d cached=1",
                    len(files), nested_count, total_bytes, scan_ms,
                )
                if _wiki_merged is not None and _wiki_merged[0] is guard and _wiki_merged[1] == key:
                    return _wiki_merged[2]
                extra = _wiki_index[1]
            elif files:
                items = read_guard_files(files, hold_unreadable=hold)
                extra = MeshEdgeGuard.from_texts(items, min_words=MIN_WORDS, shingle_n=guard.shingle_n)
                settled = looked_at - max(sig[2] for _source, _path, sig in files) / 1e9 > WIKI_SETTLED_SEC
                if settled and len(items) == len(files):   # a file that could not be read is tried again next time
                    _wiki_index = (key, extra)
                else:
                    _wiki_index = None
                _wiki_merged = None
                # Counts and scan timing only. The first line after a first page is the proof that this process can read the folder.
                logger.info(
                    "mesh_edge_wiki_loaded files=%d read=%d sentences=%d load_ms=%d nested=%d bytes=%d scan_ms=%d",
                    len(files), len(items), extra.source_sentences, int((time.monotonic() - started) * 1000),
                    nested_count, total_bytes, scan_ms,
                )
        except WikiError as exc:
            _wiki_index = None
            _wiki_merged = None
            raise MeshEdgeUnavailable("wiki folder unreadable") from exc
        if not files:
            _wiki_index = None
            _wiki_merged = None
            wiki = home / "wiki"
            if not os.access(home, os.R_OK | os.X_OK) or (os.path.exists(wiki) and not os.access(wiki, os.R_OK | os.X_OK)):
                logger.info("wiki folder not mounted")
            return guard
        phrases = dict(guard.phrases)
        shingles = dict(guard.shingles)
        for phrase_key, source in extra.phrases.items():
            phrases.setdefault(phrase_key, source)
        for shingle_key, source in extra.shingles.items():
            shingles.setdefault(shingle_key, source)
        merged = replace(
            guard,
            phrases=phrases,
            shingles=shingles,
            source_rows=guard.source_rows + extra.source_rows,
            source_sentences=guard.source_sentences + extra.source_sentences,
        )
        if _wiki_index is not None and _wiki_index[0] == key:
            _wiki_merged = (guard, key, merged)
        return merged


def load_guard(dsn: Optional[str] = None, *, ttl_sec: float = CACHE_TTL_SEC) -> MeshEdgeGuard:
    """The guard, cached for ``ttl_sec`` per DSN. Raises MeshEdgeUnavailable when it cannot load."""
    dsn = dsn if dsn is not None else resolve_dsn()
    if not dsn:
        raise MeshEdgeUnavailable("no database DSN for the mesh-edge check")
    with _cache_lock:
        cached = _cache.get(dsn)
    if cached is not None and time.monotonic() - cached.loaded_at < ttl_sec:
        return with_wiki_texts(cached)
    started = time.monotonic()
    try:
        guard = _load_sync(dsn)
    except Exception as exc:  # noqa: BLE001
        logger.warning("mesh_edge_guard_load_failed err=%s load_ms=%d", type(exc).__name__,
                       (time.monotonic() - started) * 1000)
        if isinstance(exc, MeshEdgeUnavailable):
            raise
        raise MeshEdgeUnavailable(f"mesh-edge guard load failed: {type(exc).__name__}") from exc
    # Size and cost of every (re)load, so growth of the guarded set is visible (thread cf5d4218097a).
    logger.info("mesh_edge_guard_loaded rows=%d sentences=%d phrases=%d shingles=%d load_ms=%d",
                guard.source_rows, guard.source_sentences, len(guard.phrases), len(guard.shingles),
                (time.monotonic() - started) * 1000)
    if not guard.chat_unread:   # kept, one short database error would hold every GitHub post for the whole ttl
        with _cache_lock:
            _cache[dsn] = guard
    return with_wiki_texts(guard)


def with_this_turn(guard: MeshEdgeGuard) -> MeshEdgeGuard:
    """A copy of ``guard`` (load_guard keeps the original) with the message this turn answers, which the chat log does not
    hold yet. For the hooks that run inside Orion's turn; Hub's posts come from turns Juniper did not type in."""
    from orion.fcc.turn_end_review_hook import heard_this_turn

    heard = heard_this_turn()
    if heard is None:
        return replace(guard, chat_unread=guard.chat_unread or "the message this turn answers could not be read")
    elif heard and guard.chat is not None:
        now = chat_guard([heard], ())
        return replace(guard, chat=replace(guard.chat, phrases={**guard.chat.phrases, **now.phrases},
                                           shingles={**guard.chat.shingles, **now.shingles}))
    return guard


def chat_sources(hits: Iterable[LeakHit]) -> str:
    """Which kinds of chat text matched, in words."""
    return " and ".join(words for source, words in CHAT_SOURCES.items() if any(h.source == source for h in hits))


def note_public_write(surface: str, held: str = "", *, root: Any = None) -> None:
    """One line per GitHub write or push Orion made in a turn, passed or held, so a check that starts to hold everything
    can be counted. Holds no words of the write. ``held`` is why it did not go: "chat", "unchecked" (the check could not
    run), "threads_unread" (it could not read the conversation threads) or "other"; empty for a pass. Never raises."""
    import json
    from datetime import datetime, timezone

    try:
        from orion.fcc.turn_end_review_hook import state_dir, turn_correlation_id

        turn = turn_correlation_id()
        if not turn:   # not in a turn of Orion's: a test, or a person at a shell
            return
        line = {"at": datetime.now(timezone.utc).isoformat(), "turn": turn, "surface": surface,
                "outcome": "held" if held else "pass", "why": held}
        with open((root or state_dir()) / WRITES_FILE, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line) + "\n")
    except Exception:  # noqa: BLE001 -- a count that fails must not hold or free a write
        logger.warning("public_write_not_noted", exc_info=True)


def check_outbound(text: str, *, surface: str, guard: Optional[MeshEdgeGuard] = None) -> None:
    """Refuse (raise) when ``text`` quotes a core-page or lived-memory sentence verbatim or shares a
    shingle run with one, or when the guard cannot be loaded. ``surface`` names the writer."""
    (guard or load_guard()).check(text, surface=surface)


__all__ = [
    "CORE_PAGES_SQL", "LeakHit", "MIN_WORDS", "MeshEdgeGuard", "MeshEdgeLeak", "MeshEdgeUnavailable",
    "REDACTION_MARKER", "SHINGLE_WORDS", "SHINGLE_WORDS_ENV_KEY", "check_outbound", "fold_words",
    "guard_texts_from_rows", "load_guard", "normalize", "prose_segments", "resolve_dsn", "sentences",
    "shingle_words",
]
