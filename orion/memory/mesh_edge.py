"""Mesh-edge leak check (issue #3409).

Core pages and lived memories are free inside Orion's mesh (chat, Prime, curiosity, ...). They
must not be pasted into public output: GitHub writes made with Orion's account (issues, PRs,
comments) and email to anyone other than Juniper. This module is the one deterministic check
every such writer calls before it sends.

GitHub writes are also checked for Juniper's chat (``public_hits``): a sentence or a run of words copied from one of her
messages, and any topic of three words or more that was read out of one. A shorter topic, and her news told in other
words, pass.

What is guarded (loaded from Postgres, read-only):

- every sentence of every ``page:juniper``, ``page:origin``, ``page:lately`` and ``page:anchor`` version in
  ``self_concept_history`` (the core pages, old versions included);
- every sentence of every lived memory recall can inject into the chat prompt, and of the ones it
  no longer may (superseded, rejected, expired, removed): episode_memory, stance crystallizations,
  person facts. Retired text is still private.
- every answer Juniper typed on one of Orion's own question cards (kinds ``curiosity_question`` and
  ``wonder_question``), and every correction she made to what Orion took from one, through the view
  ``orion_scope.juniper_card_words``: earlier corrections too, not only the last. A role that cannot read it loads no guard
  at all.
- what she took back with "Forget this", by one-way marks (below). Nothing holds the words any more.
- every scratch-wiki page and every saved version under ``$ORION_DIG_HOME/wiki/``, metadata line
  stripped. Source ids are ``wiki:<slug>`` and ``wiki:<slug>:vN``.

A sentence counts only when it has at least ``MIN_WORDS`` words: "she/her" or "7" in a public PR
is not a leak of anything. So a short card answer ("The blue one, always.") is not guarded. Two matches run on the same text (issue #3554):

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

**Words she took back** (2026-12-29). Forget keeps a mark of each run of ``SHINGLE_WORDS`` words, or of a whole shorter sentence
of ``MIN_WORDS`` or more: the same runs as above, so a shorter sentence gets none. A long sentence that links cut up gets one mark, of
its run with the most words outside a link. So every mark is 6, 7 or 8 words long (``MARK_WORDS``). A mark is SHA-256 over a random
32-byte key and the SHA-256 of the run. The key is made inside Postgres at the first Forget and never leaves it.
**Only Hub can ask the marks** (services/orion-hub/scripts/taken_back.py). Hub's own checks do it in place (``marks_are_here``). The
harness governor, where Orion works, posts the outgoing words to Hub and gets held or not held, nothing more (``ask_hub``); Hub counts
each ask and allows so many a day. Orion's database login has no right on them: it only learns, from the card-words view, that there
are marks at all, and with none Hub is not asked. No answer from Hub raises ``MeshEdgeUnavailable`` with the reason in plain words, and
the write is held; the next write asks again. **What remains: a held write is itself a yes**, so a patient reader inside the house can
still test guesses, slowly, and it shows in Hub's count.

Failure mode is closed: a writer that cannot load the guarded text must refuse, not send
(``load_guard`` raises ``MeshEdgeUnavailable``).
"""
from __future__ import annotations

import hashlib
import html
import http.client
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Iterator, List, Optional, Sequence

from orion.schemas.said import words_are_junipers_sql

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

# Every version of every core page and guarded concept page: an older version is still private once replaced.
CORE_PAGES_SQL = (
    "SELECT concept_id, content FROM self_concept_history "
    "WHERE concept_id IN ('page:juniper', 'page:origin', 'page:lately', 'page:anchor') "
    "OR concept_id LIKE 'page:concept:%'"
)
# Privacy, not serving: retired, superseded, rejected and removed rows stay guarded too.
# Bare table names on purpose (issue #3567): the governor reads as orion_readonly, whose search_path
# is (orion_scope, public), so memory_crystallizations resolves to the AI-Town-filtered view
# (scripts/sql/scope_orion_readonly_off_aitown.sql). AI Town stances are therefore not guarded there.
# Stance rows go through ``strip_markdown_headings`` when they are indexed (``MeshEdgeGuard.from_texts``):
# a summary that pastes in another author's report carries that report's titles, which are not speech.
GUARD_MEMORY_SQL = (
    "SELECT 'episode_memory:' || memory_id::text AS source, statement AS text FROM episode_memory "
    "UNION ALL SELECT 'stance:' || crystallization_id::text, summary FROM memory_crystallizations "
    "WHERE kind = 'stance' "
    "UNION ALL SELECT 'person_fact:' || f.fact_id, coalesce(p.display_name, 'someone') || ', ' || "
    "replace(f.category, '_', ' ') || ': ' || f.value_text "
    "FROM person_fact f LEFT JOIN person p ON p.person_id = f.person_id"
)

# Her answers on Orion's own question cards and her corrections (2026-12-29). Schema named on purpose: orion_ask is closed to
# orion_readonly, so the governor and Hub read the same view (scripts/sql/2026-12-29_grant_orion_readonly_juniper_guess.sql).
CARD_WORDS_SQL = ("SELECT 'juniper_card:' || coalesce(ask_id, '') || ':' || kind AS source, words AS text "
                  "FROM orion_scope.juniper_card_words")

# What she took back. The marks are in tables that only Hub's login may read; this one row says that there are some.
MARKS_ROW = "juniper_card::taken_back_marks"
TAKEN_BACK_SOURCE = "juniper_taken_back"
TAKEN_BACK_PATH = "/api/privacy/taken-back"
MARK_WORDS = (6, 7, 8)      # every mark is a run of this many words (``runs_to_mark``)
ASK_WORDS = 20_000          # one question to Hub. Hub reads the same number. The longest of 3,743 real outgoing texts (2026-12-29) has 7,000
TEXT_WORDS = 60_000         # a longer text (a very large push) is refused here: it would use up most of a day's limit at once
ASK_TIMEOUT_SEC = 15.0
ASK_IN_ALL_SEC = 40.0       # for all parts of one text
ASK_AGAIN_SEC = 2.0         # one more try when nothing listens at Hub's address
PROSE_WORDS_TO_MARK = 4      # a sentence with fewer words outside its links gets no mark: that mark would hold every write naming the link
# Which file makes a view this check needs, for the reason a held write is given.
VIEWS_SQL_FILE = "scripts/sql/2026-12-29_grant_orion_readonly_juniper_guess.sql"
OWN_VIEWS = {"orion_scope.juniper_card_words": "the card-words view"}

# Everyone Orion knows, except pets and cards Juniper marked "not a person". Juniper's and Orion's own rows are read too:
# ``PUBLIC_NAMES`` (orion/privacy/public_text.py) is the one place that says which names are public, so a second row with
# their role is still protected. A role or status in any other spelling keeps its row protected.
# ``said_name``: what somebody Orion opened said they are called (2026-12-31). An AI's name is left out: it is no private person's, and one
# that is also the name of a product would hold back ordinary text about that product. Such a row has no display_name. Read through jsonb, so this
# also runs on a database that has no such column yet.
CARD_NAMES_SQL = ("SELECT display_name AS text FROM person WHERE role IS DISTINCT FROM 'animal' "
                  "AND status IS DISTINCT FROM 'not_a_person' AND display_name IS NOT NULL")
PERSON_NAMES_SQL = (f"{CARD_NAMES_SQL} UNION ALL SELECT to_jsonb(p) ->> 'said_name' FROM person p WHERE to_jsonb(p) ->> 'said_name' IS NOT NULL "
                    "AND to_jsonb(p) ->> 'kind' IS DISTINCT FROM 'ai'")
# The names Orion was told that no row holds any more: replaced by a newer one, or taken back. They are still somebody's. Only for a login
# that may read what Orion said; for any other the names on the rows are all there is, and the log says so (``_told_names``).
TOLD_NAMES_MAY_SQL = """SELECT to_regclass('orion_someone_event') IS NOT NULL AS there, coalesce((SELECT bool_and(has_column_privilege(
  to_regclass('orion_someone_event')::oid, c, 'SELECT')) FROM unnest(ARRAY['person_id', 'person_kind', 'said_name']) c), false) AS may"""
TOLD_NAMES_SQL = ("SELECT DISTINCT e.said_name AS text FROM orion_someone_event e LEFT JOIN person p ON p.person_id = e.person_id "
                  "WHERE e.said_name IS NOT NULL AND e.person_kind IS DISTINCT FROM 'ai' AND to_jsonb(p) ->> 'kind' IS DISTINCT FROM 'ai'")
# The handles somebody is known by at a public door. ``login`` roads are not among them: a login is not public.
HANDLES_MAY_SQL = """SELECT coalesce((SELECT bool_and(has_column_privilege(to_regclass('person_link')::oid, c, 'SELECT'))
  FROM unnest(ARRAY['source_kind', 'source_ref', 'revoked_at']) c), false) AS may"""
HANDLES_SQL = "SELECT DISTINCT source_ref AS text FROM person_link WHERE source_kind = 'handle' AND revoked_at IS NULL"

# Juniper's own chat (2026-12-24): read by the GitHub writers only (``public_hits``), never by email or the consult.
# A "review PR ..." she types in Hub starts no chat turn, so her words are only in the thread's note.
# A rest note is Hub's own fixed text, sent when she presses a button. Rows without a source stay in: some are hers.
# Somebody else's messages are as private as hers: they stay in too, under their own label.
CHAT_MESSAGES_SQL = (f"SELECT prompt AS text, {words_are_junipers_sql()} AS hers FROM chat_history_log WHERE prompt IS NOT NULL "
                     "AND source IS DISTINCT FROM 'hub_rest_note' "
                     # Words she brought from other people (orion/schemas/carried.py) are kept apart from her prompt. As private.
                     "UNION ALL SELECT part ->> 'text', false FROM chat_history_log, jsonb_array_elements("
                     "CASE WHEN jsonb_typeof(client_meta -> 'carried' -> 'parts') = 'array' "
                     "THEN client_meta -> 'carried' -> 'parts' ELSE '[]'::jsonb END) AS part")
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
# A topic counts whole, from three words up. On 1,293 real comments by Orion's two GitHub accounts (2026-12-24), three words
# up held none; two words held dozens ("curiosity run", "the ledger"), nearly all about the code.
TOPIC_WORDS = 3
# A message this long is mostly a pasted document. It is guarded like the rest; a refusal says so, since the words may not be hers.
PASTE_CHARS = 3000
CHAT_SOURCES = {"chat_message": "one of Juniper's chat messages", "chat_paste": "a long text pasted into chat",
                "chat_topic": "a topic read out of Juniper's chat", "chat_someone": "a chat message that is not Juniper's"}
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

# A ``stance`` summary is Orion's own sentence about an episode, and it can carry another author's report,
# headings and all. A heading line is a document's title, not anyone's private speech. On 2026-12-28 one such
# heading put eight folded words into the verbatim set, and that single run withheld three of Orion's reviews of
# PR #6013, each citing a wiki page whose path names the same episode. Only heading lines go: whose words a quote
# in running text holds cannot be read off its shape, so every quote stays guarded (code review of PR #6046).
_MARKDOWN_HEADING = re.compile(r"^[ \t]*#{1,6}[ \t]+[^\n]*", re.MULTILINE)


def strip_markdown_headings(text: str) -> str:
    """A ``stance`` row's text without its markdown heading lines. Everything else is unchanged."""
    return _MARKDOWN_HEADING.sub(" ", str(text or ""))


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


def why_not(exc: BaseException) -> str:
    """Why a read of this check failed, in plain words, for the log and for whoever's write is held. Only names of tables and
    views are taken from the driver's text: the rest of it can quote a query."""
    code, text = getattr(exc, "pgcode", None), str(exc)
    if code == "42P01" or code == "3F000":
        name = m[1] if (m := re.search(r'relation "([\w.]+)" does not exist', text)) else "a table or view it reads"
        if name in OWN_VIEWS:
            return f"{OWN_VIEWS[name]} ({name}) is not in the database: apply {VIEWS_SQL_FILE}"
        return f"{name} is not in the database"
    if code == "42703":
        return "a table or view it reads is another version than this code: a column is missing"
    if code == "42501":
        name = m[2] if (m := re.search(r"permission denied for (table|view|schema|relation) (\w+)", text)) else "a table or view it needs"
        file = f": apply {VIEWS_SQL_FILE}" if f"orion_scope.{name}" in OWN_VIEWS else ""
        return f"this login may not read {name}{file}"
    if code == "55P03":
        return "a table it reads was locked by other work for more than 2 seconds"
    if code == "57014":
        return "the database took longer than 8 seconds to answer"
    if code is None and type(exc).__name__ == "OperationalError" or str(code)[:2] in ("08", "53", "57"):
        return "the database did not answer or refused the connection"
    if isinstance(exc, ImportError):
        return "this service has no Postgres driver"
    return f"the read failed ({type(exc).__name__})"


def run_digest(words: Sequence[str]) -> str:
    """What the database is given for one run of folded words. Not a mark: the key is added there."""
    return hashlib.sha256(" ".join(words).encode()).hexdigest()


def _best_run(sentence: str) -> Optional[str]:
    """For a long sentence that links cut up: its one run of SHINGLE_WORDS words with the most words outside a link, the first of
    those. None when the sentence has almost no word outside one (``PROSE_WORDS_TO_MARK``)."""
    words: List[str] = []
    prose: List[bool] = []
    for tok in _TOKEN.findall(sentence):
        new = fold_words(normalize(tok))
        words += new
        prose += [not _POINTER_TOKEN.search(tok)] * len(new)
    if sum(prose) < PROSE_WORDS_TO_MARK:
        return None
    whole, n = f" {' '.join(fold_words(normalize(sentence)))} ", SHINGLE_WORDS
    runs = [(sum(prose[i:i + n]), -i) for i in range(len(words) - n + 1) if f" {' '.join(words[i:i + n])} " in whole]
    count, at = max(runs, default=(0, 0))
    return " ".join(words[-at:n - at]) if count else None


def runs_to_mark(texts: Iterable[str]) -> List[str]:
    """The digest of every run to mark in ``texts``, sorted, so their order in the text is lost. Each is MARK_WORDS words long, whatever
    ORION_MESH_EDGE_SHINGLE_WORDS says today: a run of SHINGLE_WORDS words, or a sentence that is too short to hold one."""
    texts = list(texts)
    runs = set(MeshEdgeGuard.from_texts((("", t) for t in texts), shingle_n=SHINGLE_WORDS).shingles)
    for sentence in (s for t in texts for s in sentences(t)):
        whole = fold_words(normalize(sentence))
        if len(whole) < MIN_WORDS or any(len(seg) >= SHINGLE_WORDS for seg in prose_segments(sentence)):
            continue
        run = " ".join(whole) if len(whole) <= SHINGLE_WORDS else _best_run(sentence)
        runs |= {run} if run else set()
    return sorted(run_digest(run.split()) for run in runs)


def mark_spots(count: int) -> List[tuple[int, int]]:
    """(place, words) of every run that could be a mark in a text of ``count`` words."""
    return [(i, n) for n in MARK_WORDS for i in range(count - n + 1)]


@dataclass(frozen=True)
class TakenBack:
    """Whether an outgoing text, given as folded words, repeats what she took back. Never where: Orion can read what is left of a text
    (``orion_consult.pending_prompt``), and one blanked sentence among a thousand guesses would name the right one."""

    held: Callable[[Sequence[str]], bool]


_marks_here: Optional[TakenBack] = None


def marks_are_here(asked: Optional[TakenBack]) -> None:
    """Called once by Hub, the one process whose login may read the marks. Its filter then asks them in place."""
    global _marks_here
    _marks_here = asked


def ask_hub(folded: Sequence[str]) -> bool:
    """Hub's answer for one outgoing text: held or not. Raises ``MeshEdgeUnavailable`` when there is none. A long text goes in parts
    that overlap, so a run that stands across a cut is still seen."""
    if len(folded) < min(MARK_WORDS):
        return False
    if len(folded) > TEXT_WORDS:
        raise MeshEdgeUnavailable(f"what she took back could not be checked: the text is longer than {TEXT_WORDS} words. Send it in smaller parts")
    lap, until = max(MARK_WORDS) - 1, time.monotonic() + ASK_IN_ALL_SEC
    return any(_ask_hub_part(" ".join(folded[at:at + ASK_WORDS]), until) for at in range(0, max(1, len(folded) - lap), ASK_WORDS - lap))


def _ask_hub_part(words: str, until: float) -> bool:
    from orion.dig.body_move import hub_url

    request = urllib.request.Request(hub_url() + TAKEN_BACK_PATH, data=json.dumps({"words": words}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    why = "Hub gave an answer this check does not know"
    for tries_left in (1, 0):
        try:
            # No proxy: the words go to Hub on this machine and nowhere else.
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=max(0.1, min(ASK_TIMEOUT_SEC, until - time.monotonic()))) as resp:
                held = json.loads(resp.read()).get("held")
            if isinstance(held, bool):
                return held
        except urllib.error.HTTPError as exc:
            try:
                why = str(json.loads(exc.read())["detail"]["why"])     # Hub's own fixed words
            except Exception:  # noqa: BLE001
                why = {403: "Hub refused this caller", 404: "this Hub does not have the check yet"}.get(exc.code, f"Hub failed ({exc.code})")
        except (OSError, http.client.HTTPException) as exc:     # URLError and a timeout are OSErrors
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, ConnectionRefusedError) and tries_left:
                time.sleep(ASK_AGAIN_SEC)
                continue
            late = isinstance(reason, TimeoutError)
            why = ("Hub took too long" if late else "Hub did not answer") + (
                ". It may be starting again, which takes a few minutes: a later write asks again")
        except (ValueError, AttributeError):
            pass
        break
    logger.warning("mesh_edge_taken_back_not_checked why=%s", why)
    raise MeshEdgeUnavailable(f"what she took back could not be checked: {why}")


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
    taken_back: Optional[TakenBack] = None   # None: not loaded from the database (a test, the wiki part)
    # Her card answers and corrections alone, for the push check (orion/privacy/pre_push.py). ``find`` has them too.
    cards: Optional["MeshEdgeGuard"] = None
    card_words: int = 0   # rows read from orion_scope.juniper_card_words, for the load log

    @classmethod
    def from_texts(cls, items: Iterable[tuple[str, str]], *, min_words: int = MIN_WORDS,
                   shingle_n: Optional[int] = None) -> "MeshEdgeGuard":
        n = shingle_words() if shingle_n is None else max(0, int(shingle_n))
        phrases: dict[str, str] = {}
        shingles: dict[str, str] = {}
        rows = raw = 0
        for source, text in items:
            rows += 1
            if source.startswith("stance:"):
                text = strip_markdown_headings(text)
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
        if self.taken_back and self.taken_back.held(folded):
            hits.append(LeakHit(source=TAKEN_BACK_SOURCE, words=0))    # how much of it matched is not said
        return hits

    def quoted(self, text: str, limit: int = 3) -> List[str]:
        """The runs of words in ``text`` that matched, cut to twelve words, as they are compared ("the" reads as "a"). For the writer of ``text`` only, so they can
        find the place: never for a log or anything public. A match on what she took back is left out: it is reported without words."""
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

    def room_hits(self, text: str, room: Iterable[str]) -> List[LeakHit]:
        """``public_hits`` for a reply to a room of strangers. A chat match counts only when the matched words were not said in
        that room: the room's own lines are in the chat log too, and Orion may quote them back. The matched run itself must
        stand in one line of the room, so half a private sentence said there does not free the other half. Core pages,
        memories, her card answers and what she took back get no such exception."""
        if self.chat_unread:
            raise MeshEdgeUnavailable(self.chat_unread)
        hits = self.find(text)
        if self.chat:
            lines = [f" {' '.join(fold_words(normalize(line)))} " for line in room]
            folded = fold_words(normalize(text))
            hay = f" {' '.join(folded)} "

            def outside(run: str) -> bool:
                return not any(f" {run} " in line for line in lines)

            n = self.chat.shingle_n
            hits += [LeakHit(source=src, words=len(p.split())) for p, src in self.chat.phrases.items()
                     if f" {p} " in hay and outside(p)]
            hits += [LeakHit(source=src, words=n, kind="shingle") for i, src in self.chat._shingle_positions(folded)
                     if outside(" ".join(folded[i:i + n]))]
        return hits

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
        if any(h.source == TAKEN_BACK_SOURCE for h in hits):     # all of it: which part matched is not said (``TakenBack``)
            return marker, hits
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


def chat_guard(messages: Iterable[str], topics: Iterable[str], others: Iterable[str] = ()) -> MeshEdgeGuard:
    """Juniper's messages, and the ones ``others`` wrote, by whole sentence or run of words, like a memory, and each
    topic whole."""
    guard = MeshEdgeGuard.from_texts([*(("chat_paste" if len(m) > PASTE_CHARS else "chat_message", m) for m in messages),
                                      *(("chat_someone", m) for m in others)], min_words=SHINGLE_WORDS)
    for topic in topics:
        words = fold_words(normalize(topic))
        if len(words) >= TOPIC_WORDS:
            guard.phrases.setdefault(" ".join(words), "chat_topic")
    return guard


def _load_chat(cur: Any) -> MeshEdgeGuard:
    # The email and the consult wait for this too, and do not need it. The time limits are set in _load_sync.
    cur.execute(CHAT_MESSAGES_SQL)
    rows = cur.fetchall()
    messages = [str(r["text"] or "") for r in rows if r["hers"]]
    others = [str(r["text"] or "") for r in rows if not r["hers"]]
    if not rows:   # a view or a grant that hides rows, as for the names below
        raise MeshEdgeUnavailable("the chat log gave no messages")
    cur.execute(REVIEW_ASKS_SQL)
    messages += [str(r["text"] or "") for r in cur.fetchall()]
    cur.execute(CHAT_TOPICS_SQL)
    return chat_guard(messages, [str(r["text"] or "") for r in cur.fetchall()], others)


@contextmanager
def _reader(dsn: str, *, readonly: bool = True) -> Iterator[Any]:
    import psycopg2  # type: ignore
    import psycopg2.extras  # type: ignore

    conn = psycopg2.connect(dsn, connect_timeout=5)
    try:
        conn.set_session(readonly=readonly, autocommit=True)
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            # First, so every later read has them. A locked table then ends the read, and the writer holds: it never waits on.
            cur.execute("SET lock_timeout = '2s'")
            cur.execute("SET statement_timeout = '8s'")
            yield cur
    finally:
        conn.close()


def _told_names(cur: Any) -> List[str]:
    cur.execute(TOLD_NAMES_MAY_SQL)
    row = next(iter(cur.fetchall()), None)
    if not row or not row.get("there"):
        return []
    if not row.get("may"):
        logger.warning("mesh_edge_told_names_unread: this login may not read orion_someone_event, so a name that Orion replaced or took back is not guarded")
        return []
    cur.execute(TOLD_NAMES_SQL)
    return [str(r["text"] or "") for r in cur.fetchall()]


def _handles(cur: Any) -> List[str]:
    """None that can be read: then a handle that holds a name is held back, as before."""
    cur.execute(HANDLES_MAY_SQL)
    row = next(iter(cur.fetchall()), None)
    if not row or not row.get("may"):
        logger.info("mesh_edge_handles_unread: a public handle that holds a name is held back")
        return []
    cur.execute(HANDLES_SQL)
    return [str(r["text"] or "") for r in cur.fetchall()]


def _load_sync(dsn: str) -> MeshEdgeGuard:
    from orion.privacy.public_text import handle_marks, name_hashes

    with _reader(dsn) as cur:
        cur.execute(CORE_PAGES_SQL)
        items = [(str(r["concept_id"]), str(r["content"] or "")) for r in cur.fetchall()]
        cur.execute(GUARD_MEMORY_SQL)
        items.extend((str(r["source"]), str(r["text"] or "")) for r in cur.fetchall())
        cur.execute(CARD_WORDS_SQL)
        cards = [(str(r["source"]), str(r["text"] or "")) for r in cur.fetchall()]
        there_are_marks = any(source == MARKS_ROW for source, _ in cards)
        cards = [card for card in cards if card[0] != MARKS_ROW]
        items.extend(cards)
        # Read after her live words: what a Forget takes between two reads is still in one of them.
        taken_back = _marks_here or (TakenBack(ask_hub) if there_are_marks else None)
        cur.execute(PERSON_NAMES_SQL)
        labels = [str(r["text"] or "") for r in cur.fetchall()]
        labels += _told_names(cur)
        handles = _handles(cur)
        chat, chat_unread = None, ""
        try:
            chat = _load_chat(cur)
        except Exception as exc:  # noqa: BLE001 -- email and the consult do not need it; GitHub writes are held
            chat_unread = str(exc) if isinstance(exc, MeshEdgeUnavailable) else f"chat words not read: {why_not(exc)}"
            logger.warning("mesh_edge_chat_unread why=%s", chat_unread)
    guard = MeshEdgeGuard.from_texts(items)
    guard.card_words = len(cards)
    guard.taken_back = taken_back
    guard.cards = MeshEdgeGuard.from_texts(cards)
    guard.names = name_hashes(labels)
    guard.chat, guard.chat_unread = chat, chat_unread
    if chat:
        logger.info("mesh_edge_chat_loaded phrases=%d shingles=%d", len(chat.phrases), len(chat.shingles))
    # A label that gives no name ("Mail carrier") protects nobody: how many, never which.
    logger.info("mesh_edge_people labels=%d without_a_name=%d", len(labels), sum(not name_hashes([x]) for x in labels))
    if not guard.names:   # like an empty hashed list: a check that knows nobody checks nothing (a view or grant that hides rows)
        raise MeshEdgeUnavailable(f"the person table gave no names ({len(labels)} rows)")
    guard.names |= handle_marks(handles)
    return guard


OWN_WRITING_SQL = (
    "SELECT 'letter' AS source, note_md AS text FROM orion_day_letter WHERE coalesce(note_md, '') <> '' "
    "UNION ALL SELECT 'dream', narrative FROM dreams WHERE coalesce(narrative, '') <> '' "
    "UNION ALL SELECT 'want', words FROM orion_want_event WHERE coalesce(words, '') <> '' "
    "UNION ALL SELECT 'wonder_page', words FROM wonder_page")


def own_writing_guard(dsn: Optional[str] = None) -> MeshEdgeGuard:
    """Orion's letters, dreams, wants and wonder pages, by run of words. Only the push check of a coding session reads it: a line of a
    real letter was pasted into a test (PR #6110, 2026-12-31), and the other checks look for names there, not for prose."""
    try:
        with _reader(dsn if dsn is not None else resolve_dsn()) as cur:
            cur.execute(OWN_WRITING_SQL)
            rows = [(str(r["source"]), str(r["text"])) for r in cur.fetchall()]
    except Exception as exc:  # noqa: BLE001
        raise MeshEdgeUnavailable(f"Orion's letters were not read: {why_not(exc)}") from exc
    if not rows:
        raise MeshEdgeUnavailable("Orion's letters gave no rows")
    return MeshEdgeGuard.from_texts(rows, min_words=SHINGLE_WORDS)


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
        why = str(exc) if isinstance(exc, MeshEdgeUnavailable) else why_not(exc)
        logger.warning("mesh_edge_guard_load_failed err=%s load_ms=%d why=%s", type(exc).__name__, (time.monotonic() - started) * 1000, why)
        if isinstance(exc, MeshEdgeUnavailable):
            raise
        raise MeshEdgeUnavailable(why) from exc
    # card_words=0 after she has answered a card means the view hides rows: its words are then not guarded.
    # Size and cost of every (re)load, so growth of the guarded set is visible (thread cf5d4218097a).
    logger.info("mesh_edge_guard_loaded rows=%d sentences=%d phrases=%d shingles=%d load_ms=%d card_words=%d",
                guard.source_rows, guard.source_sentences, len(guard.phrases), len(guard.shingles),
                (time.monotonic() - started) * 1000, guard.card_words)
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
    run) or "other"; empty for a pass. Never raises."""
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
    "CARD_WORDS_SQL", "CORE_PAGES_SQL", "LeakHit", "MIN_WORDS", "MeshEdgeGuard", "MeshEdgeLeak", "MeshEdgeUnavailable",
    "REDACTION_MARKER", "SHINGLE_WORDS", "SHINGLE_WORDS_ENV_KEY", "check_outbound", "fold_words",
    "guard_texts_from_rows", "load_guard", "normalize", "prose_segments", "resolve_dsn", "sentences",
    "shingle_words", "strip_markdown_headings",
]
