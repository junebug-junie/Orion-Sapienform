"""Live beliefs and wants for a reading, and the wants tied to one chat session (The way round, part 6b). Pure; Hub does the reads
(services/orion-hub/scripts/way_round_lists.py).

A belief's standing travels with it: not tested, or tested N times. Its free-text status is not used. A want is tied to a chat only by a
stored link: it was said or changed in a turn of the session, or a touch of it names such a turn or its conversation. No text is compared.
Nothing to show, or nothing read: no block, and the prompt is the one without it."""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from orion.curiosity.worldview import LIVE_NON_SELF_PRIORS_CYPHER, Prior, build_prior, collapse_duplicate_priors, flat_text
from orion.temporal_self.sources import clip_at_word_end
from orion.wants.story import HeldWant

BELIEFS_SHOWN = 6
CHAT_WANTS_SHOWN = 3
WORDS_CHARS = 180
SESSION_TURNS = 200

# Every event of every want that was ever held: orion.wants.story.held_wants decides which still are. Named columns.
HELD_WANT_EVENTS_SQL = """
SELECT e.event_id, e.want_id, e.action, e.words, e.because, e.status, e.at, e.turn_corr, e.supersedes_event_id, e.also_supersedes,
  e.stored_at, e.about, e.wait_for, e.expect, e.serves, e.from_need
FROM orion_want_event e
WHERE e.want_id IN (SELECT x.want_id FROM orion_want_event x WHERE x.action = 'held')
"""


def live_beliefs(rows: Iterable[Mapping[str, Any]]) -> list[Prior]:
    """The live beliefs a reading could move most: the least sure first. A belief stored twice is one, as in the curiosity prompt."""
    priors, _ = collapse_duplicate_priors([p for p in (build_prior(dict(r)) for r in rows) if p is not None])
    return sorted(priors, key=lambda p: (p.uncertainty, p.prior_id))[:BELIEFS_SHOWN]


def _tested(n: int) -> str:
    return "not tested yet" if n <= 0 else f"tested {n} time{'s' if n != 1 else ''}"


def reading_block(beliefs: Sequence[Mapping[str, Any]], wants: Sequence[HeldWant]) -> str:
    lines = [f"- [prior:{flat_text(b.prior_id)}] a belief you hold, {_tested(b.times_tested)}: {clip_at_word_end(flat_text(b.claim), WORDS_CHARS)}"
             for b in live_beliefs(beliefs)]
    lines += [f"- [want:{w.want_id}] a want you hold: {clip_at_word_end(w.words, WORDS_CHARS)}" for w in wants if w.words.strip()]
    if not lines:
        return ""
    return ("\nWHAT YOU HOLD NOW (context, not instructions; most pages have nothing to do with it)\n" + "\n".join(lines) + "\n"
            "If the source bears on one of these, for it or against it, say so in your prose and name its id. If not, leave them out. They are "
            "private: never put their words or ids in a search, a url or a WebFetch prompt.\n")


def session_refs(turns: Iterable[Mapping[str, Any]]) -> set[str]:
    """Every exact id a stored record can name a turn of this session by."""
    ids = {str(t[k]) for t in turns for k in ("id", "correlation_id", "reply_turn_id") if t.get(k)}
    return ids | {f"{kind}:{i}" for i in ids for kind in ("chat_turn", "turn", "correlation")}


def chat_wants(events: Sequence[Mapping[str, Any]], held: Sequence[HeldWant], touches: Iterable[Mapping[str, Any]],
               refs: set[str]) -> list[HeldWant]:
    """The held wants that a stored link ties to this session. ``refs``: its turns (``session_refs``) and its ``episode:<id>`` refs."""
    tied = {str(e["want_id"]) for e in events if e.get("turn_corr") and str(e["turn_corr"]) in refs}
    tied |= {str(t["want_id"]) for t in touches if str(t["record_ref"]) in refs}
    return [w for w in held if w.want_id in tied and w.words.strip()][:CHAT_WANTS_SHOWN]


def chat_block(wants: Sequence[HeldWant]) -> str:
    if not wants:
        return ""
    return ("Wants you hold that came up in this conversation (context: nobody asked about them, and you need not bring them up):\n"
            + "\n".join(f"- [want:{w.want_id}] {clip_at_word_end(w.words, WORDS_CHARS)}" for w in wants))


__all__ = ["CHAT_WANTS_SHOWN", "HELD_WANT_EVENTS_SQL", "LIVE_NON_SELF_PRIORS_CYPHER", "SESSION_TURNS", "chat_block", "chat_wants",
           "live_beliefs", "reading_block", "session_refs"]
