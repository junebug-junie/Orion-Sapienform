"""What organs make of a thought that won attention, brought back to the contest as one candidate. Pure, plus read-only SQL.

Design: docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md step 5 (reactions rise). A reaction is never guessed
from words. It is one of two stored links:

* an organ's own output that cites, in ``experience_use``, a thought that won attention: a winner's ``attention_row``, a loop that
  held attention in the day before the cite, or an earlier reaction;
* a replicant's delivered ``challenge`` or ``refuse`` of an act of Prime's. ``support`` is no reaction: it would only repeat the
  thought. An answer that was not delivered stays out, because Prime was not told of it.

Prime is not an organ here. What Prime makes of a winner is what Prime decides.

Guards against an echo:

* a chain ends at REACTION_MAX_DEPTH, and an organ speaks once in ONE_THOUGHT_FOR about the thought that began it. The same thought
  can hold attention in many rows, so it is told by what was attended to, not by the row. That id is a hash of the subject's label,
  and many labels are fixed ("Juniper is talking"), so the time is short: two subjects in one conversation do count as one here;
* the reaction competes under its own source id, and ``evidence_refs`` holds nothing of the thought it answers. So it adds
  nothing to that thought's score, its dwell or its coalition. The parent is named in ``evidence`` only;
* it yields to Juniper: while her chat is eligible it does not win (``YIELDS_TO_CHAT``);
* a reaction competes for EVENT_ORIENTING_WINDOW_SEC after it is stored, fading, and not again once it has won.

``evidence`` travels on the winning loop (``provenance["world_evidence"]``) into ``substrate_attention_broadcast_log``. That is
how a later winner traces back: scripts/analysis/mind_reactions_and_feeling.py reads it.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Collection, Iterable, Mapping, Optional, Sequence

from orion.attention.world_first import EVENT_ORIENTING_WINDOW_SEC, chat_message_excerpt, chat_rate_reading
from orion.schemas.attention_candidate import REACTION_SOURCE_ID, AttentionCandidateV1

REACTION_EVIDENCE_KIND = "reaction"
REACTION_MAX_DEPTH = 2
READ_BACK = timedelta(days=8)  # the contest judges a source against its own 7 days
REACTION_RATE_WINDOW = timedelta(seconds=EVENT_ORIENTING_WINDOW_SEC)
ONE_THOUGHT_FOR = timedelta(hours=2)  # after this the same subject winning again is a new thought
WORDS_MAX = 200
THOUGHT_KINDS = frozenset({"attention_row", "attention_loop_raised"})
NOT_AN_ORGAN = frozenset({"prime"})
_IN_LABEL = re.compile(r"\[reaction ([0-9a-f]{8})\]")

# orion_scope: the view without a blind experiment's arm. These words can reach Orion.
# ``parent_label`` is null when the cited row is no thought that won: such a row is a reaction only through the chain.
# ``stored`` is false when what cited it is not a stored event, so it has no words to bring back. Some never become one (a
# ``thought_decision:`` of a chat or metacognition turn, a ``field_goal:``, a ``dream_carry:``). Others are only not stored yet, and a
# later read finds them. One that cites a winner is counted.
CITED_SQL = """
SELECT u.citing_organ AS organ, split_part(u.citing_ref, '|', 1) AS reaction_ref, greatest(u.cited_at, r.ingested_at) AS at,
       r.label AS words, r.event_id IS NOT NULL AS stored,
       p.event_id AS parent_ref, p.source_kind AS parent_kind, coalesce(a.attended_label, w.attended_label) AS parent_label,
       coalesce(a.attended_id, w.attended_id) AS attended_id
FROM experience_use u
LEFT JOIN orion_scope.temporal_self_event r ON r.event_id = split_part(u.citing_ref, '|', 1)
JOIN orion_scope.temporal_self_event p ON p.event_id = u.event_id
LEFT JOIN substrate_attention_schema a
  ON p.source_kind = 'attention_row' AND a.entry_id = p.source_ref AND a.attended_id IS NOT NULL
LEFT JOIN LATERAL (
  SELECT s.attended_label, s.attended_id FROM substrate_attention_schema s
  WHERE p.source_kind = 'attention_loop_raised' AND s.attended_id = p.subject_ref
    AND s.created_at <= u.cited_at AND s.created_at > u.cited_at - interval '24 hours'
  ORDER BY s.created_at DESC LIMIT 1) w ON true
WHERE u.cited_at > :since AND u.cited_at <= :now
ORDER BY at, reaction_ref, parent_ref
"""
REPLICA_SQL = """
SELECT event_id, ingested_at AS at, label, verdict, related_refs
FROM orion_scope.temporal_self_event
WHERE source_kind = 'replica_thought' AND ingested_at > :since AND ingested_at <= :now
ORDER BY ingested_at, event_id
"""
# What already won, from the attention rows, so that a restart does not let one reaction win twice. The label names it.
WON_SQL = r"""
SELECT substring(attended_label from '\[reaction ([0-9a-f]{8})\]') AS short
FROM substrate_attention_schema
WHERE process = 'substrate_attention' AND created_at > :recent AND attended_label LIKE '%[reaction %'
"""
WON_BACK = 2 * REACTION_RATE_WINDOW  # a reaction competes for one such window


@dataclass(frozen=True)
class Cited:
    """One stored link: this organ's output rests on that row."""

    organ: str
    reaction_ref: str
    at: datetime
    words: str
    parent_ref: str
    parent_kind: str
    parent_label: Optional[str] = None
    attended_id: Optional[str] = None  # the same in every row of one thought
    stored: bool = True  # False: the output is no stored event (yet), so there are no words of it to read


@dataclass(frozen=True)
class Reaction:
    reaction_ref: str
    organ: str
    at: datetime
    words: str
    parent_ref: str
    root_ref: str
    depth: int
    thought: str  # what the chain is about: the attended_id, or root_ref when it has none

    @property
    def short(self) -> str:
        return hashlib.sha256(self.reaction_ref.encode()).hexdigest()[:8]

    @property
    def label(self) -> str:
        """Its loop id is a hash of this, so each reaction is a loop of its own, and an attention row that names it can be
        followed back to it."""
        return f"{self.organ} answered a thought that won attention [reaction {self.short}]"


@dataclass(frozen=True)
class Reactions:
    found: tuple[Reaction, ...] = ()
    left_out: dict[str, int] = field(default_factory=dict)  # why -> how many
    won: frozenset[str] = frozenset()  # ``short`` of those that attention rows say have won
    read: dict[str, int] = field(default_factory=dict)  # source -> rows read, so that 0 read is not 12 read and none usable

    @property
    def said(self) -> str:
        """The whole funnel in one line. It is the reason an empty candidate gives, so it is in every stored contest row."""
        read = ", ".join(f"{n} {what}" for what, n in sorted(self.read.items())) or "nothing"
        left = ", ".join(f"{n} {why}" for why, n in sorted(self.left_out.items())) or "none"
        return f"read {read} in {READ_BACK.days} days; reactions: {len(self.found)}; left out: {left}"


def cited_from_rows(rows: Iterable[Mapping[str, Any]]) -> list[Cited]:
    return [Cited(str(r["organ"]), str(r["reaction_ref"]), r["at"], str(r["words"] or ""), str(r["parent_ref"]),
                  str(r["parent_kind"]), r["parent_label"], r["attended_id"], bool(r["stored"])) for r in rows]


# The words of services/orion-mind/app/replica_loop.py reply_close_note, after "woke: ... (act <Prime's act>) | ".
_REPLY = re.compile(r"\(act act_\w+\).*answered Prime's \w+ \S+: (support|challenge|refuse|no answer made)")
_REPLIED = re.compile(r"\(act (act_\w+)\).*answered Prime's \w+ (\S+): (challenge|refuse), delivered")


def replica_objections(rows: Iterable[Mapping[str, Any]]) -> list[Cited]:
    """Two events make one answer: the reply thought says it was delivered and to which act, the answer holds the reason."""
    delivered: dict[str, str] = {}
    answers: list[tuple[Mapping[str, Any], str]] = []
    for r in rows:
        label = str(r["label"] or "")
        if m := _REPLIED.search(label):
            delivered[m.group(2)] = m.group(1)
        elif r["verdict"] in ("challenge", "refuse"):
            answers += [(r, ref.partition(":")[2]) for ref in r["related_refs"] or [] if not ref.startswith("act:")]
    return [Cited("curiosity.replica", str(r["event_id"]), r["at"], str(r["label"]).split(" | ")[0], f"act:{delivered[target]}",
                  "prime_act", "an act of Prime's") for r, target in answers if target in delivered]


def replies_unread(rows: Iterable[Mapping[str, Any]]) -> int:
    """Reply thoughts whose sentence these patterns do not know. Above 0, the replicant lane is blind and not silent. A thought that
    failed or was cut short said nothing, so it is not one of them."""
    labels = [str(r["label"] or "") for r in rows]
    return sum(1 for s in labels if s.startswith("woke:") and not _REPLY.search(s) and " | failed: " not in s and " | preempted: " not in s)


def build_reactions(cited: Sequence[Cited], *, unread: int = 0, won: Iterable[Optional[str]] = (), read: Optional[Mapping[str, int]] = None) -> Reactions:
    """The chains. One output is one reaction, to the furthest along of the thoughts it cites, so that naming the first one as well
    does not start the count again. What an output is left out for is counted."""
    left: Counter[str] = Counter({"replica_reply_unread": unread} if unread else {})
    by_ref: dict[str, Reaction] = {}
    by_short: dict[str, Reaction] = {}
    outputs: dict[str, list[Cited]] = {}
    heard: dict[tuple[str, str], datetime] = {}  # (the thought a chain is about, an organ) -> when it last spoke about it
    for c in sorted(cited, key=lambda c: (c.at, c.reaction_ref, c.parent_ref)):
        outputs.setdefault(c.reaction_ref, []).append(c)
    for ref, links in outputs.items():
        first = links[0]
        if first.organ in NOT_AN_ORGAN:
            left["prime"] += 1
            continue
        options: list[tuple[int, str, str, str]] = []
        for c in links:
            named = _IN_LABEL.search(c.parent_label or "")
            parent = by_short.get(named.group(1)) if named else by_ref.get(c.parent_ref)
            if parent is not None:
                options.append((parent.depth + 1, parent.reaction_ref, parent.root_ref, parent.thought))
            elif c.parent_label and not named:
                options.append((1, c.parent_ref, c.parent_ref, c.attended_id or c.parent_ref))
        if not options:
            left["cites_no_winner"] += 1
            continue
        if not first.stored:
            left["no_stored_event"] += 1
            continue
        depth, parent_ref, root_ref, thought = max(options)
        at, last = max(c.at for c in links), heard.get((thought, first.organ))
        if depth > REACTION_MAX_DEPTH:
            left["too_deep"] += 1
        elif last is not None and at - last < ONE_THOUGHT_FOR:
            left["same_organ_again"] += 1
        elif not any(ch.isalpha() for ch in first.words):
            left["no_words"] += 1
        else:
            words, _ = chat_message_excerpt(first.words, WORDS_MAX)
            reaction = Reaction(ref, first.organ, at, words, parent_ref, root_ref, depth, thought)
            heard[(thought, first.organ)] = at
            by_ref[ref] = by_short[reaction.short] = reaction
    return Reactions(tuple(sorted(by_ref.values(), key=lambda r: (r.at, r.reaction_ref))), dict(left), frozenset(w for w in won if w), dict(read or {}))


def reaction_candidate(
    reactions: Optional[Reactions], *, now: datetime, won: Collection[str] = (), absent_reason: Optional[str] = None,
) -> AttentionCandidateV1:
    """The newest reaction that has not won yet. ``reactions`` None: they could not be read, which is not the same as none."""
    times = [r.at for r in reactions.found if r.at <= now] if reactions else []
    magnitude, middle = chat_rate_reading(times, now=now, window=REACTION_RATE_WINDOW, min_turns=1)
    base: dict[str, Any] = dict(candidate_id=f"attention-candidate:{REACTION_SOURCE_ID}", source_id=REACTION_SOURCE_ID,
                                source_kind="external", value_kind="count", evidence_refs=[REACTION_SOURCE_ID])
    if reactions is None:
        return AttentionCandidateV1(**base, label="reactions unavailable", unusualness=magnitude, absent=True,
                                    absent_reason=absent_reason or "reactions could not be read")
    fresh = [r for r in reactions.found if now - REACTION_RATE_WINDOW < r.at <= now]
    waiting = [r for r in fresh if r.reaction_ref not in won and r.short not in reactions.won]
    if not waiting:
        if magnitude.band == "insufficient_history":  # they were read, and a week without one is a reading: none. Not a missing one.
            magnitude = magnitude.model_copy(update={"band": "quiet"})
        return AttentionCandidateV1(**base, label="no new reaction", unusualness=magnitude, rank_percentile=middle,
                                    not_eligible_reason=f"{'each new reaction has won once' if fresh else 'no new reaction'}: {reactions.said}")
    r = waiting[-1]
    return AttentionCandidateV1(
        **base, label=r.label, unusualness=magnitude.model_copy(update={"age_sec": round((now - r.at).total_seconds(), 3)}),
        rank_percentile=middle, observed_at=r.at, event_window_sec=EVENT_ORIENTING_WINDOW_SEC,
        evidence={"kind": REACTION_EVIDENCE_KIND, "reaction_ref": r.reaction_ref, "parent_ref": r.parent_ref, "root_ref": r.root_ref,
                  "depth": r.depth, "organ": r.organ, "words": r.words})


__all__ = ["CITED_SQL", "Cited", "ONE_THOUGHT_FOR", "READ_BACK", "REACTION_EVIDENCE_KIND", "REACTION_MAX_DEPTH", "REACTION_SOURCE_ID", "REPLICA_SQL",
           "WON_BACK", "WON_SQL", "Reaction", "Reactions", "build_reactions", "cited_from_rows", "reaction_candidate", "replica_objections", "replies_unread"]
