"""The day dream's deterministic half: parse the turn's answer, check every ref, build the memories, grade.

Design: docs/superpowers/specs/2026-11-17-nightly-day-dream-design.md, Patch 2. Contract:
orion/schemas/dream_day.py. Caller: services/orion-durable-runs/app/dream_day_graph.py (``persist``). Pure:
the one DB read (resolving refs) is the caller's, through ``RESOLVE_SQL``.

Rules, all code:

* **Parse.** The reply's LAST answer-shaped JSON object is the answer (``looks_like_answer``), fenced or not, with
  prose after it or not. No
  answer at all is a failed turn attempt (the caller raises). A malformed item is dropped and counted; it
  never sinks the whole answer.
* **Every ref must resolve.** An item (memory, plan item, the day paragraph) with a ref of an unsupported
  kind, or one that does not resolve, is dropped and counted. A memory and a ``new`` concern need at least
  one ref; a ``keep``/``drop`` needs a reason and a held ``concern_id``, and its refs (if any) must resolve.
* **At most 5 memories** (``DREAM_DAY_MAX_MEMORIES``) and **at most 1 new concern**: the rest are counted. The
  cap is applied before the grounding gate on purpose: only the first 5 are judged, and an unsupported one still
  uses its slot (fail-closed; the judge's calls stay bounded inside the hold).
* **The grounding gate** (bottom of this module): only a memory the local judge says its records show is written.
* **Memories go through orion.memory.episode.validate** (statement length, duplicates, voice/channel,
  stakes, names Juniper never said), with each resolved ref's own text as its evidence. Voice is
  ``orion_thought`` (Orion's own), channel ``dream``. Ids are deterministic from (day, index), so a replayed
  persist writes nothing twice.
* **Grading.** ``produced`` only when at least one memory was written; otherwise "no lasting trace".
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Iterable, Iterator, Mapping, Optional
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from orion.memory.episode.validate import (
    MEMORY_ID_NAMESPACE, EpisodeTurn, ValidationResult, VerifiedEvidence, validate_distillation,
)
from orion.schemas.dream_day import (
    DREAM_DAY_MAX_MEMORIES, DREAM_DAY_MAX_NEW_CONCERNS, DREAM_DAY_PROMPT_VERSION, DREAM_DAY_PURPOSES,
    DREAM_DAY_READ_REF_KIND, DREAM_DAY_TEXT_MAX, DreamDayAnswerV1, DreamDayMemoryV1, DreamDayParagraphV1,
    DreamDayPlanItemV1, split_ref,
)
from orion.schemas.memory_episode import DistilledMemoryV1, DistillEvidenceV1, EpisodeDistillationV1
from orion.schemas.said import SPEAKER_ORION, words_are_junipers_sql

ZONE = ZoneInfo("America/Denver")
NO_TRACE_NOTE = "no lasting trace"
# How much of a resolved record's text is kept as a memory's evidence quote.
EVIDENCE_CHARS = 500
EVIDENCE_SOURCE_KIND = "dream_ref"

_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n\s*```", re.S | re.I)

# One SELECT per ref kind: (ref id) -> ``text``, the record's short text (what a memory's stored evidence quote
# and the validator's names check read, unchanged since Patch 2), and ``detail``, the rest of the record the
# grounding judge also reads (``resolve_refs(..., full=True)``: text + " " + detail). Every query reads ids only
# from the ``ids`` array parameter. ``chat`` and ``chat_turn`` both open a chat_history_log row by id or
# correlation id. Every detail is cut in SQL, so one huge row never floods the judge's prompt.
#
# Live 2026-11-24 (every ref cited across the dream_day.grounding verdicts, plans and day paragraphs so far):
# experience:gpu_wait 16, dream_cycle 14, experience:curiosity_run 14, act 5, experience:vision_percept 5,
# experience:retro_play 5, harness_turn_trace 4, experience:dream_cycle 3, experience:consolidation_window_close 3,
# experience:office_session 2, experience:chat_turn 2, dream_hypothesis 2. Four nights (11-18, 11-20..22) had all
# 5 memories refused because the cited record did not carry the fact. What each kind gives:
#   experience          text: source_kind: label [verdict]
#                       detail (EXPERIENCE_DETAIL_CHARS): when it happened (temporal_self_event.occurred_at, Denver),
#                       the event's payload_json, and for the kinds whose payload is only counters, the record's
#                       own words from its source table:
#                         curiosity_run   what the run found: substrate_durable_run_state.detail->>'finding_text'
#                                         of the run's curiosity.investigate ``finish`` row (run_id = source_ref);
#                                         the payload only says {"arm", "n_moved", ...}
#                         vision_percept  the caption: vision_events.narrative and which camera (stream_id), by
#                                         event_id = source_ref; the payload only lists entities
#                         chat_turn       the turn's words: chat_history_log prompt/response by id = source_ref;
#                                         the payload only names the speaker
#                       (gpu_wait, retro_play, office_session and dream_cycle payloads already carry their facts.)
#                       A prime_thought's list of what else was waiting (``wake_also``, up to 2,400 characters of ids) and
#                       its two counts are left out: they say nothing the thought did, and the list would crowd out the
#                       other cited records (issue #5321). Why it woke stays. Only prime_thought has these keys.
#   act                 text: actor verb object: outcome note           detail: none
#   dream_cycle         text: trigger, status, link count, the note
#                       detail: when it started (Denver) and how many pairs it declined (dream_cycle.no_link_count)
#   dream_hypothesis    text: the claim because why                     detail: none
#   harness_turn_trace  text: the turn's workflow and time   detail: its final reply (run_artifact.final_text). A
#                       reminiscence hop's reply is only its save receipt ("reminisce <hop> saved rm:..."): the
#                       store swaps in the saved hop's note from the reminiscence ledger (#3739, judge only:
#                       app/dream_day_receipts.py)
#   chat_turn           text: the prompt, with who it is from, and Orion's response, 300 characters each
#                       detail: the same turn up to 1,000 characters each
#   dream_day_read      text: which night's `dig dream-day` read it is  detail: the roundup's count lines it printed
#                       (dream_day.read->>'totals' for a stored night; the run's own checkpointed totals file
#                       before its row exists, ``totals_resolved``)
EXPERIENCE_DETAIL_CHARS = 3000
TURN_DETAIL_CHARS = 2400
REF_TEXT_CHARS = 6500
_DENVER_AT = "to_char({col} AT TIME ZONE 'America/Denver', 'YYYY-MM-DD HH24:MI') || ' Denver'"
# Who a chat turn's prompt is from. A turn Orion started has no one's words in it.
_WHO = (f"CASE WHEN {words_are_junipers_sql('c')} THEN 'Juniper' WHEN c.speaker = '{SPEAKER_ORION}' THEN 'No one' "
        "ELSE 'Someone, not known to be Juniper' END || ': '")
# After Orion's words in a turn from a CallSyne room: Hub stores a reply before the bridge posts it, and the post can fail. The
# bridge's rows say what became of it. Nothing for a reply that arrived, and for every other turn.
_ROOM_GOT_IT = (
    "CASE WHEN c.speaker LIKE 'callsyne:%%' AND NOT EXISTS (SELECT 1 FROM external_room_messages m "
    "WHERE m.correlation_id = c.correlation_id AND m.delivery_ok) THEN CASE WHEN EXISTS (SELECT 1 FROM external_room_messages m "
    "WHERE m.correlation_id = c.correlation_id AND m.skip_reason = 'post_failed') "
    "THEN ' (never posted: CallSyne refused it, and nobody in the room got this reply)' "
    "ELSE ' (it is not known whether the room got this reply)' END ELSE '' END")
RESOLVE_SQL: dict[str, str] = {
    "experience": (
        "SELECT e.event_id AS id, coalesce(e.source_kind, '') || ': ' || coalesce(e.label, '') "
        "|| coalesce(' [' || e.verdict || ']', '') AS text, left(concat_ws(' ', "
        "'at ' || " + _DENVER_AT.format(col="e.occurred_at") + " || ';', coalesce((CASE WHEN jsonb_typeof(e.payload_json) = 'object' THEN e.payload_json - ARRAY['wake_also', 'wake_also_cut', 'wake_dropped'] ELSE e.payload_json END)::text, ''), "
        "CASE e.source_kind "
        "WHEN 'curiosity_run' THEN (SELECT 'what the run found: ' || (s.detail->>'finding_text') "
        "FROM substrate_durable_run_state s WHERE s.run_id = e.source_ref AND s.workflow = 'curiosity.investigate' "
        "AND s.node = 'finish' ORDER BY s.created_at DESC LIMIT 1) "
        "WHEN 'vision_percept' THEN (SELECT 'camera ' || CASE v.stream_id WHEN 'cam0' THEN 'cam0 (the office camera)' "
        "ELSE coalesce(v.stream_id, '?') END || ' saw: ' || coalesce(v.narrative, '') "
        "FROM vision_events v WHERE v.event_id = e.source_ref) "
        "WHEN 'chat_turn' THEN (SELECT 'the turn: ' || " + _WHO + " || left(coalesce(c.prompt, ''), 1000) || ' / Orion: ' "
        "|| left(coalesce(c.response, ''), 1000) || " + _ROOM_GOT_IT + " FROM chat_history_log c WHERE c.id = e.source_ref) END), "
        f"{EXPERIENCE_DETAIL_CHARS}) AS detail FROM temporal_self_event e WHERE e.event_id = ANY(%s)"),
    "act": "SELECT act_id AS id, actor || ' ' || verb || ' ' || coalesce(object_ref, '') "
           "|| coalesce(': ' || split_part(outcome_note, ' | wake_data: ', 1), '') AS text, '' AS detail FROM grammar_acts WHERE act_id = ANY(%s)",
    "dream_cycle": "SELECT cycle_id AS id, 'sleep ' || coalesce(trigger, '') || ' ' || status || ', '"
                   " || coalesce(hypothesis_count, 0) || ' links: ' || coalesce(cycle_json->>'note', '') AS text, "
                   "'started ' || " + _DENVER_AT.format(col="started_at") + " || '; ' || coalesce(no_link_count, 0) "
                   "|| ' pair(s) declined' AS detail FROM dream_cycle WHERE cycle_id = ANY(%s)",
    "dream_hypothesis": "SELECT hypothesis_id AS id, coalesce(claim, '') || ' because ' || coalesce(why, '') AS text, "
                        "'' AS detail FROM dream_hypothesis WHERE hypothesis_id = ANY(%s)",
    "harness_turn_trace": "SELECT correlation_id AS id, 'harness turn ' || coalesce(workflow, 'chat') || ' at ' "
                          "|| created_at::text AS text, coalesce("
                          # A CallSyne turn's final_text is the draft from before the check. What was let out is in the chat row, and
                          # the check may have taken something out of it. No chat row: held back, or a dry run.
                          "CASE WHEN workflow = 'callsyne' THEN (SELECT 'reply to a CallSyne room, as the check let it out: ' "
                          f"|| left(c.response, {TURN_DETAIL_CHARS}) || " + _ROOM_GOT_IT + " FROM chat_history_log c "
                          "WHERE c.correlation_id = harness_turn_trace.correlation_id LIMIT 1) END, "
                          "CASE workflow WHEN 'callsyne' THEN 'draft for a CallSyne room, held back and never said to anyone: ' "
                          "WHEN 'callsyne_dry_run' THEN 'draft from a CallSyne dry run: nobody in the room got it, by plan: ' "
                          "ELSE 'reply: ' END || "
                          f"left(run_artifact->>'final_text', {TURN_DETAIL_CHARS}), '') "
                          "AS detail FROM harness_turn_trace WHERE correlation_id = ANY(%s)",
    "chat_turn": "SELECT x.id, x.text, x.detail FROM (SELECT unnest(ARRAY[c.id, c.correlation_id]) AS id, "
                 + _WHO + " || left(coalesce(c.prompt, ''), 300) || ' / Orion: ' || left(coalesce(c.response, ''), 300) || "
                 + _ROOM_GOT_IT + " AS text, 'full turn: ' || " + _WHO + " || left(coalesce(c.prompt, ''), 1000) || ' / Orion: ' "
                 "|| left(coalesce(c.response, ''), 1000) || " + _ROOM_GOT_IT + " AS detail "
                 "FROM chat_history_log c WHERE c.id = ANY(%s) OR c.correlation_id = ANY(%s)) x",
    # A stored night only (the row's ``read`` carries the totals since PR dream-day-citable-facts). The run itself
    # resolves its own night from its checkpoint (``totals_resolved``): its row does not exist yet.
    "dream_day_read": "SELECT day::text AS id, 'dig dream-day ' || day::text || ' (my read of that day, at ' "
                      "|| coalesce(read->>'totals_read_at', '?') || ')' AS text, read->>'totals' AS detail "
                      "FROM dream_day WHERE day::text = ANY(%s) AND coalesce(read->>'totals', '') <> ''",
}
REF_KIND_ALIASES = {"chat": "chat_turn"}


def day_window(day: date) -> tuple[datetime, datetime]:
    """[start, end) of the Denver day ``day`` as aware UTC instants (DST-correct: built in Denver time)."""
    lo = datetime.combine(day, time(0), tzinfo=ZONE)
    hi = datetime.combine(day + timedelta(days=1), time(0), tzinfo=ZONE)
    return lo.astimezone(timezone.utc), hi.astimezone(timezone.utc)


def night_window(night: date, start_hour: int, end_hour: int) -> tuple[datetime, datetime]:
    """[start, end) of the run window on the Denver date ``night`` (it reads the day before)."""
    lo = datetime.combine(night, time(start_hour), tzinfo=ZONE)
    hi = datetime.combine(night, time(end_hour), tzinfo=ZONE)
    return lo.astimezone(timezone.utc), hi.astimezone(timezone.utc)


def canonical_ref(raw: Any) -> Optional[str]:
    """``kind:id`` with the kind's alias folded (``chat:x`` -> ``chat_turn:x``), or None for a non-ref."""
    parts = split_ref(raw)
    if parts is None:
        return None
    kind, rid = parts
    return f"{REF_KIND_ALIASES.get(kind, kind)}:{rid}"


# --------------------------------------------------------------------------- the night's own read (totals)
#
# Live 2026-11-22: "75 gpu waits", "3,220 experiences", "hub.promise 3": a memory stated a day's count and cited
# one gpu_wait row, which cannot show a total. The roundup `dig dream-day` prints carries those counts (its organ
# lines: "body: 226 experiences (body_binding 131, gpu_wait 75, ...)"). The dig keeps its count lines beside the
# read receipt; the run checkpoints them; a memory cites them as ``dream_day_read:<day>``.

TOTALS_CHARS = 6000
# A roundup line that quotes one record ("\"retro play: ...\" [experience:...]") or one cite ("cited from body:
# ...") is not a count: that record is citable on its own, so it stays out of the totals.
_QUOTE_LINE_RE = re.compile(r'^\s*("|cited from )')


def totals_ref(day: date | str) -> str:
    return f"{DREAM_DAY_READ_REF_KIND}:{day if isinstance(day, str) else day.isoformat()}"


def totals_text(roundup_lines: Iterable[str], extra: Iterable[str] = ()) -> str:
    """The roundup's count lines (every line that does not quote one record), then ``extra`` (the digs count),
    cut at whole lines to ``TOTALS_CHARS``. Deterministic: the same roundup gives the same text."""
    out: list[str] = []
    used = 0
    for line in [*(l for l in roundup_lines if not _QUOTE_LINE_RE.match(str(l))), *extra]:
        line = " ".join(str(line).split())
        if not line:
            continue
        if used + len(line) + 1 > TOTALS_CHARS:
            out.append("(more count lines cut)")
            break
        out.append(line)
        used += len(line) + 1
    return "\n".join(out)


def totals_resolved(day: date, totals: Optional[Mapping[str, Any]], *, full: bool) -> dict[str, str]:
    """{``dream_day_read:<day>``: text} from THIS run's checkpointed totals (``DreamDayTotalsV1`` json), or {} when the
    run has none (an older dig, a missing file): the ref then does not resolve and its item is dropped. ``full``:
    with the count lines (the judge); otherwise the short text alone (the stored evidence quote)."""
    if not totals or str(totals.get("day")) != day.isoformat() or not str(totals.get("text") or "").strip():
        return {}
    text = f"dig dream-day {day.isoformat()} (my read of that day, at {totals.get('read_at')})"
    return {totals_ref(day): f"{text} {totals['text']}" if full else text}


# --------------------------------------------------------------------------- parse


_DECODER = json.JSONDecoder()
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")


def _json_objects(text: str) -> Iterator[dict]:
    """Every JSON object the reply holds, LAST first: one decode attempt at each '{', so a fence (with or without
    ``json``, the fence on the object's own line or not), prose after the block, an unclosed brace in the prose
    before it, or a second fenced block of another language never hides the answer."""
    text = text or ""
    i = text.rfind("{")
    while i >= 0:
        try:
            obj, _ = _DECODER.raw_decode(text, i)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            yield obj
        i = text.rfind("{", 0, i)


def looks_like_answer(obj: Any) -> bool:
    """An answer object, not any dict that happens to share a key: ``memories`` or ``plan`` as a list, or ``day`` as
    a paragraph object or a paragraph string. The read receipt (``{"day": "2026-11-19", "read_at": ...}``), which a
    turn may print with ``cat``, is not an answer."""
    if not isinstance(obj, dict):
        return False
    if "<one sentence" in json.dumps(obj) or "<what the day was" in json.dumps(obj):  # the prompt's template echoed
        return False
    if isinstance(obj.get("memories"), list) or isinstance(obj.get("plan"), list):
        return True
    day = obj.get("day")
    if isinstance(day, dict):
        return "text" in day
    return isinstance(day, str) and len(day.strip()) >= 20 and not _DATE_RE.match(day.strip())


@dataclass
class ParsedAnswer:
    answer: DreamDayAnswerV1
    malformed: int = 0     # items whose shape was wrong (dropped before any ref check)


def parse_answer(text: str) -> Optional[ParsedAnswer]:
    """The answer the reply ends with, or None when it holds no JSON object with any of the three parts."""
    for obj in _json_objects(text):
        if not looks_like_answer(obj):
            continue
        malformed = 0
        memories, plan = [], []
        for item in obj.get("memories") or []:
            try:
                memories.append(DreamDayMemoryV1.model_validate(item))
            except ValidationError:
                malformed += 1
        for item in obj.get("plan") or []:
            try:
                plan.append(DreamDayPlanItemV1.model_validate(item))
            except ValidationError:
                malformed += 1
        day = None
        raw_day = obj.get("day")
        if isinstance(raw_day, str) and raw_day.strip():
            raw_day = {"text": raw_day, "refs": obj.get("day_refs") or []}
        if raw_day:
            try:
                day = DreamDayParagraphV1.model_validate(raw_day)
            except ValidationError:
                malformed += 1
        return ParsedAnswer(DreamDayAnswerV1(memories=memories, plan=plan, day=day), malformed)
    return None


def answer_refs(answer: DreamDayAnswerV1) -> list[str]:
    """Every distinct canonical ref the answer cites (the ones to resolve)."""
    refs: list[str] = []
    items = [*answer.memories, *answer.plan, *([answer.day] if answer.day else [])]
    for item in items:
        for r in item.refs:
            c = canonical_ref(r)
            if c and c not in refs:
                refs.append(c)
    return refs


def refs_by_kind(refs: Iterable[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for r in refs:
        kind, _, rid = r.partition(":")
        out.setdefault(kind, []).append(rid)
    return out


# --------------------------------------------------------------------------- the ref check


@dataclass
class CheckedMemory:
    statement: str
    purpose: str
    refs: list[str]


@dataclass
class RefCheck:
    memories: list[CheckedMemory] = field(default_factory=list)
    plan: list[dict[str, Any]] = field(default_factory=list)
    day_text: Optional[str] = None
    day_refs: list[str] = field(default_factory=list)
    day_cut: bool = False
    items_dropped: int = 0
    refs_dropped: int = 0
    memories_over_cap: int = 0
    plan_rejected: int = 0
    malformed: int = 0
    reasons: list[str] = field(default_factory=list)

    @property
    def kept(self) -> int:
        return sum(1 for p in self.plan if p["action"] == "keep")

    @property
    def dropped(self) -> int:
        return sum(1 for p in self.plan if p["action"] == "drop")

    @property
    def new(self) -> int:
        return sum(1 for p in self.plan if p["action"] == "new")


def _item_refs(raw_refs: Iterable[str], resolved: Mapping[str, str]) -> tuple[list[str], int]:
    """(canonical refs, how many did not resolve or are not a supported kind)."""
    good, bad = [], 0
    for r in raw_refs:
        c = canonical_ref(r)
        if c is None or c not in resolved:
            bad += 1
            continue
        if c not in good:
            good.append(c)
    return good, bad


def check_answer(parsed: ParsedAnswer, resolved: Mapping[str, str], held_concern_ids: Iterable[str]) -> RefCheck:
    """Drop every item with an unresolved ref (counted), cap memories and new concerns, keep the rest.
    ``resolved``: canonical ref -> the record's text, for the refs that resolved."""
    out = RefCheck(malformed=parsed.malformed)
    held = set(held_concern_ids)
    answer = parsed.answer

    for m in answer.memories:
        refs, bad = _item_refs(m.refs, resolved)
        if bad or not refs:
            out.items_dropped += 1
            out.refs_dropped += bad
            out.reasons.append("memory_unresolved_ref" if bad else "memory_without_ref")
            continue
        if len(out.memories) >= DREAM_DAY_MAX_MEMORIES:
            out.memories_over_cap += 1
            continue
        purpose = m.purpose if m.purpose in DREAM_DAY_PURPOSES else "happened"
        out.memories.append(CheckedMemory(statement=" ".join(m.statement.split()), purpose=purpose, refs=refs))

    seen_concerns: set[str] = set()
    for p in answer.plan:
        refs, bad = _item_refs(p.refs, resolved)
        if bad:
            out.items_dropped += 1
            out.refs_dropped += bad
            out.reasons.append("plan_unresolved_ref")
            continue
        if not p.reason.strip():
            out.plan_rejected += 1
            out.reasons.append("plan_without_reason")
            continue
        if p.action == "new":
            if not refs or not (p.gist or "").strip():
                out.plan_rejected += 1
                out.reasons.append("new_without_ref_or_gist")
                continue
            if out.new >= DREAM_DAY_MAX_NEW_CONCERNS:
                out.plan_rejected += 1
                out.reasons.append("second_new_concern")
                continue
            out.plan.append({"action": "new", "gist": " ".join(p.gist.split()), "reason": p.reason.strip(),
                             "refs": refs})
            continue
        cid = (p.concern_id or "").strip()
        if cid not in held or cid in seen_concerns:
            out.plan_rejected += 1
            out.reasons.append("plan_unknown_or_repeated_concern")
            continue
        seen_concerns.add(cid)
        out.plan.append({"action": p.action, "concern_id": cid, "reason": p.reason.strip(), "refs": refs})

    if answer.day is not None:
        refs, bad = _item_refs(answer.day.refs, resolved)
        if bad:
            out.items_dropped += 1
            out.refs_dropped += bad
            out.reasons.append("day_unresolved_ref")
        else:
            text = " ".join(answer.day.text.split())
            if len(text) > DREAM_DAY_TEXT_MAX:
                text, out.day_cut = text[:DREAM_DAY_TEXT_MAX - 1].rsplit(" ", 1)[0] + "…", True
            out.day_text, out.day_refs = text, refs
    return out


# --------------------------------------------------------------------------- memories


def dream_episode_id(day: date) -> str:
    return f"dream_day:{day.isoformat()}"


def dream_memory_id(day: date, index: int) -> str:
    """Deterministic from (day, index): a replayed persist of the same night mints the same ids."""
    return str(uuid.uuid5(MEMORY_ID_NAMESPACE, f"dream_day|{day.isoformat()}|{index}"))


def build_memories(check: RefCheck, resolved: Mapping[str, str], day: date, *,
                   known_referents: Iterable[str] = ()) -> ValidationResult:
    """The checked memories through orion.memory.episode.validate, with each ref's own text as its evidence.

    Each resolved ref is one source "turn" whose response is the record's text, so a quote is that text and
    the voice is Orion's own (``orion_thought``). After validation the ids become (day, index) ids and the
    evidence names the ref it came from (``dream_ref``, ``kind:id``), never a chat turn."""
    labels: dict[str, EpisodeTurn] = {}
    for ref in {r for m in check.memories for r in m.refs}:
        text = " ".join(str(resolved.get(ref) or "").split())[:EVIDENCE_CHARS] or ref
        labels[ref] = EpisodeTurn(label=ref, correlation_id=ref, prompt="", response=text)
    candidates = [
        DistilledMemoryV1(
            purpose=m.purpose, voice="orion_thought", channel="dream", statement=m.statement,
            occurred_at=datetime.combine(day, time(12), tzinfo=ZONE).isoformat(),
            stakes="low", stakes_reason="none",
            evidence=[DistillEvidenceV1(turn=r, field="response", quote=labels[r].response) for r in m.refs])
        for m in check.memories
    ]
    result = validate_distillation(EpisodeDistillationV1(memories=candidates), list(labels.values()),
                                   episode_id=dream_episode_id(day), prompt_version=DREAM_DAY_PROMPT_VERSION,
                                   known_referents=known_referents)
    for i, m in enumerate(result.memories):
        m.memory_id = dream_memory_id(day, i)
        m.evidence = [VerifiedEvidence(source_kind=EVIDENCE_SOURCE_KIND, source_id=ev.source_id, quote=ev.quote,
                                       verified=ev.verified) for ev in m.evidence]
    return result


def grade(memories_written: int) -> tuple[bool, str]:
    """(produced, note) for the dream_day row and the sleep act: a lasting trace is a written memory."""
    if memories_written >= 1:
        return True, f"{memories_written} memor{'y' if memories_written == 1 else 'ies'} written"
    return False, NO_TRACE_NOTE


def experience_cites(check: RefCheck, memory_refs: Iterable[str] = ()) -> list[str]:
    """Every ``experience:`` ref the kept items cite, in order (the now's cites; record_use keeps shown ones)."""
    refs = [*memory_refs, *(r for p in check.plan for r in p["refs"]), *check.day_refs]
    out: list[str] = []
    for r in refs:
        if r.startswith("experience:") and r not in out:
            out.append(r)
    return out


# --------------------------------------------------------------------------- the grounding gate
#
# The ref check proves a cited record exists, not that it says what the memory says. Live 2026-11-18: memory
# bb1b5a42 cited two retro_play sittings ("Juniper played Zelda for 59 min" / "21 min") and also claimed the
# office camera watched the kids packing a box and that "we traded only eleven chat turns", which no cited record
# shows. The gate asks the local model, on the run's own hold, one short question per memory: is every specific
# claim shown by these records? Only a parsed ``supported: true`` lets a memory be written. An unparseable verdict
# or a failed call is ``unjudged``: never written, counted apart from ``unsupported``.

GROUNDING_PROMPT_VERSION = "dream_day_grounding.v1"
GROUNDING_PURPOSE = "dream_day_grounding"
GROUNDING_MAX_TOKENS = 400
GROUNDING_CLAIMS_MAX = 12
GROUNDING_RAW_CHARS = 600
# All of one memory's records together (each is cut to REF_TEXT_CHARS first): about 4-5k tokens on the local lane.
GROUNDING_RECORDS_CHARS = 16000


def grounding_prompt(statement: str, refs: Iterable[str], resolved: Mapping[str, str]) -> str:
    """The judge's question. Not the writer's prompt: it sees one statement and its records, nothing else."""
    lines, used = [], 0
    for ref in refs:
        body = " ".join(str(resolved.get(ref) or "(no text)").split())[:REF_TEXT_CHARS]
        if used + len(body) > GROUNDING_RECORDS_CHARS:   # fail-closed: a fact only in an unshown record is unsupported
            body = body[:max(0, GROUNDING_RECORDS_CHARS - used)] + " (cut: the judge's page is full)"
        lines.append(f"[{ref}] {body}")
        used += len(body)
    records = "\n".join(lines)
    return "\n".join([
        "Check one statement against the records it cites. Use only these records, not what seems likely. "
        "In the statement, \"I\" is Orion and \"you\" is Juniper.",
        "",
        f"STATEMENT: {' '.join(str(statement).split())}",
        "",
        "RECORDS:",
        records,
        "",
        "The statement may say how Orion felt, liked, wished or thinks. Those parts are not checked and are never "
        "listed.",
        "Check every fact about what happened: numbers, counts, durations, people, objects, places, and events "
        "(who did what). A fact is supported only if a record states it; different words for the same fact "
        "count as stated. A fact the records do not state is unsupported, even if it is plausible.",
        "",
        "Answer with one JSON object and nothing else:",
        '{"supported": true or false, "unsupported_claims": ["<each claim no record shows>"]}',
        "supported is true only when unsupported_claims is empty.",
    ])


@dataclass
class GroundingVerdict:
    supported: bool
    unsupported_claims: list[str]


def parse_verdict(text: str) -> Optional[GroundingVerdict]:
    """The judge's strict JSON verdict, or None. Strict: one JSON object (bare or in one ```json fence) with a
    boolean ``supported`` and a list of strings ``unsupported_claims``. ``supported: true`` with any claim
    listed contradicts itself: None (unjudged, never written)."""
    raw = (text or "").strip()
    fenced = _FENCE_RE.fullmatch(raw)
    if fenced:
        raw = fenced.group(1).strip()
    try:
        obj = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    supported, claims = obj.get("supported"), obj.get("unsupported_claims")
    if not isinstance(supported, bool) or not isinstance(claims, list):
        return None
    if not all(isinstance(c, str) for c in claims):
        return None
    claims = [" ".join(c.split()) for c in claims if c.strip()][:GROUNDING_CLAIMS_MAX]
    if supported and claims:
        return None
    return GroundingVerdict(supported=supported, unsupported_claims=claims)


def memory_key(statement: str) -> str:
    """How a verdict finds its memory again in persist (the statement as check_answer normalizes it)."""
    return " ".join(str(statement).split())


async def judge_memories(memories: Iterable[CheckedMemory], resolved: Mapping[str, str], ask, *,
                         time_left=None) -> list[dict[str, Any]]:
    """One verdict per checked memory: ``status`` supported | unsupported | unjudged.

    ``ask(prompt) -> {"text", "finish_reason"}`` is the local model call (raises on a failed call).
    ``time_left() -> seconds`` (optional): a memory reached with no time left is unjudged, never asked."""
    out: list[dict[str, Any]] = []
    for m in memories:
        row: dict[str, Any] = {"statement": m.statement, "purpose": m.purpose, "refs": list(m.refs),
                               "status": "unjudged", "unsupported_claims": [], "error": None, "raw": None}
        out.append(row)
        if time_left is not None and time_left() <= 0:
            row["error"] = "no_time_left"
            continue
        try:
            answer = await ask(grounding_prompt(m.statement, m.refs, resolved))
        except Exception as exc:  # noqa: BLE001 -- a failed call: unjudged, never written
            row["error"] = f"call_failed: {type(exc).__name__}: {exc}"[:300]
            continue
        # Postgres jsonb refuses NUL: one in a verdict would fail the night's row insert on every retry.
        text = str((answer or {}).get("text") or "").replace("\x00", "")
        row["raw"] = text[:GROUNDING_RAW_CHARS]
        if (answer or {}).get("finish_reason") == "length":
            row["error"] = "verdict_cut_at_max_tokens"
            continue
        verdict = parse_verdict(text)
        if verdict is None:
            row["error"] = "verdict_unparseable"
            continue
        row["status"] = "supported" if verdict.supported else "unsupported"
        row["unsupported_claims"] = [c.replace("\x00", "") for c in verdict.unsupported_claims]
    return out


def grounding_summary(verdicts: Optional[list[dict[str, Any]]], *, enabled: bool) -> dict[str, Any]:
    """What the dream_day row keeps: the counts and every verdict (statement, refs, claims, raw answer)."""
    rows = list(verdicts or [])
    return {"enabled": enabled, "prompt_version": GROUNDING_PROMPT_VERSION, "judged": len(rows),
            "supported": sum(1 for v in rows if v.get("status") == "supported"),
            "unsupported": sum(1 for v in rows if v.get("status") == "unsupported"),
            "unjudged": sum(1 for v in rows if v.get("status") == "unjudged"),
            "verdicts": rows}


def apply_grounding(check: RefCheck, verdicts: Optional[list[dict[str, Any]]]) -> tuple[RefCheck, list[dict[str, Any]]]:
    """Keep only memories whose verdict says supported. A checked memory with no matching verdict (refs that
    resolved differently at persist, a run checkpointed before the gate) is unjudged: never written.
    Returns (the check with only supported memories, one verdict row per checked memory, in order)."""
    by_key: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    for v in verdicts or []:
        by_key.setdefault((memory_key(v.get("statement") or ""), tuple(v.get("refs") or [])), v)
    kept, rows = [], []
    for m in check.memories:
        v = by_key.get((memory_key(m.statement), tuple(m.refs)))
        if v is None:
            v = {"statement": m.statement, "purpose": m.purpose, "refs": list(m.refs), "status": "unjudged",
                 "unsupported_claims": [], "error": "no_verdict_for_this_memory", "raw": None}
        rows.append(v)
        if v.get("status") == "supported":
            kept.append(m)
    check.memories = kept
    return check, rows
