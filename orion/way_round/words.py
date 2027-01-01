"""Words in the now (The way round, part 6a). Pure: the reads are in services/orion-durable-runs/app/way_round_store.py.

Two kinds of experience only had counts: a curiosity run and a memory. When the now is read, their one stored sentence is looked
up and put after today's line. It is never copied into ``temporal_self_event``, and ``now_label`` does not change, because the
standing picture's evidence uses it. What cannot be looked up keeps today's line.

The standing goes with the words: a finding is a report, with or without evidence stored; a memory says who said it. A look-back
answer has no words here: Orion chose that on 2026-12-29."""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional

from orion.curiosity.worldview import _RUN_ID_RE, LABEL_FINDING, LABEL_TURN_OUTCOME, _stamp_ms, flat_text
from orion.schemas.temporal_self import NOW_LABEL_MAX
from orion.temporal_self.sources import clip_at_word_end

RUN_KIND, MEMORY_KIND = "curiosity_run", "memory_episode"
NODE_ROWS_MAX = 400

# Named columns. The arm of a run is never read, and neither is the finding's text: a run whose text was blanked on purpose
# (services/orion-durable-runs/app/graph.py) or has no finish row keeps today's line.
RUNS_SQL = """
SELECT run_id, bool_or(COALESCE(detail->>'finding_text', '') <> '') AS has_text
FROM substrate_durable_run_state
WHERE workflow = 'curiosity.investigate' AND node = 'finish' AND run_id = ANY(%(ids)s)
GROUP BY run_id
"""
MEMORIES_SQL = """
SELECT memory_id::text AS memory_id, statement, voice, said_by, confirmation_state
FROM episode_memory
WHERE memory_id::text = ANY(%(ids)s) AND invalid_at IS NULL AND status IN ('active', 'faded', 'done')
"""

_WHO = {
    "juniper_said": "what Juniper said", "orion_thought": "my own thought", "orion_read": "something I read",
    "orion_self_knowledge": "what I know about myself", "worked_out_together": "worked out with Juniper",
}
_NOT_CONFIRMED = "pending_confirmation"


def source_ids(rows: Iterable[Mapping[str, Any]], kind: str) -> dict[str, str]:
    """``source_ref -> event_id`` of the shown rows of one kind."""
    return {str(r["source_ref"]): str(r["event_id"]) for r in rows if r.get("source_kind") == kind and r.get("source_ref")}


def _nodes_cypher(label: str, fields: str, run_ids: Iterable[str]) -> Optional[str]:
    safe = sorted({r for r in run_ids if _RUN_ID_RE.match(r)})
    if not safe:
        return None
    return (f"MATCH (n:{label}) WHERE n.run_id IN [{', '.join(repr(r) for r in safe)}] "
            f"RETURN n.run_id AS run_id, {fields}, n.written_at AS written_at LIMIT {NODE_ROWS_MAX}")


def findings_cypher(run_ids: Iterable[str]) -> Optional[str]:
    return _nodes_cypher(LABEL_FINDING, "n.text AS text, n.evidence AS evidence", run_ids)


def outcomes_cypher(run_ids: Iterable[str]) -> Optional[str]:
    return _nodes_cypher(LABEL_TURN_OUTCOME, "n.continue_note AS continue_note", run_ids)


def _newest(rows: Iterable[Mapping[str, Any]], run_id: str, field: str) -> Optional[Mapping[str, Any]]:
    mine = [r for r in rows if str(r.get("run_id")) == run_id and flat_text(r.get(field))]
    return max(mine, key=lambda r: _stamp_ms(r.get("written_at")) or 0, default=None)


def run_words(run_id: str, findings: Iterable[Mapping[str, Any]], outcomes: Iterable[Mapping[str, Any]]) -> str:
    """The newest finding, else the run's own note at its end, else that there is none."""
    finding = _newest(findings, run_id, "text")
    if finding is not None:
        proof = "evidence stored" if flat_text(finding.get("evidence")) else "no evidence stored"
        return f"it reported ({proof}): {flat_text(finding['text'])}"
    note = _newest(outcomes, run_id, "continue_note")
    if note is not None:
        return f"it noted at its end: {flat_text(note['continue_note'])}"
    return "no stored sentence"


def memory_words(row: Mapping[str, Any]) -> Optional[str]:
    """The memory's sentence with whose it is. Nobody's words are called Orion's, unless the voice says so."""
    statement = flat_text(row.get("statement"))
    if not statement:
        return None
    voice = str(row.get("voice") or "")
    who = _WHO.get(voice)
    if who is None:
        who = f"what {flat_text(row.get('said_by')) or 'someone else'} said" if voice == "someone_said" else "who said it is not recorded"
    if row.get("confirmation_state") == _NOT_CONFIRMED:
        who += ", not confirmed yet"
    return f"{who}: {statement}"


def with_words(label: str, words: Optional[str]) -> str:
    """Today's line and the words after it, cut at a word end. No words: today's line."""
    return clip_at_word_end(f"{label}. {words}", NOW_LABEL_MAX) if words and words.strip() else label


__all__ = ["MEMORIES_SQL", "MEMORY_KIND", "RUNS_SQL", "RUN_KIND", "findings_cypher", "memory_words", "outcomes_cypher", "run_words",
           "source_ids", "with_words"]
