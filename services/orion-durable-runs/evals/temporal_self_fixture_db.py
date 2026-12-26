"""Load export-shaped Temporal Self rows into real-typed source tables in a throwaway schema.

``fixtures/temporal_self_source_tables.sql`` is every source table's columns and exact types,
read from the live database (constraints dropped). Rows are the shape
``orion/temporal_self/evals/export_fixture_day.sql`` emits (the reducer adapters' input), and are
turned back into table rows here, so ``SourceReader``'s real SQL reads them the way it reads
production. Never point this at a real database: every caller creates a fresh schema.

Reverse mappings that are not one-to-one (stated so a mismatch is never a surprise):

* ``chat_turn``: ``has_prompt`` -> ``prompt`` 'x' or ''; ``unsolicited`` -> ``client_meta``.
  ``attach`` is copied as ``{sha256, state}`` only when the sha is 64 hex and the
  state is one of live, reposted, repost_refused, missing (``ATTACH_STATES``).
* ``reverie_chain`` thoughts, ``oracle_thought_chain`` and ``expectation_verdict`` rows are merged
  by ``thought_id`` into ``substrate_reverie_thought`` (``thought_json.chain_id``). History only: no
  reader reads those tables since 2026-11-24 (reveries that ask); old exports still load.
* ``reverie_question`` rows load as they are; ``seed_refs`` is a Postgres text[] (``PgArray``).
* ``visual_run``'s joined attempt becomes a ``produced`` attempt carrying ``result_json.chain_id``.
* ``attention_loop_raised.chat_turn`` was an EXISTS over the whole live table. When it is true and
  no exported chat row has that correlation id, a stub chat row dated 2000-01-01 (never inside a
  read window, prompt '') makes the same EXISTS true here.
* ``metacog_observation.trigger_timestamp`` becomes a ``metacog_trigger`` row.
"""

from __future__ import annotations

import gzip
import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from psycopg.types.json import Jsonb

# The words have one owner (orion.temporal_self.attach_states). The filter below
# stays this loader's own code, so a bug in the adapter's filter cannot hide by
# being copied into the replay.
from orion.temporal_self.attach_states import ATTACH_STATES as _ATTACH_STATES  # noqa: E402
from orion.schemas.introspect import PICTURE_ORIGINS as _PICTURE_ORIGINS  # noqa: E402
_ATTACH_SHA = re.compile(r"^[0-9a-f]{64}$")
_log = logging.getLogger(__name__)

# Same rule as orion.temporal_self.sources: a real state word is one or two short lowercase words (live, repost_refused). Anything
# else in the state field may be prose, so a drop logs only its length, never its text.
_STATE_WORD_SHAPE = re.compile(r"[a-z]+(?:_[a-z]+)?")


def _state_for_log(state: str) -> str:
    if len(state) <= 16 and _STATE_WORD_SHAPE.fullmatch(state):
        return repr(state)
    return f"<not a word, {len(state)} chars>"


def _attach_pair(attach: Any) -> dict[str, str] | None:
    """sha256 and state, or nothing. A caption and any other key stay out."""
    if not isinstance(attach, dict):
        return None
    sha = attach.get("sha256")
    state = attach.get("state")
    if not isinstance(sha, str) or not isinstance(state, str):
        return None
    sha = sha.strip().lower()
    state = state.strip().lower()
    if _ATTACH_SHA.fullmatch(sha) is None:
        _log.warning("fixture attach dropped: sha256 is not 64 hex (state=%s)", _state_for_log(state))
        return None
    if state not in _ATTACH_STATES:
        _log.warning("fixture attach dropped: unknown state word %s", _state_for_log(state))
        return None
    return {"sha256": sha, "state": state}


def _shown_list(items: Any) -> list[dict[str, str]]:
    """Orion's own pictures only: origin and hash. A caption, any other key, and any other origin stay out."""
    return [{"origin": i["origin"], "sha256": i["sha256"].lower()}
            for i in (items if isinstance(items, list) else [])
            if isinstance(i, dict) and i.get("origin") in _PICTURE_ORIGINS and isinstance(i.get("sha256"), str)
            and _ATTACH_SHA.fullmatch(i["sha256"].lower())]


HERE = Path(__file__).resolve().parent
SOURCE_DDL = HERE / "fixtures" / "temporal_self_source_tables.sql"
REPO = HERE.parents[2]
MIGRATIONS = (
    REPO / "services/orion-sql-db/manual_migration_temporal_self_event_v1.sql",
    REPO / "services/orion-sql-db/manual_migration_temporal_self_v1.sql",
    # Seam S1's source table is new (not in the live-typed source DDL export): its own migration.
    REPO / "services/orion-sql-db/manual_migration_vision_presence_transition_v1.sql",
    # Orion plays Zelda (section F): retro_play_sessions is new too.
    REPO / "services/orion-sql-db/manual_migration_retro_play_sessions_v1.sql",
    # Game company patch 1: the retro_play source query selects retro_play_sessions.player_stated.
    REPO / "services/orion-sql-db/manual_migration_retro_watch_v1.sql",
    # Game company patch 2: and retro_play_sessions.looks (notes Orion stored while watching).
    REPO / "services/orion-sql-db/manual_migration_retro_watch_v2.sql",
    # Game company patch 3: the retro_look source reads retro_watch_look.settled_at (and settled_by_line).
    REPO / "services/orion-sql-db/manual_migration_retro_lines_v1.sql",
    # Episodes from the street (PR #2763 item 1): stories (+ cant_tell) and the StreetEventV1 outbox.
    REPO / "services/orion-sql-db/manual_migration_vision_motion_story_v1.sql",
    REPO / "services/orion-sql-db/manual_migration_vision_motion_story_strip_v2.sql",
    REPO / "services/orion-sql-db/manual_migration_vision_handoff_v1.sql",
    # Office sessions (office camera design PR #3127 step B).
    REPO / "services/orion-sql-db/manual_migration_vision_office_session_v1.sql",
    # Orion's now (integration patch 1): salience / surprise_nats columns, experience_shown / _use.
    REPO / "services/orion-sql-db/manual_migration_experience_now_v1.sql",
    REPO / "services/orion-sql-db/manual_migration_experience_use_citing_act_v1.sql",
    # #3498: a read moves its organ's cursor only once closed (experience_shown.closed_at).
    REPO / "services/orion-sql-db/manual_migration_experience_shown_closed_v1.sql",
    # Issue #5155: links, working context, and which reads were shuffled, pinned or held.
    REPO / "services/orion-sql-db/manual_migration_experience_graph_v1.sql",
    # Reveries that ask (Patch 1): the reverie_question source table.
    REPO / "services/orion-sql-db/manual_migration_reverie_question.sql",
)


def load_jsonl(path: Path) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = defaultdict(list)
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                rows[r.pop("k")].append(r)
    return rows


def statements(sql: str) -> list[str]:
    """Split a migration the way psql runs it: one statement at a time (so CREATE INDEX
    CONCURRENTLY after COMMIT runs outside a transaction). Our migrations hold no ';' and no ' --' in strings."""
    body = "\n".join(line.split(" --")[0] for line in sql.splitlines() if not line.lstrip().startswith("--"))
    return [s.strip() for s in body.split(";") if s.strip()]


async def create_schema(conn: Any) -> None:
    """Source tables, then the chronicle's own migrations (both idempotent). ``conn`` must be in
    autocommit mode, as psql is."""
    for sql in [SOURCE_DDL.read_text(), *(m.read_text() for m in MIGRATIONS)]:
        for stmt in statements(sql):
            await conn.execute(stmt, prepare=False)


class PgArray(list):
    """A list that goes in as a Postgres array, not as jsonb (``_v``)."""


def _v(value: Any) -> Any:
    if isinstance(value, PgArray):
        return list(value)
    return Jsonb(value) if isinstance(value, (dict, list)) else value


def table_rows(rows: dict[str, list[dict]]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    thoughts: dict[str, dict] = {}

    def thought(tid: str, **fields: Any) -> None:
        t = thoughts.setdefault(tid, {"thought_id": tid})
        chain = fields.pop("chain_id", None)
        if chain:
            t["thought_json"] = {"chain_id": chain}
        t.update({k: v for k, v in fields.items() if v is not None})

    for r in rows.get("broadcast", []):
        out["substrate_attention_broadcast_log"].append({
            "log_id": r["log_id"], "generated_at": r["generated_at"], "created_at": r["generated_at"],
            "projection_json": r["projection_json"]})
    chat_corr = set()
    for r in rows.get("chat_turn", []):
        chat_corr.add(r.get("correlation_id"))
        meta: dict[str, Any] = {"unsolicited": bool(r.get("unsolicited"))}
        attach = _attach_pair(r.get("attach"))
        if attach is not None:
            meta["attach"] = attach
        shown = _shown_list(r.get("attachments"))
        if shown:
            meta["attachments"] = shown
        out["chat_history_log"].append({
            "id": r["id"], "correlation_id": r.get("correlation_id"), "session_id": r.get("session_id"),
            "source": r.get("source"), "created_at": r["created_at"], "prompt": "x" if r.get("has_prompt") else "",
            "client_meta": meta})
    for r in rows.get("curiosity_run", []):
        out["curiosity_offer_decisions"].append({k: r.get(k) for k in ("run_id", "decided_at", "turn_started_at", "arm", "offered")})
        if r.get("completed_at"):
            out["curiosity_run_outcomes"].append({k: r.get(k) for k in ("run_id", "completed_at", "turn_ok", "n_tested", "n_moved", "n_formed")})
    for r in rows.get("reverie_chain", []):
        out["substrate_reverie_chain"].append({k: r.get(k) for k in ("chain_id", "created_at", "theme_key", "terminal_reason")})
        for t in r.get("thoughts") or []:
            thought(t["thought_id"], created_at=t.get("created_at"), correlation_id=t.get("correlation_id"), chain_id=r["chain_id"])
    for r in rows.get("oracle_thought_chain", []):
        thought(r["thought_id"], chain_id=r.get("chain_id"))
    for r in rows.get("expectation_verdict", []):
        thought(r["thought_id"], created_at=r.get("created_at"), correlation_id=r.get("correlation_id"), chain_id=r.get("chain_id"),
                expectation_verdict=r.get("expectation_verdict"), expectation_scored_at=r.get("expectation_scored_at"))
    out["substrate_reverie_thought"].extend(thoughts.values())
    for r in rows.get("visual_run", []):
        out["reverie_visual_chain"].append({k: r.get(k) for k in ("chain_id", "created_at", "theme_key", "terminal_reason")})
        if r.get("attempt_started_at"):
            out["reverie_visual_attempt"].append({
                "attempt_id": f"fixture-run-{r['chain_id']}", "started_at": r["attempt_started_at"], "outcome": "produced",
                "result_json": {"chain_id": r["chain_id"], "detail": {"state": r.get("thermal_state")}}})
    for r in rows.get("visual_deferral", []):
        out["reverie_visual_attempt"].append({k: r.get(k) for k in ("attempt_id", "started_at", "outcome", "result_json")})
    for r in rows.get("gpu_wait", []):
        out["gpu_pool_events"].append(dict(r, created_at=r.get("generated_at")))
    out["dream_cycle"].extend(dict(r) for r in rows.get("dream_cycle", []))
    out["dream_hypothesis"].extend(dict(r) for r in rows.get("dream_hypothesis", []))
    out["substrate_action_outcomes"].extend(dict(r) for r in rows.get("action_outcome", []))
    for r in rows.get("metacog_observation", []):
        out["orion_metacog"].append({k: r.get(k) for k in ("id", "correlation_id", "severity", "trigger_kind", "timestamp")})
        if r.get("trigger_timestamp"):
            out["metacog_trigger"].append({"id": f"fixture-trigger-{r['id']}", "correlation_id": r.get("correlation_id"),
                                           "timestamp": r["trigger_timestamp"]})
    out["memory_consolidation_windows"].extend(dict(r) for r in rows.get("consolidation_window_close", []))
    for r in rows.get("attention_row", []):
        out["substrate_attention_schema"].append(dict(r, created_at=r.get("generated_at")))
    for r in rows.get("attention_loop_raised", []):
        out["attention_salience_trace"].append({k: r.get(k) for k in ("trace_id", "loop_id", "scope", "correlation_id", "created_at", "description", "target_type")})
        if r.get("chat_turn") and r.get("correlation_id") not in chat_corr:
            chat_corr.add(r.get("correlation_id"))
            out["chat_history_log"].append({"id": f"fixture-stub-{r['trace_id']}", "correlation_id": r["correlation_id"],
                                            "created_at": "2000-01-01T00:00:00", "prompt": r.get("turn_prompt") or ""})
    out["attention_loop_outcome"].extend(dict(r) for r in rows.get("attention_loop_verdict", []))
    out["field_dominance_run"].extend(dict(r) for r in rows.get("field_dominance_run", []))
    out["vision_events"].extend(dict(r) for r in rows.get("vision_percept", []))
    out["vision_presence_transition"].extend(dict(r) for r in rows.get("presence_transition", []))
    # Strain loop part 1: the regulation step's own rows live in the chronicle's event table.
    for r in rows.get("arousal_transition", []):
        payload = r["payload_json"] if isinstance(r["payload_json"], dict) else json.loads(r["payload_json"])
        out["temporal_self_event"].append({
            "event_id": r["event_id"], "day_id": r.get("day_id") or "", "occurred_at": r["occurred_at"],
            "source_kind": "arousal_transition", "source_table": "regulation",
            "source_ref": r.get("source_ref") or r["event_id"], "subject_ref": "orion:arousal",
            "label": payload.get("to"), "payload_json": payload})
    # Felt state: the physiology node's own binding rows live in the chronicle's event table too.
    for r in rows.get("body_binding", []):
        payload = r["payload_json"] if isinstance(r["payload_json"], dict) else json.loads(r["payload_json"])
        out["temporal_self_event"].append({
            "event_id": r["event_id"], "day_id": r.get("day_id") or "", "occurred_at": r["occurred_at"],
            "source_kind": "body_binding", "source_table": "physiology",
            "source_ref": r.get("source_ref") or r["event_id"],
            "subject_ref": f"orion:body:{payload.get('constraint')}",
            "label": payload.get("constraint"), "payload_json": payload})
    # Orion plays Zelda (section F): the export emits whole retro_play_sessions rows.
    # The reader keys on write time (greatest of ended_at and created_at). Orion's own rows are written
    # at their end, so a row without created_at gets ended_at, not the load time.
    out["retro_play_sessions"].extend(dict(r, created_at=r.get("created_at") or r.get("ended_at"))
                                      for r in rows.get("retro_play", []))
    # Office sessions: the adapter reads whole vision_office_session rows.
    out["vision_office_session"].extend(dict(r) for r in rows.get("office_session", []))
    for r in rows.get("memory_episode", []):
        # The reader keys on created_at (the write time, #3400). An export from before that
        # carries none: the memory then folds at occurred_at, as a replay always did.
        out["episode_memory"].append(dict(r, created_at=r.get("created_at") or r.get("occurred_at")))
    out["orion_biometrics_cluster"].extend(dict(r) for r in rows.get("body_cluster", []))
    for r in rows.get("body_cabinet", []):
        out["orion_biometrics_summary"].append({"node": "athena", "timestamp": r["timestamp"],
                                                "measurements": {"cabinet_temp_c": r.get("cabinet_temp_c")}})
    out["cabinet_ambient_spike"].extend(dict(r) for r in rows.get("body_spike", []))
    for r in rows.get("reverie_question", []):
        out["reverie_question"].append(dict(r, seed_refs=PgArray(r.get("seed_refs") or []),
                                            thread_key=r.get("thread_key") or f"fixture:{r['question_id']}",
                                            thread_id=r.get("thread_id") or r["question_id"],
                                            seed_kind=r.get("seed_kind") or "absence"))
    return out


async def insert(conn: Any, table: str, rows: Iterable[dict]) -> int:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[tuple(sorted(r))].append(r)
    n = 0
    async with conn.cursor() as cur:
        for cols, batch in groups.items():
            sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('%s' for _ in cols)})"
            await cur.executemany(sql, [tuple(_v(r[c]) for c in cols) for r in batch])
            n += len(batch)
    return n


async def load(conn: Any, rows: dict[str, list[dict]]) -> dict[str, int]:
    return {t: await insert(conn, t, rs) for t, rs in table_rows(rows).items() if rs}
