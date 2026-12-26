"""orion-thought's Postgres store: reverie questions, the visual (painting) chain, and its context seeds.

Reveries that ask (2026-11-24) write one `reverie_question` row per reverie (migration
`manual_migration_reverie_question.sql`); the retired narration tables (`substrate_reverie_*`) are no longer
read or written here. Uses a direct sqlalchemy DSN (see `_database_url`) -- never the heavy `orion.substrate`
package this thin service does not ship.

Discipline: writes are best-effort. A DB failure degrades to a logged miss (returns False) and never breaks
the reverie poll or a painting run.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

logger = logging.getLogger("orion-thought.store")

if TYPE_CHECKING:
    from orion.schemas.reverie_visual import ReverieVisualContextV1

_engine = None
# Guards the check-then-create-then-assign below. Without it, two threads
# racing through _get_engine() at nearly the same moment (e.g. a real chat
# turn's drive-state fetch landing right as startup's warm_pool() runs) can
# both observe `_engine is None` and each construct a separate Engine/pool;
# whichever assignment lands last silently discards the other's pool without
# disposing it. Found live 2026-07-17 while adding warm_pool() below, which
# is the first caller that makes this race reachable in practice.
_engine_lock = threading.Lock()

# This engine backs every persist_*/load_* function in this module (visual
# chain, reverie thought, reverie chain, expectations writes, etc. -- ~12
# call sites as of this comment). Without these, a single stuck query or a
# stuck TCP handshake, run via asyncio.to_thread by any caller, can never be
# cancelled by Python -- only abandoned -- and permanently occupies one
# worker in the process-wide thread pool. Confirmed live 2026-09-04: this is
# exactly how `persist_reverie_visual_chain` wedged `visual_chain.py`'s
# worker for 24+ hours with zero errors logged anywhere (the abandoned
# thread never raised, it just never returned). a dedicated read engine
# below and `vision_reader.py`'s engine already set `statement_timeout` this
# same way; `connect_timeout` closes the other half (a stuck TCP handshake,
# before any statement even runs) that neither of those two set either.
_ENGINE_STATEMENT_TIMEOUT_MS = 10_000  # 10s -- comfortably under visual_chain's 300s run deadline
_ENGINE_CONNECT_TIMEOUT_SEC = 5


def _database_url() -> str:
    # Direct DSN — deliberately NOT via orion.substrate.felt_state_reader, whose
    # package __init__ drags the full graph engine (requests etc.) this thin
    # service does not ship. Writes land where the hub panel reads (conjourney).
    return (
        os.getenv("POSTGRES_URI", "").strip()
        or "postgresql://orion_thought:@orion-athena-sql-db:5432/conjourney"
    )


def _get_engine():
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:  # re-check: another thread may have won the race
                from sqlalchemy import create_engine

                _engine = create_engine(
                    _database_url(),
                    pool_pre_ping=True,
                    connect_args={
                        "options": f"-c statement_timeout={_ENGINE_STATEMENT_TIMEOUT_MS}",
                        "connect_timeout": _ENGINE_CONNECT_TIMEOUT_SEC,
                    },
                )
    return _engine


def _warm_pool_sync() -> None:
    """Open one throwaway connection so the shared pool isn't cold on first real use.

    Live-verified 2026-07-17: the first query against a freshly-created engine
    pays a full TCP+auth handshake to Postgres (~400ms). That's cheap for
    reverie/salience/etc.'s best-effort writes, but tripped a caller with a
    tight 400ms budget (formerly orion-thought's drive_state_compact facet
    fetch, removed 2026-07-30 -- see mind_enrichment.py) on turn one of every
    fresh container start. Warming here benefits every caller of
    `_get_engine()`, not just that one, so it's unconditional at startup
    rather than gated behind any one feature flag. Never raises — a DB that
    isn't reachable yet at boot just means the first real caller pays the
    cold cost as before (today's status quo for every other consumer of
    this module), not a startup failure.
    """
    try:
        from sqlalchemy import text

        with _get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001 — best-effort warm-up, never fail boot
        logger.warning("pool_warmup_failed err=%s", exc)


async def warm_pool() -> None:
    """Bounded async wrapper for `_warm_pool_sync`, called once at startup.

    Catches both the timeout and any exception the sync side didn't already
    swallow -- the boot sequence must never fail because a best-effort pool
    warm-up couldn't connect, so this is defense-in-depth on top of
    `_warm_pool_sync`'s own internal try/except, not a substitute for it.
    """
    try:
        await asyncio.wait_for(asyncio.to_thread(_warm_pool_sync), timeout=5.0)
    except asyncio.TimeoutError:
        logger.warning("pool_warmup_timeout")
    except Exception as exc:  # noqa: BLE001 — best-effort warm-up, never fail boot
        logger.warning("pool_warmup_wrapper_failed err=%s", exc)


# --- Reverie VISUAL chain (Patch 2 of docs/superpowers/specs/2026-08-20-
# reverie-visual-chain-design.md) -- separate table, same engine, same
# best-effort-never-raises discipline as everything else in this module. See
# visual_chain.py for why the chain row must be inserted before the artifact
# row (reverie_visual_artifact.chain_id is a real FK).


def persist_reverie_visual_chain(chain) -> bool:
    """Insert one visual-chain readout. Never raises; idempotent on chain_id.

    Unlike the retired reverie-chain writer, `ReverieVisualChainV1` has its OWN
    `chain_json: dict` field (the run's small prompt/artifact/description
    side-channel -- see `orion.schemas.reverie_visual`'s docstring) -- write
    THAT into the `chain_json` column, not the full model dump. The text
    chain's model has no such field of its own, so `model_dump()` is correct
    there; copying that pattern here would self-nest the real data one level
    deeper than every reader expects (review finding, caught before ship).
    """
    try:
        from sqlalchemy import text

        engine = _get_engine()
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO reverie_visual_chain
                        (chain_id, created_at, theme_key, terminal_reason,
                         ema_salience, prior_description, chain_json)
                    VALUES
                        (:chain_id, :created_at, :theme_key, :terminal_reason,
                         :ema_salience, :prior_description, CAST(:chain_json AS jsonb))
                    ON CONFLICT (chain_id) DO NOTHING
                    """
                ),
                {
                    "chain_id": chain.chain_id,
                    "created_at": chain.created_at,
                    "theme_key": chain.theme_key,
                    "terminal_reason": chain.terminal_reason,
                    "ema_salience": float(chain.ema_salience),
                    "prior_description": chain.prior_description,
                    "chain_json": json.dumps({**chain.chain_json, **({"context_selection": chain.context_selection.model_dump(mode="json")} if chain.context_selection else {})}),
                },
            )
        return True
    except Exception as exc:
        logger.warning("visual chain persist failed id=%s err=%s", chain.chain_id, exc)
        return False


def persist_reverie_visual_artifact(artifact) -> bool:
    """Insert one generated-image pointer row. Never raises; idempotent on sha256.

    Requires the referenced chain_id to already exist (FK) -- callers must
    persist the chain row first.
    """
    try:
        from sqlalchemy import text

        engine = _get_engine()
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO reverie_visual_artifact
                        (sha256, chain_id, step_index, mime, bytes, width, height,
                         path, description, created_at)
                    VALUES
                        (:sha256, :chain_id, :step_index, :mime, :bytes, :width, :height,
                         :path, :description, :created_at)
                    ON CONFLICT (sha256) DO NOTHING
                    """
                ),
                {
                    "sha256": artifact.sha256,
                    "chain_id": artifact.chain_id,
                    "step_index": int(artifact.step_index),
                    "mime": artifact.mime,
                    "bytes": int(artifact.bytes),
                    "width": artifact.width,
                    "height": artifact.height,
                    "path": artifact.path,
                    "description": artifact.description,
                    "created_at": artifact.created_at,
                },
            )
        return True
    except Exception as exc:
        logger.warning("visual artifact persist failed sha256=%s err=%s", artifact.sha256, exc)
        return False


def visual_chain_age_minutes() -> float | None:
    """Minutes since the newest `reverie_visual_chain` row, or None if the
    table is empty (never observed in practice -- not the same as "stale").

    Read-only counterpart to `visual_chain_health_monitor.py`'s staleness
    check: that module decides what to DO with this number (fire an
    attention request or not), this function only reports it. Never raises --
    a DB read failure degrades to None, same discipline as every other
    function in this file, and the caller treats None as "no data to judge,"
    not as "definitely stale."
    """
    try:
        from sqlalchemy import text

        engine = _get_engine()
        with engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT EXTRACT(EPOCH FROM (now() - max(created_at))) / 60.0 "
                    "FROM reverie_visual_chain"
                )
            ).first()
        age = row[0] if row else None
        return None if age is None else float(age)
    except Exception as exc:
        logger.warning("visual_chain_age_minutes query failed err=%s", exc)
        return None


# Bounded look-back for the cheap first pass of visual_last_painting_age_hours:
# lets Postgres walk idx_reverie_visual_chain_created_at instead of seq-scanning
# every row's chain_json (measured live 2026-10-10: ~1.7 ms index scan vs ~11 ms
# seq scan). Only when nothing turns up inside the window does it fall back to
# the unbounded scan, so a >7-day outage still reports its real age, not None.
_PAINTING_AGE_LOOKBACK_DAYS = 7

_PAINTING_AGE_SQL = (
    "SELECT EXTRACT(EPOCH FROM (now() - max("
    "(chain_json->'production_receipt'->>'produced_at')::timestamptz))) / 3600.0 "
    "FROM reverie_visual_chain "
    "WHERE chain_json ? 'production_receipt'"
)


def visual_last_painting_age_hours() -> float | None:
    """Hours since Orion last actually produced a painting, or None if no
    painting was ever produced (or the DB read failed). Never raises.

    "Produced" means a `reverie_visual_chain` row carrying a `production_
    receipt` -- timestamped by the receipt's own `produced_at`, not the row's
    `created_at`. Read by the painting-gap check, which caught nothing during
    the 2026-10-09/10 outage only because it did not exist yet; the staleness
    check (`visual_chain_age_minutes()`) was silent because its watchdog is
    gated on the legacy `visual_chain_enabled` flag and never ran. (Deferrals
    land in `reverie_visual_attempt`, not this table -- live, only the two
    real paintings bracketing the 27.6 h gap were in it.)

    Deliberately receipt-only, not `_VISUAL_PRODUCTION_SQL` below (the
    canonical "produced" definition, which also joins `reverie_visual_
    artifact` and accepts pre-receipt historical rows). That join would make
    this per-tick read touch a second table and give up the created_at index;
    every painting since receipts shipped carries one. Checked live
    2026-10-10: both give the same latest painting (17:58:31Z); the canonical
    one's extra 1,433 receipt-less paintings all fall 08-25 -> 09-08, before
    the first receipt (09-14), so they never affect "how long since the last".

    Dream carry pictures (brief.dream_hop) deliberately write NO chain row,
    so they never count here -- this measures the reverie painting pipeline
    only.
    """
    try:
        from sqlalchemy import text

        engine = _get_engine()
        with engine.connect() as conn:
            row = conn.execute(
                text(
                    _PAINTING_AGE_SQL
                    + " AND created_at > now() - make_interval(days => :days)"
                ),
                {"days": _PAINTING_AGE_LOOKBACK_DAYS},
            ).first()
            age = row[0] if row else None
            if age is None:
                row = conn.execute(text(_PAINTING_AGE_SQL)).first()
                age = row[0] if row else None
        return None if age is None else float(age)
    except Exception as exc:
        logger.warning("visual_last_painting_age_hours query failed err=%s", exc)
        return None


# Decided attempts since the newest produced one (bounded lookback; the table is small). Closed
# outcomes: produced, abandoned, deferred_resource, deferred_thermal, failed. 'active' (inserted when
# an attempt starts) and 'unknown' (a generate may still be on the card) are undecided: never a
# failure, or 5 ordinary failures + 1 painting in progress would page as 6.
_ATTEMPT_STREAK_SQL = """
SELECT count(*) FROM reverie_visual_attempt
WHERE started_at > now() - make_interval(days => :days)
  AND outcome NOT IN ('active', 'unknown')
  AND started_at > COALESCE(
      (SELECT max(started_at) FROM reverie_visual_attempt
        WHERE outcome = 'produced' AND started_at > now() - make_interval(days => :days)),
      '-infinity'::timestamptz)
"""


_BASELINE_DEFERRAL_SQL = "SELECT state->'deferral' FROM visual_baseline_checkpoint WHERE id = 1"


def visual_baseline_eligibility(activity, *, now, policy, arousal_level=None):
    """Run the baseline schedule (``orion.reverie.baseline.schedule``) on its one durable
    checkpoint row, under ``FOR UPDATE``: two replicas (or a deploy overlap) never issue the same
    need twice. Returns (eligibility or None, reason).

    Moved from orion-proposal-runtime's store on 2026-11-05 (ladder retirement PR 2): the painting
    starts itself here now (app/painting_self_start.py). Same row, same reducer, so a need that was
    pending at the switch-over keeps its id and its retry clock.

    ``arousal_level`` (R3 reader 4) is a callable that ``schedule`` invokes only when a baseline
    would be issued; ``strained`` defers it by ``retry_sec``. A missing checkpoint table issues
    nothing (``visual_baseline_checkpoint_missing``)."""
    import json

    from sqlalchemy import text

    from orion.reverie.baseline import schedule

    with _get_engine().begin() as conn:
        if not conn.execute(text("SELECT to_regclass('visual_baseline_checkpoint')")).scalar():
            return None, "visual_baseline_checkpoint_missing"
        row = conn.execute(text("SELECT state FROM visual_baseline_checkpoint WHERE id = 1 FOR UPDATE")).scalar()
        if row is None:
            return None, "visual_baseline_checkpoint_missing"
        if isinstance(row, str):
            row = json.loads(row)
        eligibility, state, reason = schedule(activity, row, now=now, policy=policy, arousal_level=arousal_level)
        conn.execute(text("UPDATE visual_baseline_checkpoint SET state = CAST(:state AS jsonb) WHERE id = 1"),
                     {"state": json.dumps(state)})
        return eligibility, reason


def painting_act_attempt_rows(actor: str, verb: str, secs: float) -> list[dict]:
    """The act-ledger rows the self-monitor gate reads (``orion.self_monitor.gate.last_attempt_sql``):
    this actor's acts opened in the last ``secs``. Raises on a failed read (the gate treats that as
    "unreadable ledger", never as a refusal)."""
    from sqlalchemy import text

    from orion.self_monitor.gate import last_attempt_sql

    with _get_engine().connect() as conn:
        rows = conn.execute(text(last_attempt_sql("sqlalchemy")),
                            {"actor": actor, "verb": verb, "secs": float(secs)}).mappings().all()
    return [dict(r) for r in rows]


def visual_baseline_deferral() -> dict | None:
    """The waking baseline painting's current run of arousal deferrals, as the painting
    self-start's scheduler records it (``orion.reverie.baseline.DEFERRAL_KEY``: reason, since, last_at), or None
    (none recorded, no checkpoint table, or the read failed). Never raises.

    2026-10-18 12:07 -> 10-20: arousal read strained (cabinet heat + GPU queue) and every due
    baseline was deferred; the painting-gap alert blamed the GPU controller instead."""
    try:
        from sqlalchemy import text

        engine = _get_engine()
        with engine.connect() as conn:
            if not conn.execute(text("SELECT to_regclass('visual_baseline_checkpoint')")).scalar():
                return None
            row = conn.execute(text(_BASELINE_DEFERRAL_SQL)).first()
            value = row[0] if row else None
            if isinstance(value, str):
                import json

                value = json.loads(value)
            return value if isinstance(value, dict) and value.get("reason") else None
    except Exception as exc:
        logger.warning("visual_baseline_deferral query failed err=%s", exc)
        return None


def visual_attempt_failure_streak() -> int | None:
    """How many painting attempts in a row produced nothing (newest first, back to the last
    produced one, within the painting-age lookback). None if the read failed. Never raises.

    Incident 2026-10-16 -> 10-20: 35 attempts in a row ended `abandoned` (gpu2 faulted, the pool
    granted no diffusion hold). History 2026-09-14 -> 10-19 (405 attempts): every streak of 6 or
    more was an outage (35; 16 = the 10-09/10 controller incident; 9 on 10-08 and 09-25), and the
    longest ordinary streak was 5. See evals/test_attempt_streak_replay.py."""
    try:
        from sqlalchemy import text

        engine = _get_engine()
        with engine.connect() as conn:
            if not conn.execute(text("SELECT to_regclass('reverie_visual_attempt')")).scalar():
                return None
            row = conn.execute(text(_ATTEMPT_STREAK_SQL), {"days": _PAINTING_AGE_LOOKBACK_DAYS}).first()
            return int(row[0]) if row else None
    except Exception as exc:
        logger.warning("visual_attempt_failure_streak query failed err=%s", exc)
        return None


def load_latest_visual_chain_continuity_state(*, with_identity: bool = False):
    """Most recent visual-chain row's `prior_description`, `continuity_
    streak`, AND `context_slot_rotation`, in ONE round trip (review finding
    on the original 2-value version: two separate single-column SELECTs
    against the same latest row wasted a full connect+query cycle every
    tick, and left a theoretical window where the two reads could observe
    different rows if a write ever raced between them -- currently
    prevented only by the single-flight/sequential-worker guarantee
    documented in visual_chain.py's module docstring, not something this
    query should have to rely on to be correct. Patch 7 adds a third value
    from the SAME row/read rather than a fourth gathered call, for the
    identical reason).

    Returns `(prior_description, continuity_streak, context_slot_rotation)`:
      - `prior_description`: the continuity input the next run's prompt is
        built from (design doc §2/§5).
      - `continuity_streak`: how many CONSECUTIVE recent runs used real
        continuity in their prompt -- reads `chain_json.continuity_streak`,
        a small int this service itself writes on every run (design doc
        §15, `visual_chain.py::resolve_visual_chain_continuity`). NOT
        derived from `prior_description`'s own nullness, which reflects
        "did this run get a real caption" and would keep climbing even
        through a run whose PROMPT was forcibly reset. Missing/unparsable
        on an older pre-Patch-4 row degrades to 0 -- the honest "no streak
        recorded yet" answer, same direction a missing counter should fail
        in (under-count, never over-count, so a bad read causes an extra
        continuity run at worst, never gets stuck skipping resets forever).
      - `context_slot_rotation`: a monotonically increasing counter this
        service writes on every run (design doc §18,
        `visual_chain.py::select_context_slot`), used to round-robin which
        ONE of {context_text, self_study_text, memory_text} actually enters
        the prompt each run -- see that function's own docstring for why
        only one, ever. Missing/unparsable on a pre-Patch-7 row degrades to
        0, same direction as `continuity_streak`.

    Read-only, best-effort: `(None, 0, 0)` on any error or empty table, so a
    lookup failure degrades to "no continuity yet, nothing to cap, start
    rotation at slot 0" (the same prompt a first-ever run uses) rather than
    breaking the tick.

    Only rows that recorded continuity state count (`chain_json ?
    'continuity_streak'`). Rows that never reached a prompt plan -- thermal
    refusals, resource deferrals, deadline abandonments -- carry no continuity
    keys and are skipped, so a deferral no longer resets the streak, the slot
    rotation and `prior_description` to a cold start. Skipping (rather than
    copying the prior state onto those rows) also keeps a deadline row from
    shadowing a production row its abandoned body committed just before it.
    An asked picture (`chain_json.asked_turn` true) is skipped too: it keeps
    its caption, and it must not become the clock's next prompt.
    """
    try:
        from sqlalchemy import text

        engine = _get_engine()
        with engine.connect() as conn:
            row = (
                conn.execute(
                    text(
                        "SELECT chain_id, prior_description, chain_json FROM reverie_visual_chain "
                        "WHERE chain_json ? 'continuity_streak' "
                        "AND COALESCE(chain_json->>'asked_turn','') <> 'true' "
                        "ORDER BY created_at DESC LIMIT 1"
                    )
                )
                .mappings()
                .first()
            )
        if not row:
            return (None, 0, 0, None) if with_identity else (None, 0, 0)
        value = row.get("prior_description")
        prior = str(value).strip() or None if value else None
        cj = row.get("chain_json")
        streak = 0
        rotation = 0
        if isinstance(cj, dict):
            try:
                streak = max(0, int(cj.get("continuity_streak") or 0))
            except (TypeError, ValueError):
                streak = 0
            try:
                rotation = max(0, int(cj.get("context_slot_rotation") or 0))
            except (TypeError, ValueError):
                rotation = 0
        return (prior, streak, rotation, row.get("chain_id")) if with_identity else (prior, streak, rotation)
    except Exception as exc:
        logger.debug("visual chain continuity state load failed: %s", exc)
        return (None, 0, 0, None) if with_identity else (None, 0, 0)


# Cap on the interpretation text handed into a diffusion prompt (§ cap-all-
# collections) -- SpontaneousThoughtV1.interpretation has no length bound of
# its own (it's free LLM narration), but the diffusion model only needs a
# short scene description, not the full text. THIS is the one source of
# truth -- settings.py's reverie_context_char_limit Field imports this
# constant as its default (one-directional import, settings -> store; this
# module still never imports settings, per its own header docstring) rather
# than hardcoding a second, driftable 240.
MAX_REVERIE_CONTEXT_CHARS = 240

def load_latest_reverie_question_context(
    *, char_limit: int | None = None, max_age_sec: float | None = None
) -> "ReverieVisualContextV1 | None":
    """The painting's reverie context-seed: the newest ACCEPTED reverie question (reveries that ask,
    2026-11-24; replaces the retired narrated-thought seed, which read substrate_reverie_thought).

    Only a question code let through is used (not refused, not a none_reason), word-boundary truncated to
    ``char_limit`` (default MAX_REVERIE_CONTEXT_CHARS) and, with ``max_age_sec``, no older than that. The
    question is already shown on Hub's reverie tab, so this opens no new privacy surface.

    Mapped onto the existing ReverieVisualContextV1 shape (a forbid model stored in chain_json) without a
    schema change: ``thought_id`` = ``reverie_question:<id>``, ``text_chain_id`` = ``reverie_thread:<thread_id>``,
    ``coalition`` = an empty snapshot (a question has no coalition), ``evidence_refs`` = the question's seed
    refs. The prefixes make a question seed unmistakable from an old narrated-thought seed in history.
    Read-only, best-effort: None on any error or when there is no fresh accepted question."""
    try:
        from sqlalchemy import text

        from orion.cognition.compactor.truncate import truncate_at_word_boundary
        from orion.schemas.reverie_visual import ReverieVisualContextV1
        from orion.schemas.thought import CoalitionSnapshotV1

        where_sql = (
            "question IS NOT NULL AND btrim(question) <> '' AND refused_reason IS NULL AND none_reason IS NULL"
        )
        params: dict[str, Any] = {}
        if max_age_sec is not None:
            where_sql += " AND created_at > now() - make_interval(secs => :max_age_sec)"
            params["max_age_sec"] = float(max_age_sec)
        with _get_engine().connect() as conn:
            row = conn.execute(
                text(
                    "SELECT question_id, thread_id, question, refs, correlation_id, created_at "
                    f"FROM reverie_question WHERE {where_sql} ORDER BY created_at DESC LIMIT 1"
                ),
                params,
            ).mappings().first()
        if not row:
            return None
        limit_chars = MAX_REVERIE_CONTEXT_CHARS if char_limit is None else char_limit
        trimmed, _truncated = truncate_at_word_boundary(str(row["question"]).strip(), limit_chars)
        if not trimmed:
            return None
        created = row["created_at"]
        if isinstance(created, datetime) and created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        return ReverieVisualContextV1(
            text=trimmed,
            thought_id=f"reverie_question:{row['question_id']}",
            thought_correlation_id=str(row.get("correlation_id") or row["question_id"]),
            thought_created_at=created,
            text_chain_id=f"reverie_thread:{row['thread_id']}",
            coalition=CoalitionSnapshotV1(attended_node_ids=[], selected_open_loop_id=None, open_loop_ids=[],
                                          generated_at=created),
            evidence_refs=[str(r) for r in (row.get("refs") or [])][:50],
        )
    except Exception as exc:
        logger.debug("reverie question context-seed load failed: %s", exc)
        return None


# Cap on the self-study body handed into a diffusion prompt (§ cap-all-
# collections). Was 400 chars (real bodies average ~1080 chars, measured
# live 2026-08-27) until Patch 7 (design doc §18) found the REAL binding
# constraint isn't the 400-char cap at all -- it's the diffusion model's
# CLIP text encoder, which silently truncates any prompt over 77 tokens
# (verified live with the actual tokenizer: a real self-study body at the
# 400-char cap alone tokenizes to 104 tokens WITH its framing prefix,
# already over budget by itself, before prior_description or a style
# suffix are even added). 150 chars keeps this clause (with its "Orion
# recently noticed: " prefix) around 47 tokens -- real margin for
# prior_description/style to coexist. Self-study's dense, jargon-heavy
# prose (hyphens, underscores, table/column names) tokenizes markedly
# worse per character than natural narration (~3.8 chars/token measured,
# vs context_text's ~5 chars/token) -- that is why this cap is tighter
# than MAX_REVERIE_CONTEXT_CHARS despite both feeding the same 77-token
# budget.
MAX_SELF_STUDY_CONTEXT_CHARS = 150

# Where the self-study seed comes from (repointed 2026-11-07, ladder retirement PR 6).
#
# Until then it read `journal_entries` rows from cortex-exec's `skills.self_study.analyze.v1`
# (four window-contrast analyses: vision events, affective state, co-creation signals, concept
# induction). The ONLY trigger of that skill was the dispatch rung's `analyze_self_study_source`
# template, so when dispatch went read-only on 2026-11-05 those rows stopped (last one 11-05
# 16:24Z) and with the dispatch retirement they never come back.
#
# Curiosity has owned self-study since commit a41aa36ea (2026-10-30). Its answer of record for
# each self-inquiry run is one `self_concept_history` row, `produced_by='curiosity_self_inquiry'`:
# first-person prose about what Orion went and counted ("Four prediction-error loops hold 97,976
# of my 201,515 attention rows ..."), ~1,150-1,200 chars, ~6 a day. Read live 2026-11-07: a 6 h
# window holds a fresh row 78.7% of the last 7 days, against 70.7% for the old analysis rows
# over their last 12 days -- the same `ORION_SELF_STUDY_CONTEXT_MAX_AGE_SEC` still fits.
#
# Not the `journal_entries` "curiosity:" rows: those bodies open with bookkeeping ("The answer
# of record is in the graph at 1,192 characters ..."), so their first 150 chars would be no
# self-observation at all. The old prefix allowlist excluded them for a 2026-08-27 privacy
# concern; Juniper's standing rule (2026-10-07) is that there is no privacy boundary between her
# and Orion, so this seed does not re-impose one.
SELF_STUDY_PRODUCED_BY = "curiosity_self_inquiry"


def load_latest_self_study_reflection(
    *, char_limit: int | None = None, max_age_sec: float | None = None, with_identity: bool = False
) -> str | None:
    """Most recent self-study answer -- a second, richer context-seed for the visual chain
    alongside `load_latest_reverie_question_context` (design doc §16).

    Source: curiosity's self-inquiry answer of record, the newest `self_concept_history` row with
    `produced_by = 'curiosity_self_inquiry'` (see the comment above for why this, and why it moved
    from the retired analysis rows). `with_identity` returns its `entry_id` as the source id.

    `char_limit`/`max_age_sec` follow `load_latest_reverie_question_context`'s own contract
    (None = MAX_SELF_STUDY_CONTEXT_CHARS / unbounded). The visual chain passes
    `settings.self_study_context_max_age_sec`; the `created_at` index keeps the read under 1 ms
    (live EXPLAIN ANALYZE, 2026-11-07: 0.31 ms over 8,913 rows).

    Read-only, best-effort: None on any error, empty table, or nothing fresh -- degrades exactly
    like an absent `context_text` does (visual_chain.build_visual_prompt).
    """
    try:
        from sqlalchemy import text

        from orion.cognition.compactor.truncate import truncate_at_word_boundary

        params: dict[str, Any] = {"produced_by": SELF_STUDY_PRODUCED_BY}
        where_sql = "produced_by = :produced_by AND content <> '' AND withdrawn_at IS NULL"
        if max_age_sec is not None:
            # Same now() - make_interval() freshness idiom load_latest_
            # reverie_interpretation already uses.
            where_sql += " AND created_at > now() - make_interval(secs => :max_age_sec)"
            params["max_age_sec"] = float(max_age_sec)

        engine = _get_engine()
        with engine.connect() as conn:
            row = (
                conn.execute(
                    text(
                        f"SELECT content AS body, entry_id AS source_id FROM self_concept_history "
                        f"WHERE {where_sql} ORDER BY created_at DESC LIMIT 1"
                    ),
                    params,
                )
                .mappings()
                .first()
            )
        if not row:
            return None
        value = str(row.get("body") or "").strip()
        if not value:
            return None
        limit_chars = MAX_SELF_STUDY_CONTEXT_CHARS if char_limit is None else char_limit
        trimmed, _truncated = truncate_at_word_boundary(value, limit_chars)
        if with_identity:
            from orion.schemas.reverie_visual import VisualSourceV1
            return VisualSourceV1(source_id=str(row["source_id"]), text=trimmed)
        return trimmed
    except Exception as exc:
        logger.debug("self-study context-seed load failed: %s", exc)
        return None


# Cap on the crystallization summary handed into a diffusion prompt (§
# cap-all-collections). Was 400 chars (matching self_study's old cap) until
# Patch 7 (design doc §18) found the real binding constraint is the
# diffusion model's 77-token CLIP text-encoder budget, not this char count
# -- verified live with the real tokenizer. 180 chars keeps this clause
# (with its "Orion remembers: " prefix) around 44 tokens. Crystallization
# summaries are closer to natural conversational English than self-study's
# jargon-heavy prose (~4 chars/token measured vs self-study's ~3.8), so
# this cap sits between MAX_SELF_STUDY_CONTEXT_CHARS and
# MAX_REVERIE_CONTEXT_CHARS rather than matching either.
MAX_MEMORY_CRYSTALLIZATION_CONTEXT_CHARS = 180

# Episode-memory statements are natural prose under the same diffusion prompt
# budget as legacy crystallization summaries. Keep one cap until the real
# tokenizer demonstrates they need different budgets.
MAX_EPISODE_MEMORY_CONTEXT_CHARS = MAX_MEMORY_CRYSTALLIZATION_CONTEXT_CHARS
EPISODE_MEMORY_MAX_AGE_SEC = 604800.0


def load_episode_memory_seed(
    *,
    char_limit: int | None = None,
    max_age_sec: float = 604800.0,
    with_identity: bool = False,
) -> "Any | None":
    """Least-recently-seeded eligible Stage 2 episode memory.

    This is the approved PR G read seam from the Stage 2 referent-memory
    design. Eligibility is deliberately stricter than ``status='active'``:
    only ``happened``/``about_juniper`` memories with verified evidence may
    seed an image; low-stakes memories must be automatic, while any high-
    stakes memory must have been confirmed. Expired facts are excluded even
    if their lifecycle worker has not changed ``status`` yet.

    The seven-day policy is a hard ceiling: callers may narrow it for testing
    or emergency operation, but cannot widen it through the legacy age env.

    Selection is deterministic and diversity-preserving: memories never used
    by a visual chain sort first, oldest memory first; after every eligible
    memory has appeared, the least-recently-used one wins. Usage is read from
    the visual chain's own typed ``context_selection`` receipt, so a stored
    prompt attempt advances rotation even when generation later fails.

    Read-only and best-effort. With ``with_identity=True``, returns
    ``VisualSourceV1`` so the exact ``memory_id`` follows the prompt into the
    chain receipt; otherwise returns its text. Returns ``None`` on an empty
    set or any database failure.
    """
    try:
        from sqlalchemy import text

        from orion.cognition.compactor.truncate import truncate_at_word_boundary
        from orion.schemas.reverie_visual import VisualSourceV1

        engine = _get_engine()
        with engine.connect() as conn:
            row = (
                conn.execute(
                    text(
                        """
                        WITH eligible AS (
                            SELECT m.memory_id, m.statement, m.created_at
                            FROM episode_memory m
                            WHERE m.purpose IN ('happened', 'about_juniper')
                              AND m.status = 'active'
                              AND m.created_at > now() - make_interval(secs => :max_age_sec)
                              AND (m.expires_at IS NULL OR m.expires_at > now())
                              AND (
                                (m.stakes = 'low' AND m.confirmation_state = 'auto')
                                OR m.confirmation_state = 'confirmed'
                              )
                              AND EXISTS (
                                SELECT 1 FROM episode_memory_evidence ev
                                WHERE ev.memory_id = m.memory_id AND ev.verified IS TRUE
                              )
                              AND NOT EXISTS (
                                SELECT 1 FROM episode_memory_evidence ev
                                WHERE ev.memory_id = m.memory_id AND ev.verified IS NOT TRUE
                              )
                              AND NOT EXISTS (
                                SELECT 1 FROM episode_memory_event e
                                WHERE e.memory_id = m.memory_id
                                  AND e.op IN ('downgraded_voice', 'rejected_invalid')
                              )
                        ), seeded AS (
                            SELECT
                                chain_json->'context_selection'->'source'->>'source_id' AS memory_id,
                                max(created_at) AS last_seeded_at
                            FROM reverie_visual_chain
                            WHERE chain_json->'context_selection'->>'source_kind' = 'episode_memory'
                            GROUP BY 1
                        )
                        SELECT e.memory_id::text AS source_id, e.statement
                        FROM eligible e
                        LEFT JOIN seeded s ON s.memory_id = e.memory_id::text
                        WHERE btrim(e.statement) <> ''
                        ORDER BY s.last_seeded_at ASC NULLS FIRST,
                                 e.created_at ASC,
                                 e.memory_id ASC
                        LIMIT 1
                        """
                    ),
                    {"max_age_sec": min(float(max_age_sec), EPISODE_MEMORY_MAX_AGE_SEC)},
                )
                .mappings()
                .first()
            )
        if not row:
            return None
        value = str(row.get("statement") or "").strip()
        source_id = str(row.get("source_id") or "").strip()
        if not value or not source_id:
            return None
        limit_chars = MAX_EPISODE_MEMORY_CONTEXT_CHARS if char_limit is None else char_limit
        trimmed, _truncated = truncate_at_word_boundary(value, limit_chars)
        if with_identity:
            return VisualSourceV1(source_id=source_id, text=trimmed)
        return trimmed
    except Exception as exc:
        logger.debug("episode memory visual context-seed load failed: %s", exc)
        return None


def load_latest_memory_crystallization(
    *, char_limit: int | None = None, max_age_sec: float | None = None, with_identity: bool = False
) -> str | None:
    """Most recent GENUINELY REVIEWED memory crystallization's `summary` --
    a third context-seed for the visual chain (design doc §17), sourced
    from the Recall system's `memory_crystallizations` table.

    Deliberately unfiltered by content (verbatim `summary`, whatever it
    holds) -- an explicit design decision (Juniper, 2026-08-27), reversing
    Patch 5's declined-candidate call on this same table. That reversal
    rests on audience, not content: the only consumer of this function's
    output is this service's own `reverie_visual_chain` row via
    `reverie_routes.py`'s `/api/reverie/visual/recent`, which has no
    `ports:` mapping and no auth/multi-user surface -- Juniper is the only
    possible viewer, and she is also the original source of everything
    this table holds. See design doc §17 for the full writeup.

    **Real correction, caught live 2026-08-28 (design doc §20)**: this
    function originally filtered on `status = 'active'` alone, described
    in this docstring as meaning the crystallization pipeline's "own
    governor already accepted" the content. Verified against real data
    that this is FALSE for most of the table: `orion.memory.crystallization
    .formation_policy.AUTO_ACTIVE_KINDS` (`semantic`, `episode`,
    `open_loop`, `procedure`) sets `status='active'` immediately on
    creation, with NO governor review at all -- confirmed live via
    `memory_crystallization_history` (the pipeline's own audit trail):
    of 652 real `active` rows (live, 2026-08-28), only 21 distinct
    crystallizations have ANY history entry at all, and every one of those
    21 (`kind='stance'`, the one kind `formation_policy.py` actually
    routes to `GOVERNOR_QUEUE`) carries a real `op='approve'` (actor
    `orion_journal`) -- 5 of those 21 also carry later `evidence_removed`
    entries, which is why the raw history-table row count for this set is
    28, not 21; the entity count that matters here is 21. The other 631 --
    including the row that triggered this fix, a `kind='semantic'`
    IT-troubleshooting aside that became a "shared-life memory" and got
    rendered into a generated image with zero review -- were never
    approved by anyone or anything. `status='active'` alone was never a
    meaningful governance signal for this reader; it was a lifecycle
    default most rows get by
    construction.

    Fixed: this reader now also requires a real `memory_crystallization_
    history` row with `op='approve'` for the same `crystallization_id` --
    the pipeline's own actual, auditable "someone/something made a
    deliberate decision about this" signal, not the near-universal
    `status='active'` default. This narrows the real candidate pool a lot
    (21 rows as of this fix, vs. 651+ under the old filter) -- an accepted
    tradeoff: a context-seed that is honestly sparse beats one that
    surfaces content nobody ever actually reviewed.

    `char_limit`/`max_age_sec` follow the other two context-seed readers'
    contract exactly (None = MAX_MEMORY_CRYSTALLIZATION_CONTEXT_CHARS /
    unbounded).

    Read-only, best-effort: None on any error, empty table, or nothing
    both `status='active'` AND actually approved -- degrades exactly like
    an absent `context_text` does (visual_chain.build_visual_prompt).
    """
    try:
        from sqlalchemy import text

        from orion.cognition.compactor.truncate import truncate_at_word_boundary

        where_sql = (
            "mc.status = 'active' AND mc.summary <> '' AND EXISTS ("
            "  SELECT 1 FROM memory_crystallization_history h"
            "  WHERE h.crystallization_id = mc.crystallization_id AND h.op = 'approve'"
            ")"
        )
        params: dict[str, Any] = {}
        if max_age_sec is not None:
            where_sql += " AND mc.created_at > now() - make_interval(secs => :max_age_sec)"
            params["max_age_sec"] = float(max_age_sec)

        engine = _get_engine()
        with engine.connect() as conn:
            row = (
                conn.execute(
                    text(
                        f"SELECT mc.summary, mc.crystallization_id AS source_id FROM memory_crystallizations mc WHERE {where_sql} "
                        "ORDER BY mc.created_at DESC LIMIT 1"
                    ),
                    params,
                )
                .mappings()
                .first()
            )
        if not row:
            return None
        value = str(row.get("summary") or "").strip()
        if not value:
            return None
        limit_chars = (
            MAX_MEMORY_CRYSTALLIZATION_CONTEXT_CHARS if char_limit is None else char_limit
        )
        trimmed, _truncated = truncate_at_word_boundary(value, limit_chars)
        if with_identity:
            from orion.schemas.reverie_visual import VisualSourceV1
            return VisualSourceV1(source_id=str(row["source_id"]), text=trimmed)
        return trimmed
    except Exception as exc:
        logger.debug("memory crystallization context-seed load failed: %s", exc)
        return None


def acknowledge_visual_production(chain, artifact):
    """Verify stored bytes and atomically acknowledge this run, including hash reuse.

    The chain must exist first. A failed acknowledgement leaves an explicit null
    receipt, so the historical activity predicate can never credit a new failure.
    """
    from hashlib import sha256
    from pathlib import Path
    from sqlalchemy import text
    from orion.schemas.reverie_visual import VisualProductionReceiptV1

    try:
        data = Path(artifact.path).read_bytes()
        if not data or len(data) != artifact.bytes or sha256(data).hexdigest() != artifact.sha256:
            raise ValueError("stored artifact integrity mismatch")
        receipt = VisualProductionReceiptV1(
            chain_id=chain.chain_id, attempt_id=chain.chain_id,
            sha256=artifact.sha256, bytes=artifact.bytes, path=artifact.path,
            produced_at=artifact.created_at,
        )
        with _get_engine().begin() as conn:
            prior = conn.execute(text("SELECT chain_json->'production_receipt' AS receipt FROM reverie_visual_chain WHERE chain_id=:id FOR UPDATE"),
                                 {"id": chain.chain_id}).mappings().first()
            if prior and prior["receipt"]:
                existing_receipt = VisualProductionReceiptV1.model_validate(prior["receipt"])
                if (existing_receipt.sha256 != artifact.sha256
                        or existing_receipt.bytes != artifact.bytes
                        or existing_receipt.chain_id != chain.chain_id
                        or existing_receipt.attempt_id != chain.chain_id):
                    raise ValueError("attempt already acknowledged a different artifact")
                canonical = conn.execute(text("SELECT bytes, path FROM reverie_visual_artifact WHERE sha256=:sha"),
                                         {"sha": existing_receipt.sha256}).mappings().one()
                canonical_data = Path(canonical["path"]).read_bytes()
                if (canonical["path"] != existing_receipt.path
                        or canonical["bytes"] != existing_receipt.bytes
                        or len(canonical_data) != existing_receipt.bytes
                        or sha256(canonical_data).hexdigest() != existing_receipt.sha256):
                    raise ValueError("acknowledged canonical artifact integrity mismatch")
                return existing_receipt
            conn.execute(text("""
                INSERT INTO reverie_visual_artifact
                (sha256, chain_id, step_index, mime, bytes, width, height, path, description, created_at)
                VALUES (:sha256, :chain_id, :step_index, :mime, :bytes, :width, :height, :path, :description, :created_at)
                ON CONFLICT (sha256) DO NOTHING
            """), artifact.model_dump())
            existing = conn.execute(text("SELECT bytes, path FROM reverie_visual_artifact WHERE sha256=:sha"),
                                    {"sha": artifact.sha256}).mappings().one()
            existing_data = Path(existing["path"]).read_bytes()
            if (existing["bytes"] != len(data) or len(existing_data) != len(data)
                    or sha256(existing_data).hexdigest() != artifact.sha256):
                raise ValueError("existing content-addressed artifact integrity mismatch")
            # Preserve the canonical artifact pointer on duplicate-byte runs.
            receipt.path = existing["path"]
            result = conn.execute(text("""
                UPDATE reverie_visual_chain SET chain_json =
                    jsonb_set(chain_json, '{production_receipt}', CAST(:receipt AS jsonb))
                WHERE chain_id=:chain_id AND terminal_reason='max_steps'
                  AND chain_json->>'artifact_sha256'=:sha
                  AND chain_json ? 'production_receipt'
                RETURNING chain_json->'production_receipt' AS receipt
            """), {"receipt": receipt.model_dump_json(), "chain_id": chain.chain_id, "sha": artifact.sha256}).first()
            if result is None:
                raise ValueError("matching production chain missing")
        return receipt
    except Exception as exc:
        logger.warning("visual production acknowledgement failed chain=%s err=%s", chain.chain_id, exc)
        return None


# Receipt rows join by hash, allowing identical bytes produced by distinct runs.
# Historical rows require their own artifact; a deadline row itself never counts,
# while a committed abandoned body is still found through its own chain ID.
_VISUAL_PRODUCTION_SQL = """
WITH production AS (
    SELECT c.chain_id, a.sha256, c.chain_json->'production_receipt' AS receipt,
           CASE WHEN c.chain_json ? 'production_receipt'
                THEN (c.chain_json->'production_receipt'->>'produced_at')::timestamptz
                ELSE a.created_at END AS produced_at,
           CASE WHEN COALESCE(c.chain_json->>'asked_turn','') = 'true' THEN true ELSE false END AS asked_turn
    FROM reverie_visual_chain c
    JOIN reverie_visual_artifact a ON a.sha256=c.chain_json->>'artifact_sha256'
    WHERE c.terminal_reason='max_steps' AND a.bytes>0 AND length(trim(a.path))>0
      AND (
        (NOT (c.chain_json ? 'production_receipt') AND a.chain_id=c.chain_id)
        OR (
          c.chain_json->'production_receipt'->>'chain_id'=c.chain_id
          AND c.chain_json->'production_receipt'->>'attempt_id'=c.chain_id
          AND c.chain_json->'production_receipt'->>'sha256'=a.sha256
          AND c.chain_json->'production_receipt'->>'path'=a.path
          AND (c.chain_json->'production_receipt'->>'bytes')::bigint=a.bytes
          AND c.chain_json->'production_receipt'->>'produced_at' IS NOT NULL
        )
      )
)
"""
_VISUAL_ACTIVITY_SQL = _VISUAL_PRODUCTION_SQL + """
, latest AS (
    SELECT * FROM production WHERE NOT asked_turn
    ORDER BY produced_at DESC, chain_id DESC LIMIT 1
), attempt AS (
    SELECT created_at, terminal_reason, chain_json FROM reverie_visual_chain
    ORDER BY created_at DESC, chain_id DESC LIMIT 1
)
SELECT l.chain_id AS last_success_chain_id, l.sha256 AS last_success_sha256,
       l.produced_at AS last_success_at, t.created_at AS last_attempt_at,
       CASE WHEN t.terminal_reason='thermal_refused' THEN 'deferred_thermal'
            WHEN t.terminal_reason='resource_deferred' THEN 'deferred_resource'
            WHEN t.terminal_reason='generation_failed' THEN 'failed'
            WHEN t.terminal_reason='run_deadline_exceeded' THEN 'unknown'
            WHEN EXISTS (SELECT 1 FROM production p WHERE p.chain_id=(
                SELECT chain_id FROM reverie_visual_chain ORDER BY created_at DESC, chain_id DESC LIMIT 1
            )) THEN 'produced' ELSE 'failed' END AS last_attempt_outcome
FROM (SELECT 1) anchor LEFT JOIN latest l ON true LEFT JOIN attempt t ON true
"""


def load_visual_activity():
    from sqlalchemy import text
    from orion.schemas.reverie_visual import VisualActivityV1

    try:
        with _get_engine().connect() as conn:
            row = dict(conn.execute(text(_VISUAL_ACTIVITY_SQL)).mappings().one())
            if conn.execute(text("SELECT to_regclass('reverie_visual_attempt')")).scalar():
                active = conn.execute(text(_VISUAL_PRODUCTION_SQL + """
                    SELECT a.attempt_id FROM reverie_visual_attempt a
                    WHERE a.outcome IN ('active','unknown')
                      AND NOT EXISTS (SELECT 1 FROM production p WHERE p.chain_id=a.attempt_id
                                      AND p.receipt IS NOT NULL AND p.receipt <> 'null'::jsonb)
                    ORDER BY a.started_at DESC LIMIT 1
                """)).scalar()
                row["active_attempt_id"] = active
        if row["last_attempt_at"] is None:
            row["last_attempt_outcome"] = None
        return VisualActivityV1(history_status="ok", **row)
    except Exception as exc:
        logger.warning("visual activity unavailable: %s", exc)
        return VisualActivityV1(history_status="unavailable")


def _reconcile_visual_attempt(conn, attempt):
    """One bounded reconciliation, based solely on the valid production join."""
    from sqlalchemy import text
    from orion.schemas.reverie_visual import (VisualProductionReceiptV1, VisualExecutionReceiptV1,
                                             VisualContextSelectionV1, VisualRunRequestV1)

    if attempt["outcome"] not in {"active", "unknown"}:
        return attempt
    row = conn.execute(text(_VISUAL_PRODUCTION_SQL + """
        SELECT p.receipt, c.chain_json FROM production p
        JOIN reverie_visual_chain c ON c.chain_id=p.chain_id WHERE p.chain_id=:id
          AND p.receipt IS NOT NULL AND p.receipt <> 'null'::jsonb
    """), {"id": attempt["attempt_id"]}).mappings().first()
    if row is None:
        return attempt
    receipt = VisualProductionReceiptV1.model_validate(row["receipt"])
    payload = row["chain_json"]
    selection = (VisualContextSelectionV1.model_validate(payload["context_selection"])
                 if payload.get("context_selection") else None)
    source_refs = ([selection.reverie.thought_id, selection.reverie.text_chain_id]
                   if selection and selection.reverie else
                   [selection.source.source_id] if selection and selection.source else [])
    execution_receipt = VisualExecutionReceiptV1(
        request=VisualRunRequestV1.model_validate(attempt["request_json"]),
        attempt_id=attempt["attempt_id"], outcome="produced", gate_reason="production_reconciled",
        thermal_gate=payload.get("thermal_gate") or {},
        source_selection_status="selected" if selection else "source_selection_not_reached",
        source_kind=selection.source_kind if selection else None, source_refs=source_refs,
        artifact_persisted=True, production_receipt=receipt,
    )
    result = {
        "ok": True, "ran": True, "outcome": "produced", "reason": "production_reconciled",
        "attempt_id": attempt["attempt_id"], "chain_id": receipt.chain_id,
        "artifact_persisted": True, "artifact_sha256": receipt.sha256,
        "produced_at": receipt.produced_at.isoformat(),
        "production_receipt": receipt.model_dump(mode="json"),
        "execution_receipt": execution_receipt.model_dump(mode="json"),
    }
    conn.execute(text("UPDATE reverie_visual_attempt SET outcome='produced', result_json=CAST(:result AS jsonb) WHERE dispatch_id=:id"),
                 {"id": attempt["dispatch_id"], "result": json.dumps(result)})
    return {**attempt, "outcome": "produced", "result_json": result}


def _visual_dispatch_replay(conn, request):
    from sqlalchemy import text

    if not request.dispatch_id:
        return None
    replay = conn.execute(text("SELECT * FROM reverie_visual_attempt WHERE dispatch_id=:id FOR UPDATE"),
                          {"id": request.dispatch_id}).mappings().first()
    if replay is None:
        return None
    # A dispatch ID identifies one immutable request, not reusable permission.
    if replay["request_json"] != request.model_dump(mode="json"):
        return {"ok": False, "ran": False, "outcome": "failed", "reason": "dispatch_request_mismatch"}
    replay = _reconcile_visual_attempt(conn, replay)
    return replay["result_json"] or {"ok": True, "ran": False, "outcome": "unknown", "reason": "attempt_unresolved", "attempt_id": replay["attempt_id"]}


def replay_visual_attempt(request):
    """Read/reconcile an existing dispatch without authorizing any new work."""
    from sqlalchemy import text

    if not request.dispatch_id:
        return None
    with _get_engine().begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(719031340)"))
        # Existing ordinary renders remain usable before the additive baseline
        # migration; enabled new claims still require the table and fail closed.
        if not conn.execute(text("SELECT to_regclass('reverie_visual_attempt')")).scalar():
            return None
        return _visual_dispatch_replay(conn, request)


def _generate_in_flight(stage: dict, now: datetime, window_sec: float | None, *,
                        unparseable: bool) -> bool:
    """Whether the stage records a generate that started inside `window_sec`.
    `unparseable` is the answer for a garbled start time."""
    if window_sec is None or stage.get("stage") != "generating":
        return False
    try:
        started = datetime.fromisoformat(stage["generating_started_at"])
        return (now - started).total_seconds() < window_sec
    except (KeyError, TypeError, ValueError):
        return unparseable


def _open_attempt_release(attempt, now: datetime, *, max_age_sec: float | None,
                          in_flight_window_sec: float | None) -> str | None:
    """Why an open (active/unknown, not produced) attempt may stop blocking claims, or None.

    `abandoned_in_flight`: a durable run abandoned it while a generate was in flight
    and the process died before that generate recorded its exit (garbled start: held).
    `attempt_expired`: claimed longer ago than `max_age_sec`, so no run is still
    driving it -- unless a generate is recorded inside the in-flight window.
    """
    stage = attempt.get("stage_json") or {}
    if (in_flight_window_sec is not None and attempt["outcome"] == "unknown" and stage.get("abandoned_at")
            and not _generate_in_flight(stage, now, in_flight_window_sec, unparseable=True)):
        return "abandoned_in_flight"
    if (max_age_sec is not None and (now - attempt["started_at"]).total_seconds() > max_age_sec
            and not _generate_in_flight(stage, now, in_flight_window_sec, unparseable=False)):
        return "attempt_expired"
    return None


def claim_visual_attempt(request, *, retry_sec: float, now: datetime,
                         abandoned_in_flight_window_sec: float | None = None,
                         attempt_max_age_sec: float | None = None):
    """Serialize claims across replicas and reread activity under the same lock.

    Returns (attempt_id, replay_result). An open (active/unknown) attempt blocks the
    claim: cancelling an asyncio waiter cannot prove a diffusion thread has stopped.
    A durable production receipt reconciles it to produced. Both the durable prepare
    and legacy run-once callers pass the two release rules below; a released attempt
    becomes `abandoned` (non-blocking; its replay reports `unknown`). A produced
    attempt is never released.

    `abandoned_in_flight_window_sec`: an attempt a durable run abandoned while its
    generate was in flight is held `unknown` until that generate records its exit. If
    the process died first, the exit is never written; once the generate started
    longer ago than this window (2x the generate deadline, past the diffusion
    timeout) it is released. Skipped on a database without `stage_json`, which
    cannot hold durable attempts.

    `attempt_max_age_sec`: backstop for an attempt nothing ever closed (lost
    abandon, crash mid-run): one claimed longer ago than this is released with
    result reason `attempt_expired`, unless a generate is recorded in flight.
    """
    from datetime import timedelta
    from uuid import uuid4
    from sqlalchemy import text

    dispatch_id = request.dispatch_id or f"manual-{uuid4()}"
    need = request.visual_baseline
    with _get_engine().begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(719031340)"))
        replay = _visual_dispatch_replay(conn, request)
        if replay is not None:
            return None, replay
        blocking = None
        open_rows = conn.execute(text("SELECT * FROM reverie_visual_attempt WHERE outcome IN ('active','unknown') "
                                      "ORDER BY started_at FOR UPDATE")).mappings().all()
        for row in open_rows:
            # Positive production evidence first: a produced attempt is never released.
            row = _reconcile_visual_attempt(conn, dict(row))
            if row["outcome"] == "produced":
                continue
            release = _open_attempt_release(row, now, max_age_sec=attempt_max_age_sec,
                                            in_flight_window_sec=abandoned_in_flight_window_sec)
            if release == "abandoned_in_flight":
                conn.execute(text("UPDATE reverie_visual_attempt SET outcome=:abandoned WHERE dispatch_id=:id"),
                             {"abandoned": VISUAL_ATTEMPT_ABANDONED, "id": row["dispatch_id"]})
            elif release == "attempt_expired":
                logger.warning("visual attempt expired attempt=%s outcome=%s started_at=%s",
                               row["attempt_id"], row["outcome"], row["started_at"])
                result = {"ok": False, "ran": False, "outcome": "unknown", "reason": "attempt_expired",
                          "attempt_id": row["attempt_id"], "expired_outcome": row["outcome"],
                          "expired_at": now.isoformat(),
                          "expired_result": row.get("result_json")}
                conn.execute(text("UPDATE reverie_visual_attempt SET outcome=:abandoned, "
                                  "result_json=CAST(:result AS jsonb) WHERE dispatch_id=:id"),
                             {"abandoned": VISUAL_ATTEMPT_ABANDONED, "id": row["dispatch_id"],
                              "result": json.dumps(result, default=str)})
            elif blocking is None:
                blocking = row
        if blocking is not None:
            return None, {"ok": True, "ran": False, "outcome": "deferred_busy", "reason": "attempt_unresolved",
                          "attempt_id": blocking["attempt_id"]}
        if need:
            activity = conn.execute(text(_VISUAL_ACTIVITY_SQL)).mappings().one()
            if (activity["last_success_at"] != need.last_success_at
                    or activity["last_success_chain_id"] != need.last_success_chain_id
                    or activity["last_success_sha256"] != need.last_success_sha256):
                return None, {"ok": True, "ran": False, "outcome": "already_satisfied", "reason": "activity_changed"}
        recent = conn.execute(text("SELECT retry_after FROM reverie_visual_attempt ORDER BY started_at DESC LIMIT 1")).scalar()
        if recent and recent > now:
            return None, {"ok": True, "ran": False, "outcome": "deferred_busy", "reason": "retry_cooldown"}
        attempt_id = str(uuid4())
        conn.execute(text("""
            INSERT INTO reverie_visual_attempt
            (dispatch_id, need_id, attempt_id, started_at, retry_after, outcome, request_json)
            VALUES (:dispatch, :need, :attempt, :now, :retry, 'active', CAST(:request AS jsonb))
        """), {"dispatch": dispatch_id, "need": need.need_id if need else None,
                 "attempt": attempt_id, "now": now, "retry": now + timedelta(seconds=retry_sec),
                 "request": request.model_dump_json()})
        return attempt_id, None


def finish_visual_attempt(attempt_id: str, result: dict) -> None:
    from sqlalchemy import text
    with _get_engine().begin() as conn:
        conn.execute(text("UPDATE reverie_visual_attempt SET outcome=:outcome, result_json=CAST(:result AS jsonb) WHERE attempt_id=:id"),
                     {"id": attempt_id, "outcome": result["outcome"], "result": json.dumps(result)})


class VisualStageStoreUnavailable(RuntimeError):
    """`reverie_visual_attempt` or its `stage_json` column is not installed.

    The durable step path checkpoints every stage there; without it a replayed
    prepare would recompute (advancing rotation, re-interpreting) and a replayed
    generate would re-render. Steps refuse instead of falling back.
    """


# Durable steps release an attempt with this outcome when no GPU work can still be
# running for it. Not in ('active','unknown'), so it never blocks a later claim; its
# result_json reports `unknown`, so a replay never scores it as Orion failing.
VISUAL_ATTEMPT_ABANDONED = "abandoned"
_ATTEMPT_COLUMNS = ("dispatch_id, need_id, attempt_id, started_at, retry_after, outcome, "
                    "request_json, result_json, stage_json")


def _require_visual_stage_store(conn) -> None:
    from sqlalchemy import text

    if not conn.execute(text("SELECT to_regclass('reverie_visual_attempt')")).scalar():
        raise VisualStageStoreUnavailable("reverie_visual_attempt missing")
    has_column = conn.execute(text(
        "SELECT 1 FROM pg_attribute WHERE attrelid = to_regclass('reverie_visual_attempt') "
        "AND attname = 'stage_json' AND NOT attisdropped"
    )).scalar()
    if not has_column:
        raise VisualStageStoreUnavailable(
            "reverie_visual_attempt.stage_json missing: apply "
            "services/orion-sql-db/manual_migration_reverie_visual_attempt_stage.sql"
        )


def _attempt_row(row) -> dict:
    out = dict(row)
    out["stage_json"] = dict(out.get("stage_json") or {})
    return out


def load_visual_attempt_for_dispatch(request):
    """The attempt row already claimed for `request.dispatch_id`, reconciled, or None.

    `request_mismatch=True` marks a dispatch id reused for a different request (a
    dispatch id is one immutable request, never reusable permission).
    """
    from sqlalchemy import text

    if not request.dispatch_id:
        return None
    with _get_engine().begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(719031340)"))
        _require_visual_stage_store(conn)
        row = conn.execute(text(f"SELECT {_ATTEMPT_COLUMNS} FROM reverie_visual_attempt "
                                "WHERE dispatch_id=:id FOR UPDATE"),
                           {"id": request.dispatch_id}).mappings().first()
        if row is None:
            return None
        row = _attempt_row(row)
        if row["request_json"] != request.model_dump(mode="json"):
            return {**row, "request_mismatch": True}
        return _attempt_row(_reconcile_visual_attempt(conn, row))


def load_visual_attempt(attempt_id: str):
    """One attempt row by attempt_id (== chain_id), reconciled, or None."""
    from sqlalchemy import text

    with _get_engine().begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(719031340)"))
        _require_visual_stage_store(conn)
        row = conn.execute(text(f"SELECT {_ATTEMPT_COLUMNS} FROM reverie_visual_attempt "
                                "WHERE attempt_id=:id FOR UPDATE"),
                           {"id": attempt_id}).mappings().first()
        if row is None:
            return None
        return _attempt_row(_reconcile_visual_attempt(conn, _attempt_row(row)))


def update_visual_stage(attempt_id: str, mutate, *, release_abandoned: bool = False):
    """Read-modify-write one attempt's `stage_json` under the claim advisory lock.

    `mutate(stage, row)` returns the new stage dict, or None to leave it unchanged.
    `release_abandoned=True` is positive evidence that this attempt's generate work has
    stopped: an attempt the run already abandoned while that work was in flight (held
    `unknown` because a diffusion thread might still be running) becomes `abandoned`
    and stops blocking later claims. Returns the row as stored, or None if missing.
    """
    from sqlalchemy import text

    with _get_engine().begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(719031340)"))
        _require_visual_stage_store(conn)
        row = conn.execute(text(f"SELECT {_ATTEMPT_COLUMNS} FROM reverie_visual_attempt "
                                "WHERE attempt_id=:id FOR UPDATE"),
                           {"id": attempt_id}).mappings().first()
        if row is None:
            return None
        row = _attempt_row(row)
        new_stage = mutate(dict(row["stage_json"]), row)
        outcome = row["outcome"]
        stage = row["stage_json"] if new_stage is None else new_stage
        if release_abandoned and outcome == "unknown" and stage.get("abandoned_at"):
            outcome = VISUAL_ATTEMPT_ABANDONED
        if new_stage is None and outcome == row["outcome"]:
            return row
        conn.execute(text("UPDATE reverie_visual_attempt SET stage_json=CAST(:stage AS jsonb), "
                          "outcome=:outcome WHERE attempt_id=:id"),
                     {"id": attempt_id, "stage": json.dumps(stage), "outcome": outcome})
        return {**row, "stage_json": stage, "outcome": outcome}


def abandon_visual_attempt(attempt_id: str | None, *, dispatch_id: str | None, reason: str, now: datetime,
                           in_flight_window_sec: float, request_json: dict | None = None):
    """Close an attempt the durable run gave up on. Idempotent; never touches a closed one,
    nor one claimed for a different dispatch (returned with `dispatch_mismatch=True`).

    `attempt_id=None` (the run never saw prepare's reply) resolves the attempt by
    `dispatch_id`; one claimed for a different request under that dispatch id
    (`request_json` mismatch) is a `dispatch_mismatch`. None when there is no row.

    A production receipt found here reconciles to `produced` first. Otherwise the
    attempt becomes `abandoned` (non-blocking), unless a generate started within
    `in_flight_window_sec` may still be running: then it stays `unknown` -- the
    existing no-expiry rule for ambiguous GPU work -- until that generate records its
    own exit (`update_visual_stage(release_abandoned=True)`) or an operator reconciles.
    """
    from sqlalchemy import text

    with _get_engine().begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(719031340)"))
        _require_visual_stage_store(conn)
        if attempt_id is None:
            if not dispatch_id:
                return None
            row = conn.execute(text(f"SELECT {_ATTEMPT_COLUMNS} FROM reverie_visual_attempt "
                                    "WHERE dispatch_id=:id FOR UPDATE"),
                               {"id": dispatch_id}).mappings().first()
            if row is None:
                return None
            if request_json is not None and row["request_json"] != request_json:
                return {**_attempt_row(row), "dispatch_mismatch": True}
            attempt_id = row["attempt_id"]
        else:
            row = conn.execute(text(f"SELECT {_ATTEMPT_COLUMNS} FROM reverie_visual_attempt "
                                    "WHERE attempt_id=:id FOR UPDATE"),
                               {"id": attempt_id}).mappings().first()
            if row is None:
                return None
        if row["dispatch_id"] != dispatch_id:
            return {**_attempt_row(row), "dispatch_mismatch": True}
        row = _attempt_row(_reconcile_visual_attempt(conn, _attempt_row(row)))
        if row["outcome"] not in {"active", "unknown"}:
            return row
        stage = dict(row["stage_json"])
        in_flight = False
        if stage.get("stage") == "generating" and stage.get("generating_started_at"):
            try:
                started = datetime.fromisoformat(stage["generating_started_at"])
                in_flight = (now - started).total_seconds() < in_flight_window_sec
            except (TypeError, ValueError):
                in_flight = True
        stage.setdefault("abandoned_at", now.isoformat())
        stage["abandon_reason"] = reason
        outcome = "unknown" if in_flight else VISUAL_ATTEMPT_ABANDONED
        result = {"ok": False, "ran": False, "outcome": "unknown", "reason": reason,
                  "attempt_id": attempt_id, "generate_in_flight": in_flight}
        conn.execute(text("UPDATE reverie_visual_attempt SET outcome=:outcome, "
                          "result_json=CAST(:result AS jsonb), stage_json=CAST(:stage AS jsonb) "
                          "WHERE attempt_id=:id"),
                     {"id": attempt_id, "outcome": outcome, "result": json.dumps(result),
                      "stage": json.dumps(stage)})
        return {**row, "outcome": outcome, "result_json": result, "stage_json": stage}


def load_visual_retry_after_sec(now: datetime) -> float | None:
    """Seconds until the shared retry gap `claim_visual_attempt` enforces opens, or None."""
    from sqlalchemy import text

    with _get_engine().connect() as conn:
        latest = conn.execute(text("SELECT retry_after FROM reverie_visual_attempt "
                                   "ORDER BY started_at DESC LIMIT 1")).scalar()
    if latest is None:
        return None
    return max(0.0, (latest - now).total_seconds())


def persist_visual_execution_receipt(chain_id, receipt):
    from sqlalchemy import text
    try:
        with _get_engine().begin() as conn:
            conn.execute(text("UPDATE reverie_visual_chain SET chain_json=jsonb_set(chain_json, '{execution_receipt}', CAST(:receipt AS jsonb)) WHERE chain_id=:id"),
                         {"id": chain_id, "receipt": receipt.model_dump_json()})
        return True
    except Exception:
        logger.exception("visual execution receipt persistence failed chain=%s", chain_id)
        return False


# --- Reveries that ask (Patch 1): the reverie_question table ----------------------------------------
# services/orion-sql-db/manual_migration_reverie_question.sql. Every function below runs on the shared,
# statement-bounded engine through asyncio.to_thread in app/reverie.py. Reads raise (the caller decides
# what an unreadable table means: the gate stays shut); the writes return False on a miss and never raise.


def _rows(sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    from sqlalchemy import text

    with _get_engine().connect() as conn:
        return [dict(r) for r in conn.execute(text(sql), params or {}).mappings().all()]


def load_quiet_gate_rows(stretch_start: datetime | None) -> dict[str, Any]:
    """The broadcast's last winner and newest tick, and how many reverie_question rows exist since the
    stretch began and in the last 24 h. ``stretch_start`` None = read the winner first (two reads).
    Also counts accepted questions still ``offer_status=waiting`` (backlog pause)."""
    from .reverie_seeds import LAST_WINNER_SQL, LATEST_TICK_SQL, OLDEST_TICK_SQL, stretch_start_for

    last_winner = (_rows(LAST_WINNER_SQL) or [{}])[0].get("last_winner_at")
    latest_tick = (_rows(LATEST_TICK_SQL) or [{}])[0].get("latest_tick_at")
    oldest_tick = (_rows(OLDEST_TICK_SQL) or [{}])[0].get("oldest_tick_at") if last_winner is None else None
    now = datetime.now(timezone.utc)
    start = stretch_start or stretch_start_for(now, last_winner, oldest_tick)
    counts = _rows(
        "SELECT count(*) FILTER (WHERE created_at >= :start) AS since_stretch, "
        "count(*) FILTER (WHERE created_at > now() - interval '24 hours') AS last_24h "
        "FROM reverie_question WHERE created_at > now() - interval '25 hours' OR created_at >= :start",
        {"start": start},
    )[0]
    # Only focus-bound kinds ever reach offer_status=waiting; count them explicitly so a future
    # mis-route cannot inflate the pause, and so the number matches the focus-scoped gate.
    from orion.schemas.reverie import FOCUS_SEED_KINDS

    waiting = _rows(
        "SELECT count(*) AS n FROM reverie_question "
        "WHERE offer_status = 'waiting' AND question IS NOT NULL "
        "AND refused_reason IS NULL AND none_reason IS NULL "
        "AND seed_kind = ANY(:kinds)",
        {"kinds": sorted(FOCUS_SEED_KINDS)},
    )
    return {
        "last_winner_at": last_winner,
        "latest_tick_at": latest_tick,
        "oldest_tick_at": oldest_tick,
        "rows_since_stretch": int(counts.get("since_stretch") or 0),
        "rows_last_24h": int(counts.get("last_24h") or 0),
        "waiting_count": int((waiting or [{}])[0].get("n") or 0),
    }


def load_reverie_seed_state(lapse_days: float) -> dict[str, Any]:
    """What the seed picker needs: when each kind was last used, which refs are spent (used by a
    reverie in the lapse window), and the thread_id of each thread_key in that window whose thread is not
    closed (Patch 3: a concluded, exhausted or lapsed thread is never joined; the next seed on that
    thread_key starts a new thread). A code-refused row still spends its refs: this read does not
    filter on ``refused_reason``. A lane refusal writes no row, so it spends nothing."""
    rows = _rows(
        "SELECT q.seed_kind, q.seed_refs, q.thread_key, q.thread_id, q.created_at, t.status AS thread_status "
        "FROM reverie_question q LEFT JOIN reverie_thread t ON t.thread_id = q.thread_id "
        "WHERE q.created_at > now() - make_interval(secs => :secs) ORDER BY q.created_at",
        {"secs": float(lapse_days) * 86400.0},
    )
    last_used: dict[str, datetime] = {}
    spent: set[str] = set()
    threads: dict[str, str] = {}
    for r in rows:
        last_used[str(r["seed_kind"])] = r["created_at"]
        spent.update(str(x) for x in (r.get("seed_refs") or []))
        if r.get("thread_status") in (None, "open"):
            threads[str(r["thread_key"])] = str(r["thread_id"])
        else:
            threads.pop(str(r["thread_key"]), None)
    # Last used is read over all time, not only the lapse window: a kind unused for 3 weeks is older
    # than one used 2 weeks ago.
    for r in _rows("SELECT seed_kind, max(created_at) AS at FROM reverie_question GROUP BY 1"):
        last_used.setdefault(str(r["seed_kind"]), r["at"])
    return {"last_used": last_used, "spent_refs": spent, "threads": threads}


def load_far_memory_anchors(days: float) -> set[str]:
    """Memories that were the newest half (first ref) of an old-memory reverie in the last ``days``."""
    rows = _rows("SELECT DISTINCT seed_refs[1] AS ref FROM reverie_question WHERE seed_kind = 'far_memory' "
                 "AND created_at > now() - make_interval(secs => :secs)", {"secs": float(days) * 86400.0})
    return {str(r["ref"]) for r in rows if r["ref"]}


def load_dice_state() -> dict[str, Any]:
    """The dice canary's own history (app/reverie_dice.py dice_due). Raises on a DB error."""
    return _rows("SELECT min(created_at) AS first_at, max(created_at) AS last_at, "
                 "max(routed_at) FILTER (WHERE routed_to LIKE 'focus:%') AS last_sent_at, "
                 "count(*) FILTER (WHERE offer_status = 'waiting') AS waiting "
                 "FROM reverie_question WHERE seed_kind = 'dice'")[0]


def load_dice_moments() -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    """(every moment by kind, the refs dealt in the last MOMENT_REST_DAYS). Raises when the second cannot be read."""
    from .reverie_dice import MOMENT_REST_DAYS, MOMENT_SQL

    used = _rows("SELECT DISTINCT unnest(seed_refs) AS ref FROM reverie_question WHERE seed_kind = 'dice' "
                 "AND created_at > now() - make_interval(secs => :secs)", {"secs": MOMENT_REST_DAYS * 86400.0})
    moments: dict[str, list[dict[str, Any]]] = {}
    for kind, sql in MOMENT_SQL.items():
        try:
            moments[kind] = _rows(sql)
        except Exception as exc:  # noqa: BLE001 -- one unreadable table costs one kind of card, not the hand
            logger.warning("reverie_dice_moments_unreadable kind=%s err=%s", kind, type(exc).__name__)
    return moments, {str(r["ref"]) for r in used}


def load_open_question_texts(lapse_days: float) -> list[str]:
    """Texts a new reverie question must not repeat: the pending curiosity focus, open self-questions,
    and every reverie question written in the lapse window. A table that cannot be read raises."""
    out: list[str] = []
    out += [str(r["question"]) for r in _rows(
        "SELECT question FROM curiosity_focus_request WHERE status = 'pending' AND expires_at > now()")]
    out += [str(r["text"]) for r in _rows("SELECT text FROM curiosity_self_questions WHERE status = 'open'")]
    out += [str(r["question"]) for r in _rows(
        "SELECT question FROM reverie_question WHERE question IS NOT NULL "
        "AND created_at > now() - make_interval(secs => :secs)", {"secs": float(lapse_days) * 86400.0})]
    return out


def count_reverie_focus_routes_24h() -> int:
    """Questions that reached the focus slot in the last 24 h, by when they reached it (a re-offered
    question is routed later than it was written; routed_at is NULL on rows written before Patch 3)."""
    rows = _rows("SELECT count(*) AS n FROM reverie_question WHERE routed_to LIKE 'focus:%' "
                 "AND COALESCE(routed_at, created_at) > now() - interval '24 hours'")
    return int(rows[0]["n"]) if rows else 0


def load_absence_rows() -> list[dict[str, Any]]:
    from .reverie_seeds import ABSENCE_SQL

    return _rows(ABSENCE_SQL)


def load_lost_bet_rows() -> list[dict[str, Any]]:
    from .reverie_seeds import LOST_BET_SQL

    return _rows(LOST_BET_SQL)


def load_rehearse_last_turn() -> dict[str, Any] | None:
    """Juniper's newest own turn (prompt + correlation_id), or None."""
    from .reverie_seeds import REHEARSE_LAST_TURN_SQL

    rows = _rows(REHEARSE_LAST_TURN_SQL)
    return rows[0] if rows else None


def load_thread_words(refs: list[str]) -> dict[str, str]:
    """What the stored events an agenda thread names say, by event id. An event with no words is left out."""
    from .reverie_seeds import THREAD_WORDS_SQL

    return {str(r["event_id"]): str(r["label"]) for r in _rows(THREAD_WORDS_SQL, {"refs": refs}) if r["label"]}


def load_contradiction_definition() -> dict[str, Any] | None:
    """Latest self:definition row from self_concept_history, or None."""
    from .reverie_seeds import CONTRADICTION_DEFINITION_SQL

    rows = _rows(CONTRADICTION_DEFINITION_SQL)
    return rows[0] if rows else None


def load_body_change_commits(repo: str, *, days: int = 3, tz_name: str | None = None) -> list[Any]:
    """Sandbox commits touching orion/ or services/ in the last ``days`` by **author** date.

    Never reads the body atlas. Does **not** use ``git --since``: sandbox reset rewrites committer
    dates, so ``--since`` would pull the whole rewritten history (Patch 0). Author dates stay real;
    we take a capped log (``-n``) and drop rows whose ``DATE`` (``%ad``) is older than the lookback.
    ``tz_name`` defaults to ``ORION_REVERIE_TIMEZONE`` so the cutoff matches Denver author dates.
    """
    import subprocess

    from .reverie_seeds import (
        filter_body_commits_by_author_lookback,
        parse_body_change_git_log,
        today_iso_in_tz,
    )
    from .settings import settings as _settings

    zone = tz_name or str(_settings.reverie_timezone or "America/Denver")
    try:
        # Cap scales with the lookback: live sandbox can exceed 100 non-merge orion/services
        # commits per day, so a fixed -n 200 covers barely more than one busy day.
        log_n = max(200, int(days) * 120)
        out = subprocess.run(
            [
                "git", "-C", repo, "log", "--no-merges", "-n", str(log_n),
                "--format=COMMIT %H%nDATE %ad%nSUBJ %s", "--date=short", "--name-only",
                "--", "orion", "services",
            ],
            check=True, capture_output=True, text=True, timeout=15,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("reverie_body_change_git_failed repo=%s err=%s", repo, type(exc).__name__)
        return []
    parsed = parse_body_change_git_log(out)
    if len(parsed) >= log_n:
        logger.warning(
            "reverie_body_change_log_truncated repo=%s log_n=%s days=%s "
            "(sandbox may exceed ~%s non-merge orion/services commits/day)",
            repo, log_n, days, max(int(days), 1) and (log_n // max(int(days), 1)),
        )
    return filter_body_commits_by_author_lookback(
        parsed, days=days, today=today_iso_in_tz(zone),
    )


def mint_reverie_self_question(question_id: str, text: str, family: str) -> str:
    """Insert an Orion-held self-question (same door path as the self-monitor).

    Returns ``minted`` when a row was written, ``already`` when ON CONFLICT wrote zero rows, or
    ``failed`` on error. Never raises.
    """
    try:
        from sqlalchemy import text

        from orion.curiosity.self_question_pool import INSERT_HELD_SQL_NAMED

        with _get_engine().begin() as conn:
            result = conn.execute(
                text(INSERT_HELD_SQL_NAMED),
                {"qid": question_id, "text": text, "family": family},
            )
            if int(result.rowcount or 0) == 1:
                return "minted"
            return "already"
    except Exception as exc:  # noqa: BLE001
        logger.warning("reverie_self_question_mint_failed id=%s err=%s", question_id, exc)
        return "failed"


async def load_live_lived_memory() -> list[Any]:
    """Every servable lived-memory record, through the ONE serving gate orion-recall uses
    (orion.memory.lived_memory.fetch_live_records: superseded, rejected, expired or removed records are
    never returned). That function speaks asyncpg (``conn.fetch(sql, *args)``); this adapter runs the
    same SQL on the shared psycopg2 engine in a thread. Only the whole-snapshot form is used (no ids,
    so no ``$n`` placeholders)."""
    from orion.memory.lived_memory import fetch_live_records

    class _Conn:
        async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
            if args:
                raise ValueError("reverie reads the whole live snapshot only")
            return await asyncio.to_thread(_raw_rows, sql)

    return await fetch_live_records(_Conn())


def _raw_rows(sql: str) -> list[dict[str, Any]]:
    # exec_driver_sql: the lived-memory SQL is plain text with no bind params, and must not be parsed
    # for ":name" binds (it may contain '::' casts).
    with _get_engine().connect() as conn:
        return [dict(r) for r in conn.exec_driver_sql(sql).mappings().all()]


def persist_reverie_question(question: Any) -> bool:
    """Insert one ReverieQuestionV1 (idempotent on question_id). False on a miss; never raises."""
    try:
        from sqlalchemy import text

        q = question
        with _get_engine().begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO reverie_question (question_id, thread_id, thread_key, seed_kind, seed_refs, "
                    "seed_material, question, why, refs, cites, none_reason, refused_reason, refused_detail, "
                    "routed_to, route_note, correlation_id, model_id, question_json, created_at) VALUES "
                    "(:question_id, :thread_id, :thread_key, :seed_kind, :seed_refs, :seed_material, :question, "
                    ":why, :refs, :cites, :none_reason, :refused_reason, :refused_detail, :routed_to, "
                    ":route_note, :correlation_id, :model_id, CAST(:question_json AS jsonb), :created_at) "
                    "ON CONFLICT (question_id) DO NOTHING"
                ),
                {
                    "question_id": q.question_id, "thread_id": q.thread_id, "thread_key": q.thread_key,
                    "seed_kind": q.seed_kind, "seed_refs": list(q.seed_refs), "seed_material": q.seed_material,
                    "question": q.question, "why": q.why, "refs": list(q.refs), "cites": list(q.cites),
                    "none_reason": q.none_reason, "refused_reason": q.refused_reason,
                    "refused_detail": q.refused_detail, "routed_to": q.routed_to, "route_note": q.route_note,
                    "correlation_id": q.correlation_id, "model_id": q.model_id,
                    "question_json": json.dumps(q.model_dump(mode="json")), "created_at": q.created_at,
                },
            )
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("reverie_question persist failed id=%s err=%s", getattr(question, "question_id", "?"), exc)
        return False


def update_reverie_question_route(question_id: str, routed_to: str, route_note: str | None,
                                  offer_status: str | None = None) -> bool:
    """Where the question went. ``offer_status`` (Patch 3): sent | waiting | dropped | lapsed | None.
    A route to the focus slot also stamps ``routed_at`` (the cap counts it)."""
    try:
        from sqlalchemy import text

        with _get_engine().begin() as conn:
            conn.execute(
                text("UPDATE reverie_question SET routed_to = :r, route_note = :n, offer_status = :s, "
                     "routed_at = CASE WHEN :r LIKE 'focus:%' OR :r LIKE 'self_question:%' "
                     "THEN now() ELSE routed_at END, "
                     "question_json = question_json || jsonb_build_object('routed_to', CAST(:r AS text), "
                     "'route_note', CAST(:n AS text)) WHERE question_id = :id"),
                {"r": routed_to, "n": route_note, "s": offer_status, "id": question_id},
            )
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("reverie_question route update failed id=%s err=%s", question_id, exc)
        return False


# --- Patch 3: waiting questions, read-back, threads (app/reverie_threads.py) ---------------------------
# Migration: services/orion-sql-db/manual_migration_reverie_question_threads.sql.

_ACCEPTED = "question IS NOT NULL AND refused_reason IS NULL AND none_reason IS NULL"


def sweep_waiting_reverie_questions() -> dict[str, int]:
    """Adopt rows Hub turned away for a full slot before Patch 3 (their route_note is Hub's refusal and
    offer_status is NULL): they become ``waiting``. Returns the count. Raises on a DB error. Lapsing a
    waiting question is decided in app/reverie.py (reoffer_waiting) and written through the route update."""
    from sqlalchemy import text

    from .reverie_threads import FOCUS_REFUSED_PREFIX, OFFER_WAITING, _slot_full_messages, waiting_note

    patterns = [FOCUS_REFUSED_PREFIX + m + "%" for m in _slot_full_messages()]
    with _get_engine().begin() as conn:
        adopted = conn.execute(
            text(f"UPDATE reverie_question SET offer_status = :w, route_note = :note WHERE offer_status IS NULL "
                 f"AND routed_to = 'none' AND {_ACCEPTED} AND (route_note LIKE :p0 OR route_note LIKE :p1)"),
            {"w": OFFER_WAITING, "note": waiting_note(), "p0": patterns[0], "p1": patterns[1]},
        ).rowcount
    return {"adopted": int(adopted or 0)}


WAITING_SQL = (
    "SELECT question_id, thread_id, thread_key, seed_kind, seed_refs, seed_material, question, why, refs, cites, "
    "correlation_id, model_id, created_at, route_note FROM reverie_question "
    f"WHERE offer_status = 'waiting' AND {_ACCEPTED} ORDER BY created_at, question_id"
)


def load_waiting_reverie_questions() -> list[dict[str, Any]]:
    return _rows(WAITING_SQL)


def focus_slot_pending() -> bool:
    """True while any curiosity focus is pending (the one slot is held). Raises on a DB error."""
    return bool(_rows("SELECT 1 AS x FROM curiosity_focus_request WHERE status = 'pending' "
                      "AND expires_at > now() LIMIT 1"))


def load_reoffer_open_texts(question_id: str, lapse_days: float) -> list[str]:
    """What a waiting question must not repeat at re-offer time: the pending focus, open self-questions,
    and every OTHER accepted reverie question of the lapse window. A refused row's text does not count
    (it was refused for repeating something). Raises on a DB error."""
    out: list[str] = []
    out += [str(r["question"]) for r in _rows(
        "SELECT question FROM curiosity_focus_request WHERE status = 'pending' AND expires_at > now()")]
    out += [str(r["text"]) for r in _rows("SELECT text FROM curiosity_self_questions WHERE status = 'open'")]
    out += [str(r["question"]) for r in _rows(
        f"SELECT question FROM reverie_question WHERE {_ACCEPTED} AND question_id <> :id "
        "AND created_at > now() - make_interval(secs => :secs)",
        {"id": question_id, "secs": float(lapse_days) * 86400.0})]
    return out


# One row per sent question whose outcome is not written yet: the focus row, the finding register, the
# run's finish state (continue_line, finding text) and its attention-schema note (predicted_next is the
# run's own :TurnOutcome.continue_note, written by orion-durable-runs; orion/curiosity/attention_schema.py).
RECONCILE_SQL = """
SELECT q.question_id, q.routed_to,
       f.status AS focus_status, f.status_at, f.offered_run_id, f.disposition,
       f.refused_reason AS focus_refused_reason,
       r.register, r.register_reason, r.novelty,
       fin.detail IS NOT NULL AS finish_found,
       fin.detail->>'continue_line' AS continue_line,
       left(fin.detail->>'finding_text', 2000) AS finding_text,
       (SELECT a.predicted_next FROM substrate_attention_schema a
         WHERE a.entry_id = 'curiosity-' || f.offered_run_id) AS continue_note
FROM reverie_question q
LEFT JOIN curiosity_focus_request f ON f.focus_id::text = substring(q.routed_to from 7)
LEFT JOIN curiosity_finding_register r ON r.run_id = f.offered_run_id
LEFT JOIN LATERAL (
    SELECT s.detail::jsonb AS detail FROM substrate_durable_run_state s
     WHERE s.run_id = f.offered_run_id AND s.node = 'finish' AND s.status = 'completed'
     ORDER BY s.created_at DESC LIMIT 1
) fin ON true
WHERE q.routed_to LIKE 'focus:%'
  AND (q.outcome IS NULL
       -- An outcome written on the grace timeout before the finish row landed is rewritten once it lands.
       OR ((q.outcome->>'finish_found') = 'false' AND fin.detail IS NOT NULL))
ORDER BY q.created_at
"""


def load_reverie_reconcile_rows() -> list[dict[str, Any]]:
    return _rows(RECONCILE_SQL)


def write_reverie_outcome(question_id: str, outcome: dict[str, Any]) -> bool:
    """Fill ``outcome`` while it is NULL, or replace one written before the run's finish row landed
    (``finish_found`` false). False on a miss; never raises."""
    try:
        from sqlalchemy import text

        with _get_engine().begin() as conn:
            conn.execute(
                text("UPDATE reverie_question SET outcome = CAST(:o AS jsonb), outcome_at = now() "
                     "WHERE question_id = :id AND (outcome IS NULL OR (outcome->>'finish_found') = 'false')"),
                {"o": json.dumps(outcome), "id": question_id},
            )
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("reverie_question outcome write failed id=%s err=%s", question_id, exc)
        return False


THREAD_ROWS_SQL = """
SELECT q.question_id, q.thread_id, q.thread_key, q.seed_kind, q.seed_refs, q.seed_material, q.question,
       q.none_reason, q.refused_reason, q.outcome, q.offer_status, q.created_at, q.routed_at, q.outcome_at
FROM reverie_question q LEFT JOIN reverie_thread t ON t.thread_id = q.thread_id
WHERE t.thread_id IS NULL OR t.status = 'open'
ORDER BY q.created_at
"""


# Was the newest reverie row a thread continuation (an earlier question on its thread was dug)? A quiet
# stretch writes at most one row, so "the last row was a continuation" means "the last stretch went to a
# thread": the next one goes to the picker (a continuation gets at most every other stretch).
LAST_WAS_CONTINUATION_SQL = """
SELECT EXISTS (
    SELECT 1 FROM reverie_question p
     WHERE p.thread_id = l.thread_id AND p.created_at < l.created_at AND (p.outcome->>'dug') = 'true'
) AS cont
FROM (SELECT thread_id, created_at FROM reverie_question ORDER BY created_at DESC LIMIT 1) l
"""


def last_reverie_was_continuation() -> bool:
    rows = _rows(LAST_WAS_CONTINUATION_SQL)
    return bool(rows and rows[0].get("cont"))


def load_reverie_thread_rows() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """(question rows of every open or unrecorded thread, stored reverie_thread rows of those threads)."""
    rows = _rows(THREAD_ROWS_SQL)
    stored = {str(r["thread_id"]): r for r in _rows(
        "SELECT thread_id, status, status_reason, last_question_id FROM reverie_thread WHERE status = 'open'")}
    return rows, stored


def upsert_reverie_threads(statuses: list[Any]) -> int:
    """Write changed thread statuses (reverie_threads.ThreadStatus). Returns rows written; raises on error."""
    if not statuses:
        return 0
    from sqlalchemy import text

    with _get_engine().begin() as conn:
        for t in statuses:
            conn.execute(
                text("INSERT INTO reverie_thread (thread_id, thread_key, seed_kind, status, status_reason, "
                     "last_question_id, last_activity_at, status_at, opened_at) VALUES (:id, :key, :kind, :s, "
                     ":why, :q, :act, now(), now()) ON CONFLICT (thread_id) DO UPDATE SET status = EXCLUDED.status, "
                     "status_reason = EXCLUDED.status_reason, last_question_id = EXCLUDED.last_question_id, "
                     "last_activity_at = EXCLUDED.last_activity_at, "
                     "status_at = CASE WHEN reverie_thread.status = EXCLUDED.status THEN reverie_thread.status_at "
                     "ELSE now() END"),
                {"id": t.thread_id, "key": t.thread_key, "kind": t.seed_kind, "s": t.status,
                 "why": t.reason or None, "q": t.last_question_id, "act": t.last_activity_at},
            )
    return len(statuses)
